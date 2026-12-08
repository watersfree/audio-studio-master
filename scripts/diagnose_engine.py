#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Audio Diagnosis Engine: 全自动声学特征时间线、变点检测、音色断层与可视化报告生成器
"""

import os
import re
import sys
import html
import json
import math
import io
import shutil
import subprocess
import tempfile
import urllib.parse
from pathlib import Path
import numpy as np
import soundfile as sf
import scipy.signal as signal
from typing import Dict, Any, List, Optional, Tuple


def find_binary(name: str) -> str:
    """跨平台查找外部可执行文件 (ffmpeg / ffprobe)"""
    candidates = [shutil.which(name)]
    if sys.platform == "win32":
        candidates.append(rf"C:\Program Files\ffmpeg\bin\{name}.exe")
    for c in candidates:
        if c and os.path.exists(c):
            return c
    return name


def safe_ffmpeg_path(path: str) -> str:
    """规范化本地文件路径为绝对路径，避免相对路径以 '-' 开头或含 ':' 被 FFmpeg/FFprobe 解析为参数或协议"""
    return os.path.abspath(path)


def assert_distinct_paths(src: str, dst: str) -> None:
    """严格拦截源与目标指向同一文件（兼容 Windows 大小写不敏感、符号链接、硬链接与 Junction）"""
    abs_src = os.path.abspath(src)
    abs_dst = os.path.abspath(dst)
    if os.path.normcase(os.path.realpath(abs_src)) == os.path.normcase(os.path.realpath(abs_dst)):
        raise ValueError(f"输出路径不能与输入路径相同: {src}")
    if os.path.exists(abs_src) and os.path.exists(abs_dst):
        try:
            if os.path.samefile(abs_src, abs_dst):
                raise ValueError(f"输出路径不能指向与输入相同的文件: {src}")
        except OSError:
            pass


def sanitize_samples(samples: np.ndarray) -> np.ndarray:
    """清洗 float32 音频中的 NaN / Inf 脏样点，防止双向 IIR 滤波全轨中毒"""
    if samples.size > 0 and not np.all(np.isfinite(samples)):
        print("[音频清洗警告] 检测到 NaN/Inf 非有限样点，已自动清洗以保护后续 DSP 管线", file=sys.stderr)
        return np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32, copy=False)
    return samples


def _safe_json_for_script(obj: Any) -> str:
    """安全序列化 JSON 嵌入 HTML <script>，防止 </script>、<!-- 及行分隔符注入/破坏解析"""
    raw = json.dumps(obj, ensure_ascii=False, allow_nan=False)
    return (
        raw.replace("<", "\\u003c")
           .replace(">", "\\u003e")
           .replace("&", "\\u0026")
           .replace("\u2028", "\\u2028")
           .replace("\u2029", "\\u2029")
    )


def _reject_nonfinite_json_constant(token: str) -> None:
    raise ValueError(f"问题清单 JSON 包含非法非有限数值常量: {token}")


def validate_issues_list(raw_issues: Any, source_label: str = "issues") -> List[Dict[str, Any]]:
    """对外部传入或加载的问题清单执行严格模式校验与归一化"""
    if not isinstance(raw_issues, list):
        raise ValueError(f"无效的问题清单格式（应为列表）: {source_label}")
    validated: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw_issues):
        if not isinstance(item, dict):
            raise ValueError(f"问题清单第 {idx} 项不是有效的 JSON 对象: {source_label}")
        if "start_sec" not in item or "end_sec" not in item:
            raise ValueError(f"问题清单第 {idx} 项缺少 start_sec / end_sec 字段: {source_label}")
        try:
            t0 = float(item["start_sec"])
            t1 = float(item["end_sec"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"问题清单第 {idx} 项时间戳不是合法数字: {exc}") from exc
        if not (math.isfinite(t0) and math.isfinite(t1)) or t0 < 0.0 or t1 < t0:
            raise ValueError(f"问题清单第 {idx} 项时间戳非法 (需满足 0 <= start_sec <= end_sec 且有限): [{t0}, {t1}]")
        iss_type = item.get("type")
        if not isinstance(iss_type, str) or not iss_type.strip():
            raise ValueError(f"问题清单第 {idx} 项缺少有效的字符串 type 字段: {source_label}")
        sev = item.get("severity", "中等")
        if not isinstance(sev, str) or not sev.strip():
            sev = "中等"
        conf_raw = item.get("confidence", 1.0)
        try:
            conf = float(conf_raw)
            if not math.isfinite(conf):
                conf = 1.0
        except (TypeError, ValueError):
            conf = 1.0
        dur_raw = item.get("duration", round(t1 - t0, 1))
        try:
            dur_val = float(dur_raw)
            if not math.isfinite(dur_val) or dur_val < 0:
                dur_val = round(t1 - t0, 1)
        except (TypeError, ValueError):
            dur_val = round(t1 - t0, 1)
        norm_item = dict(item)
        norm_item["type"] = iss_type.strip()
        norm_item["severity"] = sev.strip()
        norm_item["start_sec"] = t0
        norm_item["end_sec"] = t1
        norm_item["duration"] = round(dur_val, 2)
        norm_item["confidence"] = round(conf, 2)
        norm_item["description"] = str(item.get("description", ""))
        norm_item["suggested_action"] = str(item.get("suggested_action", "定向平滑处理"))
        validated.append(norm_item)
    return validated


def load_issues_file(path: str) -> List[Dict[str, Any]]:
    """
    加载并校验问题清单 JSON，兼容两种格式：
    1. HTML 报告「导出已确认问题 JSON」导出的数组格式 ([{...}, ...])
    2. 诊断引擎保存的对象格式 ({"issues": [{...}, ...], ...})
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"指定的听审问题清单文件不存在: {path}")
    with open(path, "r", encoding="utf-8") as f:
        iss_data = json.load(f, parse_constant=_reject_nonfinite_json_constant)
    if isinstance(iss_data, list):
        return validate_issues_list(iss_data, path)
    if isinstance(iss_data, dict):
        issues = iss_data.get("issues", [])
        if isinstance(issues, list):
            return validate_issues_list(issues, path)
    raise ValueError(f"无效的问题清单 JSON 格式（应为数组或包含 'issues' 数组的对象）: {path}")

def count_clipping_flat_top_runs(
    samples: np.ndarray,
    threshold: float = 0.995,
    diff_thresh: float = 3.5e-5,
    min_run: int = 4,
    sr: int = 48000
) -> int:
    """
    严谨全场景硬削波检测器 (支持原生采样率平顶游程与有损格式直方图异常堆积)：
    1. 连续平顶游程 (针对未压缩 PCM / 原生无损)：
       - 样点绝对值处于满幅区 (|x| >= threshold)
       - 相邻样点差值极小 (|diff| < diff_thresh，约 1 LSB 精度)
       - 连续样点游程 >= min_run
       彻底杜绝 50Hz/80Hz/120Hz/200Hz 归一化正弦波误报！
    2. 有损压缩直方图峰值堆积 (针对 MP3/AAC 编码破坏平顶后的 sinc 振铃)：
       - 若样点峰值 >= 0.95，且处于 [0.94*peak, peak] 的样点占比异常集中 (>= 1.2%)，
         且非纯单频正弦波 (加 Hann 窗局部主瓣纯度 < 0.98)，判定为有损硬削波。
    """
    if samples.size == 0:
        return 0
    if samples.ndim > 1:
        chs = [samples[:, c] for c in range(samples.shape[1])]
    else:
        chs = [samples]
    total_runs = 0
    
    # 1. 原生平顶游程统计
    for ch in chs:
        if len(ch) < min_run:
            continue
        diff_ch = np.abs(np.diff(ch))
        diff_pad = np.r_[diff_ch[0] if len(diff_ch) > 0 else 0, diff_ch]
        flat_top = (np.abs(ch) >= threshold) & (diff_pad < diff_thresh)
        if not np.any(flat_top):
            continue
        diff = np.diff(flat_top.astype(np.int8))
        starts = np.where(diff == 1)[0] + 1
        ends = np.where(diff == -1)[0] + 1
        if flat_top[0]: starts = np.r_[0, starts]
        if flat_top[-1]: ends = np.r_[ends, len(flat_top)]
        runs = ends - starts
        total_runs += int(np.sum(runs >= min_run))
        
    if total_runs > 0:
        return total_runs
        
    # 2. 有损格式峰值直方图异常堆积检测 (分窗口局部滑动检测，防止全篇平均稀释 3 秒削波)
    for ch in chs:
        if len(ch) < 32:
            continue
        win_chunk = min(len(ch), sr * 2) if sr > 0 else 96000
        hop_chunk = max(1, win_chunk // 2)
        for s_idx in range(0, len(ch), hop_chunk):
            sub_c = ch[s_idx : s_idx + win_chunk]
            if len(sub_c) < 32:
                continue
            abs_sub = np.abs(sub_c)
            peak = float(np.max(abs_sub))
            if peak >= 0.95:
                near_peak_count = int(np.sum(abs_sub >= 0.94 * peak))
                ratio = near_peak_count / len(abs_sub)
                if ratio >= 0.012 and near_peak_count >= 15:
                    # 加 Hann 窗并用峰值邻域 (±3 bin) 计算纯度，彻底杜绝非整数频率纯正弦波频谱泄漏误判
                    seg_fft = sub_c[:min(len(sub_c), sr * 2)]
                    w_hann = signal.windows.hann(len(seg_fft), sym=False).astype(np.float32)
                    fft = np.abs(np.fft.rfft(seg_fft * w_hann))
                    p = fft ** 2
                    pk = int(np.argmax(p))
                    lo = max(0, pk - 3)
                    hi = min(len(p), pk + 4)
                    purity = float(np.sum(p[lo:hi]) / (np.sum(p) + 1e-12))
                    if purity < 0.98:
                        total_runs += int(near_peak_count // 10)
                        break
        if total_runs > 0:
            break
                    
    return total_runs

def probe_native_audio_info(input_file: str, ffmpeg_exe: str = "ffmpeg") -> Tuple[int, int]:
    """
    探查音频的原生采样率与声道数 (支持 soundfile 与 ffprobe 回退)
    返回: (sample_rate, channels)
    """
    abs_input = safe_ffmpeg_path(input_file)
    try:
        info = sf.info(abs_input)
        if info.samplerate > 0 and info.channels > 0:
            return int(info.samplerate), int(info.channels)
    except Exception:
        pass
    
    # ffprobe 回退探测
    ffprobe_exe = find_binary("ffprobe")
    if os.path.isabs(ffmpeg_exe):
        probe_cand = os.path.join(os.path.dirname(ffmpeg_exe), "ffprobe.exe" if sys.platform == "win32" else "ffprobe")
        if os.path.exists(probe_cand):
            ffprobe_exe = probe_cand
    cmd = [
        ffprobe_exe, "-v", "quiet",
        "-print_format", "json",
        "-show_streams",
        "-select_streams", "a:0",
        "-i", abs_input
    ]
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=10)
        if p.returncode == 0 and p.stdout:
            data = json.loads(p.stdout)
            streams = data.get("streams", [])
            if streams:
                st = streams[0]
                sr = int(st.get("sample_rate", 48000))
                chs = int(st.get("channels", 2))
                return sr, chs
    except Exception:
        pass
    return 48000, 2

def _summarize_clipping_stats(
    clipped_samples: int,
    over_one_samples: int,
    total_samples: int,
    min_voiced_crest_db: Optional[float]
) -> Dict[str, Any]:
    if total_samples <= 0:
        return {
            "clipped_ratio": 0.0,
            "over_one_ratio": 0.0,
            "voiced_crest_factor_db": 12.0,
            "is_severe_irreparable": False,
            "severity_grade": "clean"
        }
    clipped_ratio = float(clipped_samples / total_samples)
    over_one_ratio = float(over_one_samples / total_samples)
    cf_db = 12.0 if min_voiced_crest_db is None else float(min_voiced_crest_db)
    is_severe = (clipped_ratio >= 0.05) or (cf_db < 4.0 and clipped_ratio >= 0.01)
    grade = (
        "severe_irreparable"
        if is_severe
        else ("moderate" if (clipped_ratio > 0.005 or clipped_samples > 0) else "clean")
    )
    return {
        "clipped_ratio": round(clipped_ratio, 4),
        "over_one_ratio": round(over_one_ratio, 4),
        "voiced_crest_factor_db": round(cf_db, 2),
        "is_severe_irreparable": is_severe,
        "severity_grade": grade
    }


def _update_chunk_severity_stats(
    chunk: np.ndarray,
    sr: int,
    acc: Dict[str, Any]
) -> None:
    """累加非重叠原生分块的逐声道削波计数与分通道有声段峰均比（防单通道削波被他通道稀释）"""
    if len(chunk) == 0:
        return
    chunk = sanitize_samples(chunk)
    if chunk.ndim > 1:
        abs_max = np.max(np.abs(chunk), axis=1)
        ch_list = [chunk[:, c] for c in range(chunk.shape[1])]
    else:
        abs_max = np.abs(chunk)
        ch_list = [chunk]

    acc["total"] += len(abs_max)
    acc["clipped"] += int(np.sum(abs_max >= 0.99))
    acc["over_one"] += int(np.sum(abs_max > 1.0))
    if np.any(abs_max >= 0.995):
        acc["has_near_full"] = True

    f_len = max(1, int(sr * 0.05))
    ch_stats = acc["ch_stats"]
    for c_idx, ch in enumerate(ch_list):
        n_f = len(ch) // f_len
        if n_f <= 0:
            continue
        frames = ch[:n_f * f_len].reshape(n_f, f_len)
        f_rms = np.sqrt(np.mean(frames**2, axis=1))
        med_rms = float(np.median(f_rms))
        voiced_idx = np.where(f_rms >= max(med_rms, 1e-4))[0]
        if len(voiced_idx) == 0:
            voiced_idx = np.where(f_rms > 1e-4)[0]
        if len(voiced_idx) > 0:
            v_frames = frames[voiced_idx]
            v_peak = float(np.max(np.abs(v_frames)))
            v_rms = float(np.sqrt(np.mean(v_frames**2)))
            st = ch_stats.setdefault(c_idx, {"peak": 0.0, "ms_sum": 0.0, "w_sum": 0})
            if v_peak > st["peak"]:
                st["peak"] = v_peak
            st["ms_sum"] += (v_rms ** 2) * len(voiced_idx)
            st["w_sum"] += len(voiced_idx)


def stream_scan_clipping_timeline(
    input_file: str,
    ffmpeg_exe: str = "ffmpeg",
    win_s: float = 2.0,
    hop_s: float = 1.0,
    n_expected: int = 0,
    severity_out: Optional[Dict[str, Any]] = None
) -> List[int]:
    """
    分块流式原生采样率削波检测器 (Peak RAM < 10MB)
    在原生采样率与声道下以 2s 窗口、1s 步长流式检测削波，绝不在内存堆积全量 PCM。
    针对非 WAV 文件，按原生采样率与原生声道解码，杜绝 pan-law 导致单声道衰减 3dB 削波漏检。
    可选输出 native 多声道削波严重度统计到 severity_out。
    """
    abs_input = safe_ffmpeg_path(input_file)
    acc: Dict[str, Any] = {"total": 0, "clipped": 0, "over_one": 0, "has_near_full": False, "ch_stats": {}}

    def _finalize_severity() -> None:
        if severity_out is None:
            return
        cf_per_ch = []
        for st in acc["ch_stats"].values():
            if st["w_sum"] > 0 and st["ms_sum"] > 0.0:
                rms_c = math.sqrt(st["ms_sum"] / st["w_sum"])
                cf_per_ch.append(float(20.0 * math.log10((st["peak"] + 1e-12) / (rms_c + 1e-12))))
        min_cf = min(cf_per_ch) if cf_per_ch else None
        summary = _summarize_clipping_stats(acc["clipped"], acc["over_one"], acc["total"], min_cf)
        if summary["severity_grade"] == "clean" and acc["has_near_full"]:
            summary["severity_grade"] = "moderate"
        severity_out.clear()
        severity_out.update(summary)

    ext = os.path.splitext(abs_input)[1].lower()
    if ext == ".wav":
        try:
            info = sf.info(abs_input)
            sr = info.samplerate
            win_len = max(1, int(win_s * sr))
            hop_len = max(1, int(hop_s * sr))
            clip_list = []
            with sf.SoundFile(abs_input) as f:
                pos = 0
                while True:
                    f.seek(pos)
                    chunk = f.read(win_len, dtype='float32')
                    if len(chunk) == 0:
                        break
                    chunk = sanitize_samples(chunk)
                    if severity_out is not None:
                        non_overlap = chunk[:min(len(chunk), hop_len)]
                        _update_chunk_severity_stats(non_overlap, sr, acc)
                    if len(chunk) < int(0.1 * sr):
                        break
                    runs = count_clipping_flat_top_runs(chunk, sr=sr)
                    clip_list.append(runs)
                    pos += hop_len
                    if pos >= len(f):
                        break
            _finalize_severity()
            if n_expected > 0:
                if len(clip_list) < n_expected:
                    clip_list.extend([0] * (n_expected - len(clip_list)))
                else:
                    clip_list = clip_list[:n_expected]
            return clip_list
        except Exception:
            acc = {"total": 0, "clipped": 0, "over_one": 0, "has_near_full": False, "ch_stats": {}}

    # 非 wav 格式或异常时，通过 ffmpeg 以原生采样率与声道 f32le 管道流式滑窗检测 (带宽与内存严格恒定)
    pipe_sr, pipe_chs = probe_native_audio_info(abs_input, ffmpeg_exe=ffmpeg_exe)
    cmd = [
        ffmpeg_exe, "-y", "-hide_banner", "-nostats",
        "-i", abs_input, "-vn", "-c:a", "pcm_f32le",
        "-f", "f32le", "pipe:1"
    ]
    frame_bytes = max(4, pipe_chs * 4)
    hop_bytes = max(frame_bytes, int(round(hop_s * pipe_sr)) * frame_bytes)
    clip_list = []

    def _bytes_to_array(raw_bytes: bytes) -> np.ndarray:
        usable = len(raw_bytes) - (len(raw_bytes) % frame_bytes)
        if usable <= 0:
            return np.empty((0, pipe_chs) if pipe_chs > 1 else (0,), dtype=np.float32)
        buf = np.frombuffer(raw_bytes[:usable], dtype=np.float32)
        if pipe_chs > 1:
            buf = buf.reshape(-1, pipe_chs)
        return sanitize_samples(buf)

    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    err_bytes = b""
    try:
        assert p.stdout is not None
        prev_chunk = p.stdout.read(hop_bytes)
        if prev_chunk and severity_out is not None:
            _update_chunk_severity_stats(_bytes_to_array(prev_chunk), pipe_sr, acc)

        while True:
            curr_chunk = p.stdout.read(hop_bytes)
            if not curr_chunk:
                if prev_chunk and len(prev_chunk) >= int(0.1 * pipe_sr) * frame_bytes:
                    clip_list.append(count_clipping_flat_top_runs(_bytes_to_array(prev_chunk), sr=pipe_sr))
                break
            if severity_out is not None:
                _update_chunk_severity_stats(_bytes_to_array(curr_chunk), pipe_sr, acc)
            two_sec_bytes = prev_chunk + curr_chunk
            runs = count_clipping_flat_top_runs(_bytes_to_array(two_sec_bytes), sr=pipe_sr)
            clip_list.append(runs)
            prev_chunk = curr_chunk
        p.stdout.close()
        if p.stderr is not None:
            err_bytes = p.stderr.read()
            p.stderr.close()
        p.wait()
        if p.returncode != 0:
            raise RuntimeError(f"FFmpeg 流式削波扫描失败: {err_bytes.decode('utf-8', errors='replace')}")
    except BaseException:
        try:
            p.kill()
        except Exception:
            pass
        try:
            p.wait(timeout=5)
        except Exception:
            pass
        raise
    _finalize_severity()
    
    if n_expected > 0:
        if len(clip_list) < n_expected:
            clip_list.extend([0] * (n_expected - len(clip_list)))
        else:
            clip_list = clip_list[:n_expected]
    return clip_list

def extract_feature_timeline(
    input_file: str,
    ffmpeg_exe: str = "ffmpeg",
    win_s: float = 2.0,
    hop_s: float = 1.0,
    target_sr: Optional[int] = None,
    skip_clipping_scan: bool = False
) -> Dict[str, Any]:
    """
    提取全音频特征时间线 (特征提取采用 22050Hz 单声道极轻量化处理，削波检测采用流式分块扫描)
    2s 窗口、1s 步长
    """
    abs_input = safe_ffmpeg_path(input_file)
    feature_sr = target_sr if target_sr is not None else 22050
    cmd = [
        ffmpeg_exe, "-y", "-hide_banner", "-nostats",
        "-i", abs_input, "-vn", "-c:a", "pcm_f32le",
        "-ar", str(feature_sr), "-ac", "1",
        "-f", "f32le", "pipe:1"
    ]
    
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        out, err = p.communicate()
    except BaseException:
        try:
            p.kill()
        except Exception:
            pass
        try:
            p.wait(timeout=5)
        except Exception:
            pass
        raise
    if p.returncode != 0:
        raise RuntimeError(f"FFmpeg 提取音频流失败: {err.decode('utf-8', errors='ignore')}")
    
    usable = len(out) - (len(out) % 4)
    sig = np.frombuffer(out[:usable], dtype=np.float32).copy() if usable > 0 else np.empty(0, dtype=np.float32)
    sig = sanitize_samples(sig)
    sr = int(feature_sr)
    total_sec = len(sig) / sr
    sig_mono = sig

    if len(sig_mono) == 0:
        empty_clip = _summarize_clipping_stats(0, 0, 0, None)
        return {
            "file": abs_input,
            "sample_rate": sr,
            "duration_seconds": 0.0,
            "_audio_mono": sig_mono,
            "clipping_analysis": empty_clip,
            "norm_gain_applied_db": 0.0,
            "timeline": {
                "times": [], "rms_db": [], "peak_db": [], "noise_floor_db": [],
                "is_voiced": [], "centroid_hz": [], "rolloff_85_hz": [],
                "hf_ratio_pct": [], "log_bands": [], "clip_counts": [],
                "plosive_ratios": [], "sibilance_ratios": []
            }
        }
    
    # 削波严重度与方波化失真分析 (单声道 22k 兜底，随后由流式原生多声道结果升级)
    abs_sig = np.abs(sig_mono)
    total_len = len(abs_sig)
    clipped_ratio = float(np.sum(abs_sig >= 0.99) / max(1, total_len))
    over_one_ratio = float(np.sum(abs_sig > 1.0) / max(1, total_len))
    
    # 50ms 帧提取有声段峰均比 (Crest Factor)
    f_len = max(1, int(sr * 0.05))
    n_f = total_len // f_len
    if n_f > 0:
        frames = sig_mono[:n_f * f_len].reshape(n_f, f_len)
        f_rms = np.sqrt(np.mean(frames**2, axis=1))
        med_rms = float(np.median(f_rms))
        voiced_idx = np.where(f_rms >= max(med_rms, 1e-4))[0]
        if len(voiced_idx) == 0:
            voiced_idx = np.where(f_rms > 1e-4)[0]
        if len(voiced_idx) > 0:
            v_frames = frames[voiced_idx]
            v_peak = float(np.max(np.abs(v_frames)))
            v_rms = float(np.sqrt(np.mean(v_frames**2)))
            voiced_crest_factor_db = float(20 * np.log10((v_peak + 1e-12) / (v_rms + 1e-12)))
        else:
            voiced_crest_factor_db = 12.0
    else:
        voiced_crest_factor_db = 12.0
        
    is_severe_irreparable = (clipped_ratio >= 0.05) or (voiced_crest_factor_db < 4.0 and clipped_ratio >= 0.01)
    clipping_analysis = {
        "clipped_ratio": round(clipped_ratio, 4),
        "over_one_ratio": round(over_one_ratio, 4),
        "voiced_crest_factor_db": round(voiced_crest_factor_db, 2),
        "is_severe_irreparable": is_severe_irreparable,
        "severity_grade": "severe_irreparable" if is_severe_irreparable else ("moderate" if (clipped_ratio > 0.005 or np.any(abs_sig >= 0.995)) else "clean")
    }

    # 诊断前电平归一化防线：
    # 若音频整体电平过载推高 (RMS > -18 dBFS)，构造归一化副本 norm_sig 用于短时喷麦 -28 dBFS 门限判定，
    # 杜绝整轨推高 20dB 导致正常语音全段突破 -28 dBFS 触发喷麦假阳性。
    overall_rms = float(np.sqrt(np.mean(sig_mono**2)))
    overall_rms_db = float(20 * np.log10(overall_rms + 1e-12))
    if overall_rms_db > -18.0:
        norm_gain_db = float(np.clip(-23.0 - (overall_rms_db - 3.0), -25.0, 0.0))
        norm_sig = sig_mono * (10.0 ** (norm_gain_db / 20.0))
    else:
        norm_gain_db = 0.0
        norm_sig = sig_mono
    
    win_len = max(1, int(win_s * sr))
    hop_len = max(1, int(hop_s * sr))
    n_windows = 1 if len(sig) <= win_len else ((len(sig) - win_len) // hop_len + 1)
    
    times = []
    rms_list = []
    peak_list = []
    noise_floor_list = []
    is_voiced_list = []
    centroid_list = []
    rolloff_list = []
    hf_list = []
    log_bands_list = []
    plosive_ratios = []
    sibilance_ratios = []
    
    bands = [(50, 200), (200, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000)]
    
    sub_len = max(1, int(sr * 0.05)) # 50ms 小帧
    
    for i in range(n_windows):
        chunk = sig_mono[i*hop_len : i*hop_len + win_len]
        norm_chunk = norm_sig[i*hop_len : i*hop_len + win_len]
        if len(chunk) == 0:
            break
        t_center = (i * hop_len + len(chunk) // 2) / sr
        times.append(round(t_center, 3))
        
        # 1. 电平
        rms = float(np.sqrt(np.mean(chunk**2)))
        rms_db = float(20 * np.log10(rms + 1e-12))
        rms_list.append(round(rms_db, 2))
        
        peak = float(np.max(np.abs(chunk)))
        peak_db = float(20 * np.log10(peak + 1e-12))
        peak_list.append(round(peak_db, 2))
        
        # 50ms 原始底噪 P10 (原始 dBFS 刻度，用于与 rms_db 同比判定 is_voiced)
        n_sub = len(chunk) // sub_len
        if n_sub > 0:
            sub_rms = np.sqrt(np.mean(chunk[:n_sub*sub_len].reshape(n_sub, sub_len)**2, axis=1))
            nf_db = float(20 * np.log10(np.percentile(sub_rms, 10) + 1e-12))
        else:
            nf_db = -99.0
        noise_floor_list.append(round(nf_db, 2))
        
        is_voiced = (rms_db > (nf_db + 7.0)) and (rms_db > -42.0)
        is_voiced_list.append(bool(is_voiced))
        
        # 2. 频域
        fft = np.abs(np.fft.rfft(chunk))
        freqs = np.fft.rfftfreq(len(chunk), 1/sr)
        p_spec = fft ** 2
        total_p = float(np.sum(p_spec) + 1e-12)
        
        centroid = float(np.sum(freqs * p_spec) / total_p)
        centroid_list.append(round(centroid, 1))
        
        cum_p = np.cumsum(p_spec)
        rolloff_idx = np.searchsorted(cum_p, cum_p[-1] * 0.85)
        rolloff_list.append(round(float(freqs[min(rolloff_idx, len(freqs)-1)]), 1))
        
        hf_p = float(np.sum(p_spec[freqs > 1800]) / total_p * 100.0)
        hf_list.append(round(hf_p, 2))
        
        b_p = []
        for low, high in bands:
            m = (freqs >= low) & (freqs < high)
            ratio = float(np.sum(p_spec[m]) / total_p)
            b_p.append(float(np.log10(max(ratio, 1e-5))))
        log_bands_list.append(b_p)
        
        # 3. 真实气流喷麦风压检测 (隔离男声基频，要求瞬态起始与高能量)
        # 气流风压集中在 20~80Hz 次低频气流扰动，男声基频在 85~160Hz，人声中频辅音在 250~1200Hz
        max_sub_plo = 0.0
        if n_sub > 0:
            sub_low_list = []
            sub_rms_list = []
            for s_idx in range(n_sub):
                sub_c = chunk[s_idx * sub_len : (s_idx + 1) * sub_len]
                norm_sub_c = norm_chunk[s_idx * sub_len : (s_idx + 1) * sub_len]
                s_rms = float(np.sqrt(np.mean(norm_sub_c**2)))
                sub_rms_list.append(s_rms)
                fft_sub = np.abs(np.fft.rfft(sub_c))
                freqs_sub = np.fft.rfftfreq(len(sub_c), 1/sr)
                p_sub_spec = fft_sub ** 2
                p_low = np.sum(p_sub_spec[(freqs_sub >= 20) & (freqs_sub < 80)])
                sub_low_list.append(p_low)
                
            med_low_e = float(np.median(sub_low_list)) + 1e-12
            for s_idx in range(n_sub):
                s_rms = sub_rms_list[s_idx]
                s_rms_db = 20 * np.log10(s_rms + 1e-12)
                # 能量门限：在归一化电平下短时必须 >= -28 dBFS (微弱语音或停顿呼吸绝不构成破坏性喷麦)
                if s_rms_db < -28.0:
                    continue
                p_low = sub_low_list[s_idx]
                # 瞬态起始门限：相对于本窗低频中位数有 >= 3.5 倍突变 (上升时间 < 25ms)
                if p_low / med_low_e < 3.5:
                    continue
                
                sub_c = chunk[s_idx * sub_len : (s_idx + 1) * sub_len]
                fft_sub = np.abs(np.fft.rfft(sub_c))
                freqs_sub = np.fft.rfftfreq(len(sub_c), 1/sr)
                p_sub_spec = fft_sub ** 2
                p_sub_mid = np.sum(p_sub_spec[(freqs_sub >= 250) & (freqs_sub < 1200)]) + 1e-12
                r_sub = float(p_low / p_sub_mid)
                if r_sub > max_sub_plo:
                    max_sub_plo = r_sub
        plosive_ratios.append(round(max_sub_plo, 2))
        
        p_sib = np.sum(p_spec[(freqs >= 5000) & (freqs < 9000)])
        p_vocal = np.sum(p_spec[(freqs >= 1000) & (freqs < 4000)]) + 1e-12
        sibilance_ratios.append(round(float(p_sib / p_vocal), 3))
        
    # 流式原生采样率多声道削波检测与严重度分析 (恒定极低内存占用，杜绝单声道混音衰减漏判单通道削波)
    if skip_clipping_scan:
        clip_counts = [0] * len(times)
    else:
        native_severity: Dict[str, Any] = {}
        clip_counts = stream_scan_clipping_timeline(
            abs_input, ffmpeg_exe=ffmpeg_exe, win_s=win_s, hop_s=hop_s,
            n_expected=len(times), severity_out=native_severity
        )
        if native_severity:
            # 取原生多声道与单声道检测中更严格的结果，避免单通道过载被 L+R 平均稀释
            if (
                native_severity["clipped_ratio"] > clipping_analysis["clipped_ratio"]
                or native_severity["voiced_crest_factor_db"] < clipping_analysis["voiced_crest_factor_db"]
                or native_severity["is_severe_irreparable"]
            ):
                clipping_analysis = native_severity
        
    return {
        "file": input_file,
        "sample_rate": sr,
        "duration_seconds": round(total_sec, 2),
        "_audio_mono": sig_mono,
        "clipping_analysis": clipping_analysis,
        "norm_gain_applied_db": round(norm_gain_db, 2),
        "timeline": {
            "times": times,
            "rms_db": rms_list,
            "peak_db": peak_list,
            "noise_floor_db": noise_floor_list,
            "is_voiced": is_voiced_list,
            "centroid_hz": centroid_list,
            "rolloff_85_hz": rolloff_list,
            "hf_ratio_pct": hf_list,
            "log_bands": log_bands_list,
            "clip_counts": clip_counts,
            "plosive_ratios": plosive_ratios,
            "sibilance_ratios": sibilance_ratios
        }
    }

def estimate_speech_flux_percentile(sig: np.ndarray, sr: int, p: float = 95.0, n_samples: int = 60) -> float:
    """快速抽样估算音频中正常发音相邻窗口频谱跳变的 p 百分位分布基线"""
    if len(sig) < sr * 1.0:
        return 0.85
    sub_len = int(0.25 * sr)
    max_idx = len(sig) - sub_len * 2
    if max_idx <= 0:
        return 0.85
    sample_starts = np.linspace(0, max_idx, min(n_samples, max(10, max_idx // sub_len))).astype(int)
    diffs = []
    freqs = np.fft.rfftfreq(sub_len, 1.0 / sr)
    for idx in sample_starts:
        w1 = sig[idx : idx + sub_len]
        w2 = sig[idx + sub_len : idx + sub_len * 2]
        rms1 = float(np.sqrt(np.mean(w1**2)))
        rms2 = float(np.sqrt(np.mean(w2**2)))
        if rms1 >= 0.005 and rms2 >= 0.005:
            f1 = np.abs(np.fft.rfft(w1))**2
            f2 = np.abs(np.fft.rfft(w2))**2
            tot1 = np.sum(f1) + 1e-12
            tot2 = np.sum(f2) + 1e-12
            hf1 = np.sum(f1[freqs > 1000]) / tot1
            hf2 = np.sum(f2[freqs > 1000]) / tot2
            c1 = np.sum(freqs * f1) / tot1
            c2 = np.sum(freqs * f2) / tot2
            c_diff = abs(c2 - c1) / (max(c1, c2) + 1e-6)
            diffs.append(float(abs(hf2 - hf1) + c_diff))
    if len(diffs) >= 5:
        return float(np.percentile(diffs, p))
    return 0.85

def refine_splice_boundary(
    sig: np.ndarray,
    sr: int,
    t_approx: float,
    search_radius_s: float = 1.5,
    sub_step_s: float = 0.25,
    spectral_flux_threshold: Optional[float] = None
) -> float:
    """
    精确定位剪辑拼接或断层边界，消除 2s 分析窗带来的 1s 粗粒度滞后。
    
    两步策略（顺序对调）：
    1. 【先找静音】：粗估点前后 +/- search_radius_s 内，若存在 >=150ms 且电平低于门限 (rms < 0.005) 的停顿，
       剪辑点通常就在停顿处，直接取距离 t_approx 最近的停顿中点作为边界。
    2. 【找不到停顿再看频谱跳变】：若该区间为连续发音无停顿，再以 0.25s 子窗测算频谱跳变；
       门限基于正常发音跳变分布设定（按本音频正常语音跳变第 95 百分位，杜绝固定低门限误选正常发音音节变化）。
    """
    if len(sig) == 0 or sr <= 0:
        return round(t_approx, 2)
    t_min = max(0.0, t_approx - search_radius_s)
    t_max = min(len(sig) / sr - sub_step_s * 2, t_approx + search_radius_s)
    if t_max <= t_min:
        return round(t_approx, 2)

    # -----------------------------------------------------------------
    # 第 1 步：优先寻找停顿/静音区 (剪辑拼接点通常落入断句停顿与呼吸空隙)
    # -----------------------------------------------------------------
    hop_s = 0.05
    win_s = 0.1
    win_samples = int(win_s * sr)
    hop_samples = int(hop_s * sr)
    start_idx = int(t_min * sr)
    end_idx = int(t_max * sr)
    if end_idx - start_idx > win_samples:
        region = sig[start_idx:end_idx]
        n_frames = (len(region) - win_samples) // hop_samples
        if n_frames > 2:
            frame_rms = [
                float(np.sqrt(np.mean(region[i * hop_samples : i * hop_samples + win_samples]**2)))
                for i in range(n_frames)
            ]
            is_silent = [r < 0.005 for r in frame_rms]
            silence_ranges = []
            cur_start = None
            for i, sil in enumerate(is_silent):
                if sil:
                    if cur_start is None:
                        cur_start = i
                else:
                    if cur_start is not None:
                        if (i - cur_start) * hop_s >= 0.15:
                            s_t = t_min + cur_start * hop_s
                            e_t = t_min + i * hop_s + win_s
                            silence_ranges.append((s_t, e_t))
                        cur_start = None
            if cur_start is not None and (len(is_silent) - cur_start) * hop_s >= 0.15:
                s_t = t_min + cur_start * hop_s
                e_t = t_min + len(is_silent) * hop_s + win_s
                silence_ranges.append((s_t, e_t))

            if silence_ranges:
                best_mid = None
                min_dist = float('inf')
                for s_t, e_t in silence_ranges:
                    mid = (s_t + e_t) / 2.0
                    dist = abs(mid - t_approx)
                    if dist < min_dist:
                        min_dist = dist
                        best_mid = mid
                if best_mid is not None and min_dist <= search_radius_s:
                    return round(float(best_mid), 2)

    # -----------------------------------------------------------------
    # 第 2 步：找不到停顿时，说明剪辑发生在连续发音中，再使用频谱跳变细化
    # -----------------------------------------------------------------
    sub_len = int(sub_step_s * sr)
    t_candidates = np.arange(t_min, t_max, sub_step_s)
    diffs = []
    freqs = np.fft.rfftfreq(sub_len, 1.0 / sr)
    for t_c in t_candidates:
        idx0 = int(t_c * sr)
        idx1 = idx0 + sub_len
        idx2 = idx1 + sub_len
        w1 = sig[idx0:idx1]
        w2 = sig[idx1:idx2]
        if len(w1) < sub_len or len(w2) < sub_len:
            break
        rms1 = float(np.sqrt(np.mean(w1**2)))
        rms2 = float(np.sqrt(np.mean(w2**2)))
        if rms1 < 0.005 or rms2 < 0.005:
            diffs.append(0.0)
            continue
        f1 = np.abs(np.fft.rfft(w1))**2
        f2 = np.abs(np.fft.rfft(w2))**2
        tot1 = np.sum(f1) + 1e-12
        tot2 = np.sum(f2) + 1e-12
        hf1 = np.sum(f1[freqs > 1000]) / tot1
        hf2 = np.sum(f2[freqs > 1000]) / tot2
        c1 = np.sum(freqs * f1) / tot1
        c2 = np.sum(freqs * f2) / tot2
        c_diff = abs(c2 - c1) / (max(c1, c2) + 1e-6)
        diff = float(abs(hf2 - hf1) + c_diff)
        diffs.append(diff)

    valid_diffs = [d for d in diffs if d > 0.0]
    if valid_diffs:
        med_diff = float(np.median(valid_diffs))
        flux_threshold = spectral_flux_threshold if spectral_flux_threshold is not None else max(0.85, med_diff * 1.4)
        max_d = float(np.max(diffs))
        if max_d >= flux_threshold and max_d > med_diff * 1.3:
            best_idx = int(np.argmax(diffs))
            return round(float(t_candidates[best_idx] + sub_step_s), 2)

    return round(t_approx, 2)

def find_splices(F: np.ndarray, k: int = 4, thr: float = 2.5) -> Tuple[np.ndarray, np.ndarray]:
    """
    变点检测：滑动欧氏距离 + 稳健 MAD Z-Score 与绝对距离跳变双门禁
    F: (T, D) 频段对数特征
    """
    if len(F) <= 2 * k:
        return np.array([], dtype=int), np.array([])
    
    d = np.array([
        np.linalg.norm(F[i-k:i].mean(axis=0) - F[i:i+k].mean(axis=0))
        for i in range(k, len(F) - k)
    ])
    med = float(np.median(d))
    mad = float(1.4826 * np.median(np.abs(d - med)) + 1e-9)
    z_dist = (d - med) / mad
    
    peaks_z, _ = signal.find_peaks(z_dist, height=thr, distance=k)
    peaks_d, _ = signal.find_peaks(d, height=max(0.90, med * 1.8), distance=k)
    peaks = np.unique(np.concatenate([peaks_z, peaks_d]))
    peaks = np.sort(peaks)
    return peaks + k, z_dist

def diagnose_audio(
    input_file: str,
    ffmpeg_exe: str = "ffmpeg",
    output_html: Optional[str] = None,
    output_json: Optional[str] = None,
    output_audacity: Optional[str] = None,
    output_reaper: Optional[str] = None,
    export_daw_markers: bool = False,
    save_files: bool = True,
    skip_clipping_scan: bool = False
) -> Dict[str, Any]:
    """
    全量自动诊断分析管线 (v7 工业级声学诊断引擎)
    """
    data = extract_feature_timeline(input_file, ffmpeg_exe=ffmpeg_exe, skip_clipping_scan=skip_clipping_scan)
    tl = data["timeline"]
    times = np.array(tl["times"])
    rms_arr = np.array(tl["rms_db"])
    centroid_arr = np.array(tl["centroid_hz"])
    hf_arr = np.array(tl["hf_ratio_pct"])
    nf_arr = np.array(tl["noise_floor_db"])
    is_voiced_arr = np.array(tl["is_voiced"])
    clip_arr = np.array(tl["clip_counts"])
    plosive_arr = np.array(tl["plosive_ratios"])
    F = np.array(tl["log_bands"])
    
    total_dur = data["duration_seconds"]
    
    # 全局有声基准（以自身稳态语音中位数为准，杜绝外部硬编码预设）
    voiced_indices = np.where(is_voiced_arr)[0]
    if len(voiced_indices) > 0:
        base_rms = float(np.median(rms_arr[voiced_indices]))
        base_c = float(np.median(centroid_arr[voiced_indices]))
        base_hf = float(np.median(hf_arr[voiced_indices]))
        base_nf = float(np.median(nf_arr[voiced_indices]))
    else:
        base_rms, base_c, base_hf, base_nf = -40.0, 350.0, 1.0, -60.0

    # 变点检测 (滑动欧氏距离)
    k_eff = max(2, min(4, len(F) // 5)) if len(F) >= 8 else 2
    change_indices, z_dist = find_splices(F, k=k_eff, thr=2.5)
    
    # 精细化变点边界 (基于窗口起点 idx * hop_s，配合停顿吸附与频谱通量细化，彻底消除延迟)
    sig_mono = data.get("_audio_mono")
    sig_sr = data.get("sample_rate", 22050)
    flux_p95 = estimate_speech_flux_percentile(sig_mono, sig_sr, p=95.0) if sig_mono is not None and len(sig_mono) > 0 else 0.85
    detected_cuts = [0.0]
    for idx in change_indices:
        t_approx = float(idx * 1.0)
        if sig_mono is not None and len(sig_mono) > 0:
            t_refined = refine_splice_boundary(sig_mono, sig_sr, t_approx, search_radius_s=1.5, sub_step_s=0.25, spectral_flux_threshold=flux_p95)
        else:
            t_refined = round(t_approx, 2)
        detected_cuts.append(t_refined)
    detected_cuts.append(round(total_dur, 2))
    detected_cuts = sorted(list(set(detected_cuts)))
    
    issues = []
    
    # 1. 变点段落分析：识别音色断层与局部沉闷/尖锐 (严格依赖变点证据与 >=5s 持续度，杜绝词间正常音色起伏误判)
    if len(change_indices) > 0:
        for i in range(len(detected_cuts) - 1):
            t0, t1 = detected_cuts[i], detected_cuts[i+1]
            seg_dur = t1 - t0
            min_dur = min(5.0, max(3.0, total_dur * 0.35))
            if seg_dur < min_dur: continue
            
            seg_mask = (times >= t0) & (times <= t1) & is_voiced_arr
            if np.sum(seg_mask) < 4: continue
            
            # 使用整段中位数 (Median) 替代均值，抵御单字音节的自然起伏
            seg_c = float(np.median(centroid_arr[seg_mask]))
            seg_hf = float(np.median(hf_arr[seg_mask]))
            seg_rms = float(np.median(rms_arr[seg_mask]))
            
            delta_c_pct = (seg_c - base_c) / (base_c + 1e-6) * 100.0
            delta_hf_pct = (seg_hf - base_hf) / (base_hf + 1e-6) * 100.0
            delta_rms_db = seg_rms - base_rms
            
            # 变暗/发闷断层 (双层门禁：宽松报告供听审复核，严格严重级才触发自动自愈)
            is_muffled = (delta_c_pct < -15.0 and delta_hf_pct < -25.0) or (delta_hf_pct < -25.0 and delta_c_pct < -5.0)
            if is_muffled:
                conf = min(0.99, max(0.50, (abs(delta_c_pct) / 30.0) * (abs(delta_hf_pct) / 45.0) * 0.95))
                # 只有质心下降超过 30%、高频损失过半且置信度 >= 0.90 才评定为严重 (母带自动自愈准入门槛)
                is_severe = (delta_c_pct < -30.0 and delta_hf_pct < -48.0 and conf >= 0.90)
                is_moderate = (delta_c_pct < -20.0 and delta_hf_pct < -35.0) or (delta_hf_pct < -35.0 and delta_c_pct < -10.0)
                severity = "严重" if is_severe else ("中等" if is_moderate else "轻微")
                
                # 对断层终点进行定向边界细化校准 (避免因粗变点估计偏早导致终点被早报约 1 秒)
                t1_refined = t1
                next_bound = detected_cuts[i + 2] if (i + 2) < len(detected_cuts) else total_dur
                if sig_mono is not None and len(sig_mono) > 0 and t1 < total_dur:
                    t1_candidate = refine_splice_boundary(sig_mono, sig_sr, t1, search_radius_s=1.5, sub_step_s=0.25, spectral_flux_threshold=flux_p95)
                    t1_candidate = min(t1_candidate, next_bound)
                    if t1_candidate > t0 + 2.5 and t1_candidate <= total_dur:
                        t1_refined = t1_candidate
                        seg_dur = t1_refined - t0

                issues.append({
                    "type": "音色断层",
                    "subtype": "沉闷发暗",
                    "severity": severity,
                    "start_sec": round(t0, 1),
                    "end_sec": round(t1_refined, 1),
                    "duration": round(seg_dur, 1),
                    "metrics_delta": {
                        "delta_centroid_pct": round(delta_c_pct, 1),
                        "delta_hf_pct": round(delta_hf_pct, 1),
                        "delta_rms_db": round(delta_rms_db, 1),
                        "segment_centroid_hz": round(seg_c, 1),
                        "baseline_centroid_hz": round(base_c, 1)
                    },
                    "confidence": round(conf, 2),
                    "suggested_action": "自适应零相位频谱匹配 (Spectral Match EQ) + 宏观电平找平",
                    "description": f"发暗发闷: 质心 {delta_c_pct:.1f}%，>1.8k占比 {delta_hf_pct:.1f}%，电平 {delta_rms_db:.1f}dB"
                })
            # 异常突增/尖锐毛刺断层
            elif delta_c_pct > 35.0 and delta_hf_pct > 55.0:
                conf = min(0.95, max(0.65, (delta_c_pct / 45.0) * 0.88))
                t1_refined = t1
                next_bound = detected_cuts[i + 2] if (i + 2) < len(detected_cuts) else total_dur
                if sig_mono is not None and len(sig_mono) > 0 and t1 < total_dur:
                    t1_candidate = refine_splice_boundary(sig_mono, sig_sr, t1, search_radius_s=1.5, sub_step_s=0.25, spectral_flux_threshold=flux_p95)
                    t1_candidate = min(t1_candidate, next_bound)
                    if t1_candidate > t0 + 2.5 and t1_candidate <= total_dur:
                        t1_refined = t1_candidate
                        seg_dur = t1_refined - t0

                issues.append({
                    "type": "音色断层",
                    "subtype": "尖锐突变",
                    "severity": "中等",
                    "start_sec": round(t0, 1),
                    "end_sec": round(t1_refined, 1),
                    "duration": round(seg_dur, 1),
                    "metrics_delta": {
                        "delta_centroid_pct": round(delta_c_pct, 1),
                        "delta_hf_pct": round(delta_hf_pct, 1),
                        "delta_rms_db": round(delta_rms_db, 1),
                        "segment_centroid_hz": round(seg_c, 1),
                        "baseline_centroid_hz": round(base_c, 1)
                    },
                    "confidence": round(conf, 2),
                    "suggested_action": "动态频谱柔化平滑",
                    "description": f"尖锐毛刺: 质心 +{delta_c_pct:.1f}%，>1.8k占比 +{delta_hf_pct:.1f}%，电平 {delta_rms_db:.1f}dB"
                })

    # 2. 扫描静音断层 / 停顿死寂 (动态基于底噪判定，避免绝对 -38dB 误杀安静录音)
    silence_threshold = max(-48.0, min(-36.0, base_nf + 6.0))
    silence_mask = rms_arr < silence_threshold
    sil_runs = []
    s_cur = None
    for idx, is_sil in enumerate(silence_mask):
        if is_sil and s_cur is None: s_cur = idx
        elif not is_sil and s_cur is not None:
            dur = times[idx] - times[s_cur]
            if dur >= 3.5:
                sil_runs.append((times[s_cur] - 1.0, times[idx] - 1.0, dur))
            s_cur = None
    if s_cur is not None:
        t_sil_start = max(0.0, float(times[s_cur]) - 1.0)
        t_sil_end = float(total_dur)
        dur = t_sil_end - t_sil_start
        if dur >= 3.5:
            sil_runs.append((t_sil_start, t_sil_end, dur))
            
    for t0, t1, dur in sil_runs:
        sev = "严重" if dur >= 8.0 else ("中等" if dur >= 5.0 else "轻微")
        issues.append({
            "type": "长停顿断层",
            "severity": sev,
            "start_sec": round(max(0.0, t0), 1),
            "end_sec": round(min(total_dur, t1), 1),
            "duration": round(dur, 1),
            "metrics_delta": {"silence_duration_s": round(dur, 1)},
            "confidence": 0.95,
            "suggested_action": "波形首尾/间隙智能裁切 (Trim Silence)",
            "description": f"连续停顿空白持续 {dur:.1f} 秒 (门限 {silence_threshold:.1f} dB)"
        })
        
    # 3. 扫描硬削波 (连续平顶游程统计与不可逆方波化分级)
    clip_analysis = data.get("clipping_analysis", {})
    is_severe_clipped = clip_analysis.get("is_severe_irreparable", False)
    if is_severe_clipped:
        c_ratio = clip_analysis.get("clipped_ratio", 0.0) * 100.0
        cf_db = clip_analysis.get("voiced_crest_factor_db", 0.0)
        issues.insert(0, {
            "type": "严重方波化失真",
            "severity": "严重",
            "start_sec": 0.0,
            "end_sec": total_dur,
            "duration": total_dur,
            "metrics_delta": {
                "clipped_ratio_pct": round(c_ratio, 2),
                "crest_factor_db": round(cf_db, 2)
            },
            "confidence": 0.99,
            "suggested_action": "源头将剪辑软件（如剪映 / Premiere / DaVinci）工程增益调回 0 dB 并关闭重复增益后重新导出；若无法重导建议改用生成式 AI 人声修复模型 (VoiceFixer / Adobe Podcast Enhance)",
            "description": f"削波样点高达 {c_ratio:.1f}%, 峰均比仅 {cf_db:.1f} dB (方波化物理信息丢失，传统插值无法还原)"
        })

    clip_mask = clip_arr >= 4
    if np.any(clip_mask):
        indices = np.where(clip_mask)[0]
        groups = np.split(indices, np.where(np.diff(indices) > 2)[0] + 1)
        for g in groups:
            if len(g) > 0:
                t0 = max(0.0, times[g[0]] - 1.0)
                t1 = min(total_dur, times[g[-1]] + 1.0)
                total_runs_count = int(np.sum(clip_arr[g]))
                issues.append({
                    "type": "硬削波截顶",
                    "severity": "严重" if total_runs_count > 30 else ("中等" if total_runs_count > 10 else "轻微"),
                    "start_sec": round(t0, 1),
                    "end_sec": round(t1, 1),
                    "duration": round(t1 - t0, 1),
                    "metrics_delta": {"clipping_runs": total_runs_count},
                    "confidence": 0.95,
                    "suggested_action": "三次样条插值去削波 (Auto Declip)",
                    "description": f"检测到 {total_runs_count} 个平顶截顶游程 (方波化失真)"
                })

    # 4. 扫描喷麦风压 (短时 50ms 峰值能量比 R > 10.0，隔离人声基频并要求瞬态突变)
    plosive_mask = plosive_arr > 10.0
    if np.any(plosive_mask):
        p_idx = np.where(plosive_mask)[0]
        p_groups = np.split(p_idx, np.where(np.diff(p_idx) > 2)[0] + 1)
        for g in p_groups:
            if len(g) >= 1:
                t0 = max(0.0, times[g[0]] - 0.5)
                t1 = min(total_dur, times[g[-1]] + 0.5)
                # 削波抑制防线：若该时间段内存在削波平顶游程，削波方波自身伴随虚假次低频与谐波，绝不误判为喷麦
                if np.any(clip_arr[g] >= 4) or (is_severe_clipped and np.any(clip_arr[g] > 0)):
                    continue
                max_r = float(np.max(plosive_arr[g]))
                issues.append({
                    "type": "喷麦冲击",
                    "severity": "严重" if max_r > 18.0 else ("中等" if max_r > 12.0 else "轻微"),
                    "start_sec": round(t0, 1),
                    "end_sec": round(t1, 1),
                    "duration": round(t1 - t0, 1),
                    "metrics_delta": {"max_plosive_ratio": max_r},
                    "confidence": 0.90,
                    "suggested_action": "互补零相位动态去喷麦 (Dynamic Deplosive)",
                    "description": f"短时低频风压脉冲能量比 R={max_r:.1f}"
                })

    # 5. 扫描底噪阶跃跳变 (如音乐伴奏进入)
    for i in range(len(detected_cuts) - 1):
        t0, t1 = detected_cuts[i], detected_cuts[i+1]
        if t1 - t0 < 8.0: continue
        seg_mask = (times >= t0) & (times <= t1)
        if np.sum(seg_mask) < 5: continue
        seg_nf = float(np.percentile(nf_arr[seg_mask], 20))
        delta_nf = seg_nf - base_nf
        if delta_nf > 8.0 and t0 > 10.0:
            issues.append({
                "type": "底噪/音乐跳变",
                "severity": "中等",
                "start_sec": round(t0, 1),
                "end_sec": round(t1, 1),
                "duration": round(t1 - t0, 1),
                "metrics_delta": {"delta_noise_floor_db": round(delta_nf, 1), "segment_nf": round(seg_nf, 1), "base_nf": round(base_nf, 1)},
                "confidence": 0.90,
                "suggested_action": "下限自适应时变维纳降噪 (防止吞噬伴奏音乐)",
                "description": f"底噪/持续能量突增 +{delta_nf:.1f} dB (可能为音乐伴奏或空调噪)"
            })

    # 排序：优先按时间，或按严重度
    severity_rank = {"严重": 0, "中等": 1, "轻微": 2}
    issues.sort(key=lambda x: (x["start_sec"]))
    
    result = {
        "status": "success",
        "file": os.path.abspath(input_file),
        "duration_seconds": total_dur,
        "sample_rate": data["sample_rate"],
        "baseline": {
            "speech_rms_dbfs": round(base_rms, 2),
            "spectral_centroid_hz": round(base_c, 1),
            "hf_ratio_pct": round(base_hf, 2),
            "noise_floor_dbfs": round(base_nf, 2)
        },
        "issues_count": len(issues),
        "issues": issues,
        "clipping_analysis": clip_analysis,
        "timeline_sample_rate_s": 1.0,
        "saved_json": None,
        "saved_html": None,
        "saved_audacity": None,
        "saved_reaper": None
    }
    
    # 仅在 save_files=True 时导出物理文件，杜绝母带自动自愈时生成冗余垃圾文件
    if save_files:
        base_name, _ = os.path.splitext(input_file)
        json_path = output_json or f"{base_name}_issues.json"
        html_path = output_html or f"{base_name}_diagnose.html"
        result["saved_json"] = os.path.abspath(json_path)
        result["saved_html"] = os.path.abspath(html_path)

        # 导出 Audacity 标签
        if export_daw_markers or output_audacity:
            audacity_path = output_audacity or f"{base_name}_audacity_labels.txt"
            os.makedirs(os.path.dirname(os.path.abspath(audacity_path)), exist_ok=True)
            with open(audacity_path, "w", encoding="utf-8") as f:
                for iss in issues:
                    f.write(f"{iss['start_sec']:.3f}\t{iss['end_sec']:.3f}\t[{iss['severity']}]{iss['type']}: {iss['description']}\n")
            result["saved_audacity"] = os.path.abspath(audacity_path)

        # 导出 Reaper CSV
        if export_daw_markers or output_reaper:
            reaper_path = output_reaper or f"{base_name}_reaper_markers.csv"
            os.makedirs(os.path.dirname(os.path.abspath(reaper_path)), exist_ok=True)
            with open(reaper_path, "w", encoding="utf-8") as f:
                f.write("#,Name,Start,End,Length,Color\n")
                color_map = {"严重": "#ff3b30", "中等": "#ff9500", "轻微": "#34c759"}
                for idx, iss in enumerate(issues, 1):
                    s_sec = iss['start_sec']
                    e_sec = iss['end_sec']
                    dur_sec = iss['duration']
                    col = color_map.get(iss['severity'], "#007aff")
                    
                    def fmt_time(t):
                        h = int(t // 3600)
                        m = int((t % 3600) // 60)
                        s = t % 60
                        return f"{h:02d}:{m:02d}:{s:06.3f}"
                        
                    f.write(f"R{idx},[{iss['severity']}]{iss['type']}, {fmt_time(s_sec)},{fmt_time(e_sec)},{fmt_time(dur_sec)},{col}\n")
            result["saved_reaper"] = os.path.abspath(reaper_path)

        # 导出 HTML 报告与 JSON 数据 (确保父目录存在且 saved_* 字段写入 JSON)
        generate_html_report(result, tl, input_file, html_path)
        os.makedirs(os.path.dirname(os.path.abspath(json_path)), exist_ok=True)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)

    return result

def generate_html_report(result: Dict[str, Any], tl: Dict[str, Any], input_file: str, html_path: str):
    """
    生成现代化自包含交互式 HTML 诊断报告 (内嵌播放器、热力条、曲线图与点播)
    """
    issues = result["issues"]
    total_dur = float(result.get("duration_seconds", 0.0))
    if not math.isfinite(total_dur) or total_dur < 0.0:
        total_dur = 0.0
    sample_rate_val = int(result.get("sample_rate", 0))
    base_info = result.get("baseline", {})
    base_rms_str = html.escape(str(base_info.get("speech_rms_dbfs", 0.0)), quote=True)
    base_c_str = html.escape(str(base_info.get("spectral_centroid_hz", 0.0)), quote=True)
    base_hf_str = html.escape(str(base_info.get("hf_ratio_pct", 0.0)), quote=True)
    base_nf_str = html.escape(str(base_info.get("noise_floor_dbfs", 0.0)), quote=True)

    abs_input = os.path.abspath(input_file)
    abs_html = os.path.abspath(html_path)
    os.makedirs(os.path.dirname(abs_html), exist_ok=True)

    filename = os.path.basename(abs_input)
    safe_filename = html.escape(filename, quote=True)
    try:
        rel_audio = os.path.relpath(abs_input, os.path.dirname(abs_html)).replace("\\", "/")
        audio_src_url = html.escape(urllib.parse.quote(rel_audio, safe="/"), quote=True)
    except ValueError:
        # Windows 跨盘符场景使用标准 file:/// URI
        audio_src_url = html.escape(Path(abs_input).as_uri(), quote=True)
    
    # 按分钟统计热力图
    n_minutes = max(1, int(np.ceil(total_dur / 60.0)))
    minute_severities = ["none"] * n_minutes
    for iss in issues:
        s_t = float(iss.get("start_sec", 0.0))
        e_t = float(iss.get("end_sec", s_t))
        m_start = max(0, min(n_minutes - 1, int(s_t // 60)))
        m_end = max(m_start, min(n_minutes - 1, int(e_t // 60)))
        sev = str(iss.get("severity", "轻微"))
        for m in range(m_start, m_end + 1):
            if sev == "严重":
                minute_severities[m] = "critical"
            elif sev == "中等" and minute_severities[m] != "critical":
                minute_severities[m] = "warning"
            elif sev == "轻微" and minute_severities[m] == "none":
                minute_severities[m] = "notice"

    # 抽样时间线曲线 (为了让 HTML 紧凑流畅，按 2s 抽样约 1600 点)
    step = 2
    sampled_t = tl["times"][::step]
    sampled_rms = tl["rms_db"][::step]
    sampled_centroid = tl["centroid_hz"][::step]
    sampled_hf = tl["hf_ratio_pct"][::step]
    
    # 严格安全序列化到前端 <script> (转义 <, >, &, 行分隔符防 <!-- 与 </script> 逃逸)
    js_times = _safe_json_for_script(sampled_t)
    js_rms = _safe_json_for_script(sampled_rms)
    js_centroid = _safe_json_for_script(sampled_centroid)
    js_hf = _safe_json_for_script(sampled_hf)
    js_issues = _safe_json_for_script(issues)

    row_parts = []
    for idx, iss in enumerate(issues):
        s_val = float(iss.get("start_sec", 0.0))
        e_val = float(iss.get("end_sec", s_val))
        d_val = float(iss.get("duration", round(max(0.0, e_val - s_val), 1)))
        sev_str = str(iss.get("severity", "轻微"))
        tag_cls = "critical" if sev_str == "严重" else ("warning" if sev_str == "中等" else "notice")
        row_parts.append(f'''
        <tr>
          <td><input type="checkbox" class="issue-check" data-idx="{idx}" checked></td>
          <td><span class="tag tag-{tag_cls}">{html.escape(sev_str, quote=True)}</span></td>
          <td><strong>{int(s_val//60):02d}:{int(s_val%60):02d} – {int(e_val//60):02d}:{int(e_val%60):02d}</strong><br><span style="color:var(--text-secondary);font-size:11px;">({s_val:.1f}s~{e_val:.1f}s)</span></td>
          <td>{d_val:.1f}s</td>
          <td><strong>{html.escape(str(iss.get("type", "")), quote=True)}</strong></td>
          <td>{html.escape(str(iss.get("description", "")), quote=True)}</td>
          <td style="color:var(--text-secondary);font-size:12px;">{html.escape(str(iss.get("suggested_action", "定向平滑处理")), quote=True)}</td>
          <td><button class="btn-play" onclick="playRange({s_val}, {e_val})">▶ 试听</button></td>
        </tr>
        ''')
    issue_rows_html = "".join(row_parts)
    
    html_content = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>音频声学诊断报告 - {safe_filename}</title>
<style>
  :root {{
    --bg-dark: #0f1117;
    --card-bg: #181b24;
    --card-border: #262b38;
    --text-primary: #e6edf3;
    --text-secondary: #8b949e;
    --accent: #58a6ff;
    --crit: #ff4d4f;
    --warn: #faad14;
    --info: #13c2c2;
    --success: #52c41a;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: var(--bg-dark);
    color: var(--text-primary);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    padding: 24px;
    line-height: 1.5;
  }}
  .container {{ max-width: 1400px; margin: 0 auto; }}
  .header {{
    background: var(--card-bg);
    border: 1px solid var(--card-border);
    border-radius: 12px;
    padding: 24px;
    margin-bottom: 20px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 16px;
  }}
  .header h1 {{ font-size: 24px; color: #fff; margin-bottom: 6px; }}
  .header .meta {{ color: var(--text-secondary); font-size: 14px; }}
  .badge-count {{
    display: inline-flex;
    align-items: center;
    background: rgba(255, 77, 79, 0.15);
    border: 1px solid var(--crit);
    color: var(--crit);
    font-weight: bold;
    padding: 6px 14px;
    border-radius: 20px;
    font-size: 15px;
  }}
  .grid-metrics {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 16px;
    margin-bottom: 20px;
  }}
  .metric-card {{
    background: var(--card-bg);
    border: 1px solid var(--card-border);
    border-radius: 10px;
    padding: 16px;
  }}
  .metric-card .title {{ font-size: 13px; color: var(--text-secondary); margin-bottom: 4px; }}
  .metric-card .val {{ font-size: 22px; font-weight: bold; color: #fff; }}
  
  .card {{
    background: var(--card-bg);
    border: 1px solid var(--card-border);
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 20px;
  }}
  .card-title {{ font-size: 16px; font-weight: 600; margin-bottom: 14px; color: #fff; display: flex; justify-content: space-between; }}
  
  /* 热力图条 */
  .heatmap-bar {{
    display: flex;
    height: 28px;
    border-radius: 6px;
    overflow: hidden;
    background: #1e222d;
    border: 1px solid var(--card-border);
    margin-bottom: 10px;
  }}
  .heat-cell {{
    flex: 1;
    height: 100%;
    cursor: pointer;
    transition: opacity 0.15s;
    position: relative;
  }}
  .heat-cell:hover {{ opacity: 0.8; filter: brightness(1.2); }}
  .heat-none {{ background: #262c3a; }}
  .heat-notice {{ background: #13c2c2; }}
  .heat-warning {{ background: #faad14; }}
  .heat-critical {{ background: #ff4d4f; }}

  /* 音频播放器条 */
  .player-box {{
    background: #141720;
    border: 1px solid var(--card-border);
    border-radius: 8px;
    padding: 12px 16px;
    display: flex;
    align-items: center;
    gap: 16px;
    margin-bottom: 16px;
  }}
  audio {{ flex: 1; height: 38px; outline: none; }}
  
  /* 时间线图表 Canvas */
  .canvas-box {{
    position: relative;
    width: 100%;
    height: 260px;
    background: #13161f;
    border-radius: 8px;
    border: 1px solid var(--card-border);
    overflow: hidden;
  }}
  canvas {{ width: 100%; height: 100%; display: block; }}
  
  /* 问题列表表格 */
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 14px;
    text-align: left;
  }}
  th {{
    background: #1e2330;
    color: var(--text-secondary);
    font-weight: 600;
    padding: 12px 14px;
    border-bottom: 1px solid var(--card-border);
  }}
  td {{
    padding: 12px 14px;
    border-bottom: 1px solid #202533;
    color: var(--text-primary);
  }}
  tr:hover td {{ background: rgba(88, 166, 255, 0.05); }}
  .tag {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 4px;
    font-size: 12px;
    font-weight: 600;
  }}
  .tag-critical {{ background: rgba(255, 77, 79, 0.2); color: #ff7875; border: 1px solid #ff4d4f; }}
  .tag-warning {{ background: rgba(250, 173, 20, 0.2); color: #ffc069; border: 1px solid #faad14; }}
  .tag-notice {{ background: rgba(19, 194, 194, 0.2); color: #5cdbd3; border: 1px solid #13c2c2; }}
  
  .btn-play {{
    background: var(--accent);
    color: #fff;
    border: none;
    padding: 4px 10px;
    border-radius: 4px;
    font-size: 12px;
    cursor: pointer;
    font-weight: 500;
    transition: opacity 0.2s;
  }}
  .btn-play:hover {{ opacity: 0.85; }}
  .btn-export {{
    background: #238636;
    color: #fff;
    border: none;
    padding: 8px 16px;
    border-radius: 6px;
    cursor: pointer;
    font-size: 14px;
    font-weight: 500;
  }}
  .btn-export:hover {{ opacity: 0.9; }}
</style>
</head>
<body>
<div class="container">

  <!-- 头部信息 -->
  <div class="header">
    <div>
      <h1>音频工业级声学诊断报告</h1>
      <div class="meta">
        文件：<strong>{safe_filename}</strong> ｜ 时长：<strong>{int(total_dur//60)}分{int(total_dur%60)}秒</strong> ({total_dur:.1f}s) ｜ 采样率：{sample_rate_val} Hz
      </div>
    </div>
    <div>
      <span class="badge-count">定位到 {len(issues)} 处声学问题</span>
    </div>
  </div>

  <!-- 全局基线度量 -->
  <div class="grid-metrics">
    <div class="metric-card">
      <div class="title">全局语音基准 RMS</div>
      <div class="val">{base_rms_str} dBFS</div>
    </div>
    <div class="metric-card">
      <div class="title">全局语音基准频谱质心</div>
      <div class="val">{base_c_str} Hz</div>
    </div>
    <div class="metric-card">
      <div class="title">高频 (>1.8kHz) 能量占比</div>
      <div class="val">{base_hf_str}%</div>
    </div>
    <div class="metric-card">
      <div class="title">环境噪底基线</div>
      <div class="val">{base_nf_str} dBFS</div>
    </div>
  </div>

  <!-- 分钟级热力总览 -->
  <div class="card">
    <div class="card-title">
      <span>全篇问题热力分布 (每格对应 1 分钟，点击跳转)</span>
      <span style="font-size:12px; color:var(--text-secondary);">
        <span style="color:#ff4d4f">■</span> 严重断层 
        <span style="color:#faad14">■</span> 中等异常 
        <span style="color:#13c2c2">■</span> 轻微事件 
        <span style="color:#262c3a">■</span> 正常
      </span>
    </div>
    <div class="heatmap-bar" id="heatBar">
      {"".join([f'<div class="heat-cell heat-{sev}" title="{m}:00~{m+1}:00" onclick="seekTo({m*60})"></div>' for m, sev in enumerate(minute_severities)])}
    </div>
  </div>

  <!-- 播放器与可视化时间线 -->
  <div class="card">
    <div class="card-title">
      <span>交互式波形与声学特征时间线</span>
      <span id="currentTime" style="font-size:13px; color:var(--accent);">00:00.0</span>
    </div>
    
    <div class="player-box">
      <audio id="audioPlayer" controls src="{audio_src_url}"></audio>
    </div>

    <div class="canvas-box">
      <canvas id="timelineCanvas"></canvas>
    </div>
    <div style="display:flex; justify-content:space-between; margin-top:8px; font-size:12px; color:var(--text-secondary);">
      <div>
        <span style="color:#58a6ff;">— RMS 电平 (dBFS)</span> &nbsp;&nbsp;
        <span style="color:#faad14;">— 频谱质心 (Hz)</span> &nbsp;&nbsp;
        <span style="color:#ff7875;">— 高频占比 (%)</span> &nbsp;&nbsp;
        <span style="color:rgba(255,77,79,0.35);">■ 异常遮罩</span>
      </div>
      <div>支持在曲线上点击任意位置定位试听</div>
    </div>
  </div>

  <!-- 问题清单与试听 -->
  <div class="card">
    <div class="card-title">
      <span>问题清单与精准试听确认 ({len(issues)} 项)</span>
      <button class="btn-export" onclick="exportConfirmedJSON()">导出已确认问题 JSON</button>
    </div>
    <table>
      <thead>
        <tr>
          <th width="40"><input type="checkbox" id="checkAll" checked onclick="toggleAllChecks(this)"></th>
          <th width="80">严重度</th>
          <th width="150">时间区间</th>
          <th width="80">时长</th>
          <th width="140">异常类型</th>
          <th>异常现象与偏离数据</th>
          <th width="200">建议对策</th>
          <th width="90">试听</th>
        </tr>
      </thead>
      <tbody>
        {issue_rows_html}
      </tbody>
    </table>
  </div>

</div>

<script>
  const times = {js_times};
  const rmsData = {js_rms};
  const centroidData = {js_centroid};
  const hfData = {js_hf};
  const issues = {js_issues};
  const totalDuration = {total_dur};

  const audio = document.getElementById("audioPlayer");
  const timeLabel = document.getElementById("currentTime");
  const canvas = document.getElementById("timelineCanvas");
  const ctx = canvas.getContext("2d");

  let playStopTimer = null;

  function resizeCanvas() {{
    canvas.width = canvas.parentElement.clientWidth * window.devicePixelRatio;
    canvas.height = canvas.parentElement.clientHeight * window.devicePixelRatio;
    drawTimeline();
  }}
  window.addEventListener("resize", resizeCanvas);

  function drawTimeline() {{
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    if (!totalDuration || totalDuration <= 0) return;

    // 1. 绘制异常区间背景色块
    issues.forEach(iss => {{
      const x0 = (iss.start_sec / totalDuration) * w;
      const x1 = (iss.end_sec / totalDuration) * w;
      const blockW = Math.max(2, x1 - x0);
      
      if (iss.severity === "严重") {{
        ctx.fillStyle = "rgba(255, 77, 79, 0.35)";
      }} else if (iss.severity === "中等") {{
        ctx.fillStyle = "rgba(250, 173, 20, 0.25)";
      }} else {{
        ctx.fillStyle = "rgba(19, 194, 194, 0.2)";
      }}
      ctx.fillRect(x0, 0, blockW, h);
    }});

    // 2. 绘制 RMS 曲线 (深蓝到亮蓝)
    ctx.beginPath();
    ctx.strokeStyle = "#58a6ff";
    ctx.lineWidth = 1.5;
    for (let i = 0; i < times.length; i++) {{
      const x = (times[i] / totalDuration) * w;
      // 映射 -50dB ~ 0dB
      const y = h - ((rmsData[i] + 50) / 50.0) * h;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }}
    ctx.stroke();

    // 3. 绘制频谱质心曲线 (橙黄)
    ctx.beginPath();
    ctx.strokeStyle = "#faad14";
    ctx.lineWidth = 1.2;
    for (let i = 0; i < times.length; i++) {{
      const x = (times[i] / totalDuration) * w;
      // 映射 100Hz ~ 1000Hz
      const y = h - ((centroidData[i] - 100) / 900.0) * h;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }}
    ctx.stroke();

    // 4. 绘制高频 (>1.8kHz) 占比曲线 (珊瑚红)
    ctx.beginPath();
    ctx.strokeStyle = "#ff7875";
    ctx.lineWidth = 1.2;
    for (let i = 0; i < times.length; i++) {{
      const x = (times[i] / totalDuration) * w;
      // 映射 0% ~ 100%
      const y = h - (Math.min(100, Math.max(0, hfData[i])) / 100.0) * h;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }}
    ctx.stroke();

    // 5. 播放游标线
    const curT = audio.currentTime;
    const curX = (curT / totalDuration) * w;
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(curX, 0);
    ctx.lineTo(curX, h);
    ctx.stroke();
  }}

  audio.addEventListener("timeupdate", () => {{
    const cur = audio.currentTime;
    const m = Math.floor(cur / 60);
    const s = (cur % 60).toFixed(1);
    timeLabel.innerText = `${{m.toString().padStart(2, '0')}}:${{s.padStart(4, '0')}}`;
    drawTimeline();
  }});

  canvas.addEventListener("click", (e) => {{
    if (playStopTimer) {{ clearTimeout(playStopTimer); playStopTimer = null; }}
    const rect = canvas.getBoundingClientRect();
    const clickX = e.clientX - rect.left;
    const pct = clickX / rect.width;
    audio.currentTime = pct * totalDuration;
    audio.play();
  }});

  function seekTo(sec) {{
    if (playStopTimer) {{ clearTimeout(playStopTimer); playStopTimer = null; }}
    audio.currentTime = sec;
    audio.play();
  }}

  function playRange(start, end) {{
    if (playStopTimer) clearTimeout(playStopTimer);
    audio.currentTime = Math.max(0, start - 0.5);
    audio.play();
    const durMs = (end - start + 1.0) * 1000;
    playStopTimer = setTimeout(() => {{
      audio.pause();
    }}, durMs);
  }}

  function toggleAllChecks(master) {{
    document.querySelectorAll(".issue-check").forEach(cb => cb.checked = master.checked);
  }}

  function exportConfirmedJSON() {{
    const confirmed = [];
    document.querySelectorAll(".issue-check").forEach(cb => {{
      if (cb.checked) {{
        const idx = parseInt(cb.getAttribute("data-idx"));
        confirmed.push(issues[idx]);
      }}
    }});
    const dataStr = "data:text/json;charset=utf-8," + encodeURIComponent(JSON.stringify(confirmed, null, 2));
    const dlAnchor = document.createElement("a");
    dlAnchor.setAttribute("href", dataStr);
    dlAnchor.setAttribute("download", "confirmed_issues.json");
    dlAnchor.click();
  }}

  setTimeout(resizeCanvas, 100);
</script>
</body>
</html>
"""
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_content)

def _sanitize_filename_token(val: Any, fallback: str = "issue") -> str:
    """白名单清洗文件名片段，彻底阻断路径穿越 (.. / \\) 与 Windows NTFS ADS (:)"""
    cleaned = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff_-]+", "_", str(val)).strip("._-")
    return cleaned[:40] if cleaned else fallback


def export_issue_clips(
    input_file: str,
    issues: List[Dict[str, Any]],
    output_dir: Optional[str] = None,
    pad_sec: float = 5.0,
    ffmpeg_exe: str = "ffmpeg",
    min_severity: str = "中等",
    max_clip_sec: float = 30.0
) -> List[str]:
    """
    截取每个问题前后 5s 的独立音频切片，方便逐条听审验证。
    - 强制白名单清洗文件名并校验目标路径严格位于 target_dir 内（防路径穿越/NTFS ADS）。
    - 跳过全轨总览告警（如「严重方波化失真」）并限制单切片最大时长，避免整轨重编码塞满磁盘。
    - 自动兼容 >2 声道与 >48kHz 输入（MP3 编码自动下混立体声并限制 <=48kHz）。
    """
    abs_input = safe_ffmpeg_path(input_file)
    base_name, _ = os.path.splitext(os.path.basename(abs_input))
    target_dir = os.path.abspath(output_dir or os.path.join(os.path.dirname(abs_input), f"{base_name}_clips"))
    os.makedirs(target_dir, exist_ok=True)
    
    severity_weights = {"严重": 0, "中等": 1, "轻微": 2}
    thresh_weight = severity_weights.get(min_severity, 1)
    native_sr, native_chs = probe_native_audio_info(abs_input, ffmpeg_exe=ffmpeg_exe)
    
    exported_files = []
    clip_idx = 1
    
    filtered_issues = [
        iss for iss in issues
        if isinstance(iss, dict)
        and severity_weights.get(str(iss.get("severity", "轻微")), 2) <= thresh_weight
        and "严重方波化失真" not in str(iss.get("type", ""))
    ]
    
    for iss in filtered_issues:
        s_raw = max(0.0, float(iss.get("start_sec", 0.0)))
        e_raw = max(s_raw, float(iss.get("end_sec", s_raw)))
        t_start = max(0.0, s_raw - pad_sec)
        t_end = e_raw + pad_sec
        dur = min(max(0.5, t_end - t_start), max(5.0, float(max_clip_sec)))
        
        m0, s0 = int(s_raw // 60), int(s_raw % 60)
        m1, s1 = int(e_raw // 60), int(e_raw % 60)
        
        safe_sev = _sanitize_filename_token(iss.get("severity", "中等"), "issue")
        safe_type = _sanitize_filename_token(iss.get("type", "event"), "event")
        clip_name = f"{clip_idx:02d}_{safe_sev}_{safe_type}_{m0:02d}m{s0:02d}s_{m1:02d}m{s1:02d}s.mp3"
        out_path = os.path.abspath(os.path.join(target_dir, clip_name))
        if os.path.commonpath([target_dir, out_path]) != target_dir:
            raise ValueError(f"非法切片输出路径（超出目标目录）: {out_path}")
        
        cmd = [
            ffmpeg_exe, "-y", "-hide_banner", "-nostats",
            "-ss", f"{t_start:.3f}", "-t", f"{dur:.3f}",
            "-i", abs_input, "-vn",
        ]
        if native_chs > 2:
            cmd.extend(["-ac", "2"])
        if native_sr > 48000:
            cmd.extend(["-ar", "48000"])
        cmd.extend(["-c:a", "libmp3lame", "-q:a", "2", out_path])
        ret = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if ret.returncode == 0:
            exported_files.append(out_path)
            clip_idx += 1
        else:
            print(f"[切片导出警告] {clip_name} 失败: {ret.stderr.decode('utf-8', errors='replace')[:200]}", file=sys.stderr)
            
    return exported_files

def design_peaking_eq_filtfilt(f0: float, gain_db: float, q: float = 1.2, fs: int = 48000) -> np.ndarray:
    """
    零相位双向 Biquad Peaking EQ 设计：
    由于 signal.sosfiltfilt 为双向滤波 (前向 + 反向)，幅度响应为 |H|^2 (增益翻倍)，
    因此单遍设计增益为 gain_db / 2.0，经过双向滤波后严格达到期望的 gain_db，且相位响应严格为零！
    """
    g_single = gain_db / 2.0
    w0 = 2.0 * np.pi * f0 / fs
    alpha = np.sin(w0) / (2.0 * max(0.1, q))
    A = 10.0 ** (g_single / 40.0)
    b0 = 1.0 + alpha * A
    b1 = -2.0 * np.cos(w0)
    b2 = 1.0 - alpha * A
    a0 = 1.0 + alpha / A
    a1 = -2.0 * np.cos(w0)
    a2 = 1.0 - alpha / A
    b = np.array([b0, b1, b2], dtype=np.float64) / a0
    a = np.array([a0, a1, a2], dtype=np.float64) / a0
    return signal.tf2sos(b, a)

def find_adaptive_reference(
    sig: np.ndarray,
    sr: int,
    issues: List[Dict[str, Any]],
    bands: List[Tuple[float, float]],
    is_stereo: bool
) -> Tuple[List[float], float]:
    """
    自适应健康段参考抽取算法 (告别写死 1200~1500s)：
    1. 排除所有被标记为断层、削波、严重停顿的问题区间；
    2. 在健康有声段中提取能量分布，计算中位数 6 频段能量占比与稳态 RMS。
    """
    total_samples = len(sig)
    total_sec = total_samples / sr
    mono = np.mean(sig, axis=1) if is_stereo else sig
    
    # 建立问题排除掩码
    problem_intervals = []
    for iss in issues:
        t0 = max(0.0, float(iss.get("start_sec", 0.0)) - 1.5)
        t1 = min(total_sec, float(iss.get("end_sec", 0.0)) + 1.5)
        problem_intervals.append((t0, t1))
        
    step_s = 1.0
    n_steps = max(1, int(total_sec / step_s))
    healthy_chunks = []
    
    global_rms = 20.0 * np.log10(np.sqrt(np.mean(mono**2)) + 1e-12)
    
    for i in range(n_steps):
        t_s = i * step_s
        t_e = min(total_sec, t_s + step_s)
        in_problem = any(p_s <= t_s <= p_e or p_s <= t_e <= p_e for p_s, p_e in problem_intervals)
        if in_problem:
            continue
        idx0 = int(t_s * sr)
        idx1 = int(t_e * sr)
        chunk = mono[idx0:idx1]
        if len(chunk) < int(sr * 0.5):
            continue
        c_rms = 20.0 * np.log10(np.sqrt(np.mean(chunk**2)) + 1e-12)
        if c_rms > max(-45.0, global_rms - 8.0):
            healthy_chunks.append(chunk)
            
    if len(healthy_chunks) < 3:
        ref_mono = mono
    elif len(healthy_chunks) <= 40:
        ref_mono = np.concatenate(healthy_chunks)
    else:
        # 在全片均匀抽样 40 段，避免过度集中于文件开头
        indices = np.linspace(0, len(healthy_chunks) - 1, 40, dtype=int)
        ref_mono = np.concatenate([healthy_chunks[idx] for idx in indices])
        
    fft_ref = np.abs(np.fft.rfft(ref_mono, axis=0))
    freqs_ref = np.fft.rfftfreq(len(ref_mono), 1.0 / sr)
    p_ref = fft_ref ** 2
    total_p_ref = np.sum(p_ref) + 1e-12
    ref_rms = float(20.0 * np.log10(np.sqrt(np.mean(ref_mono**2)) + 1e-12))
    
    ref_band_ratios = []
    for low, high in bands:
        m = (freqs_ref >= low) & (freqs_ref < high)
        ref_band_ratios.append(float(np.sum(p_ref[m]) / total_p_ref))
    return ref_band_ratios, ref_rms

def _declip_channel_local_spline(sub: np.ndarray, clip_thresh: float = 0.995, valid_thresh: float = 0.990) -> int:
    """
    对单个声道片段内的连续削波游程执行局部三次样条插值：
    仅在每个截顶游程两侧取少量有效锚点构建局部样条，允许浮点域还原超出 ±1.0 的自然波峰弧顶
    (仅限幅在 [-4.0, 4.0] 防发散，绝不再把重建波峰一刀切平在 ±0.990)，随后由外层统一做余量缩放。
    """
    from scipy.interpolate import CubicSpline

    clipped_mask = np.abs(sub) >= clip_thresh
    if not np.any(clipped_mask):
        return 0
    diff = np.diff(clipped_mask.astype(np.int8))
    starts = np.where(diff == 1)[0] + 1
    ends = np.where(diff == -1)[0] + 1
    if clipped_mask[0]:
        starts = np.r_[0, starts]
    if clipped_mask[-1]:
        ends = np.r_[ends, len(clipped_mask)]

    repaired_total = 0
    n = len(sub)
    valid_mask = np.abs(sub) < valid_thresh
    anchor_radius = 16

    for s_idx, e_idx in zip(starts, ends):
        win_l = max(0, s_idx - anchor_radius * 4)
        win_r = min(n, e_idx + anchor_radius * 4)
        local_valid = np.where(valid_mask[win_l:win_r])[0] + win_l
        left_anchors = local_valid[local_valid < s_idx][-anchor_radius:]
        right_anchors = local_valid[local_valid >= e_idx][:anchor_radius]
        anchors = np.concatenate([left_anchors, right_anchors])
        target_idx = np.arange(s_idx, e_idx)
        if len(left_anchors) >= 2 and len(right_anchors) >= 2 and len(anchors) >= 4:
            cs = CubicSpline(anchors, sub[anchors], extrapolate=False)
            interp_vals = cs(target_idx)
            nan_mask = np.isnan(interp_vals)
            if np.any(nan_mask):
                interp_vals[nan_mask] = np.interp(target_idx[nan_mask], anchors, sub[anchors])
            sub[target_idx] = np.clip(interp_vals, -4.0, 4.0)
            repaired_total += len(target_idx)
        elif len(anchors) >= 2:
            sub[target_idx] = np.clip(np.interp(target_idx, anchors, sub[anchors]), -4.0, 4.0)
            repaired_total += len(target_idx)

    return repaired_total


def apply_targeted_repair(
    input_file: str,
    issues: List[Dict[str, Any]],
    output_file: str,
    reference_start_sec: Optional[float] = None,
    reference_end_sec: Optional[float] = None,
    max_eq_gain_db: float = 6.0,
    crossfade_ms: int = 150,
    ffmpeg_exe: str = "ffmpeg",
    target_sr: Optional[int] = None
) -> Dict[str, Any]:
    """
    闭环定向修复引擎 (v7)：
    1. 自适应参考段抽取：自动排除问题区间，自适应提取健康语音段参考频谱与基准 RMS；
    2. 零相位双向 EQ 滤波：在内存中零相位处理，完全消除 IIR 相位延迟与梳状滤波，支持任意声道数与重叠修复叠加；
    3. 等增益升余弦 Hann 交叉淡化：w_in + w_out == 1.0，彻底消除中点 +3.01dB 鼓包；
    4. 局部三次样条波峰重构 + 无削波余量归一化，原子化安全导出（兼容 wav/flac/m4a/mp3/mp4/webm 等）。
    """
    abs_input = safe_ffmpeg_path(input_file)
    abs_output = safe_ffmpeg_path(output_file)
    assert_distinct_paths(abs_input, abs_output)
    issues = validate_issues_list(issues, "apply_targeted_repair")

    # 通过临时 RF64 WAV 解码，避免 3× RAM 管道缓冲与 4 GiB RIFF 头上限
    fd_dec, dec_wav = tempfile.mkstemp(suffix=".wav")
    os.close(fd_dec)
    try:
        cmd = [
            ffmpeg_exe, "-y", "-hide_banner", "-nostats",
            "-i", abs_input, "-vn", "-c:a", "pcm_f32le", "-rf64", "auto",
        ]
        if target_sr is not None and target_sr > 0:
            cmd.extend(["-ar", str(int(target_sr))])
        cmd.append(dec_wav)
        dec_proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if dec_proc.returncode != 0:
            raise RuntimeError(f"读取原始音频失败: {dec_proc.stderr.decode('utf-8', errors='replace')}")
        sig, sr = sf.read(dec_wav, dtype='float32')
    finally:
        if os.path.exists(dec_wav):
            try: os.remove(dec_wav)
            except Exception: pass

    sig = sanitize_samples(sig)
    total_samples = len(sig)
    if total_samples == 0:
        raise RuntimeError(f"输入音频为空（0 样点），无法执行定向修复: {input_file}")
    total_sec = total_samples / sr
    repaired_sig = np.copy(sig)
    is_multichannel = sig.ndim > 1
    n_channels = sig.shape[1] if is_multichannel else 1
    
    bands = [(50, 200), (200, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000)]
    center_freqs = [120, 350, 750, 1500, 2800, 5500]

    # 1. 提取参考段语音频谱基准 (自适应抽取，若用户显式指定合法区间则遵循指定)
    if reference_start_sec is not None and reference_end_sec is not None and reference_end_sec > reference_start_sec:
        ref_s = int(max(0.0, min(total_sec - 1.0, reference_start_sec)) * sr)
        ref_e = int(min(total_sec, reference_end_sec) * sr)
        ref_chunk = sig[ref_s:ref_e]
        if len(ref_chunk) == 0:
            ref_chunk = sig
        ref_mono = np.mean(ref_chunk, axis=1) if is_multichannel else ref_chunk
        fft_ref = np.abs(np.fft.rfft(ref_mono, axis=0))
        freqs_ref = np.fft.rfftfreq(len(ref_mono), 1.0 / sr)
        p_ref = fft_ref ** 2
        total_p_ref = np.sum(p_ref) + 1e-12
        ref_rms = float(20.0 * np.log10(np.sqrt(np.mean(ref_mono**2)) + 1e-12))
        ref_band_ratios = []
        for low, high in bands:
            m = (freqs_ref >= low) & (freqs_ref < high)
            ref_band_ratios.append(float(np.sum(p_ref[m]) / total_p_ref))
    else:
        ref_band_ratios, ref_rms = find_adaptive_reference(sig, sr, issues, bands, is_multichannel)

    repair_log = []
    cf_samples = int(crossfade_ms * 1e-3 * sr)
    declip_applied = False
    
    # 2. 逐项处理确认的问题（从 repaired_sig 读取与淡化，确保重叠/相邻修复互不覆盖）
    for iss in issues:
        iss_type = iss.get("type", "")
        t0 = float(iss["start_sec"])
        t1 = float(iss["end_sec"])
        
        if "音色断层" in iss_type:
            idx0 = max(0, int(t0 * sr))
            idx1 = min(total_samples, int(t1 * sr))
            if (idx1 - idx0) < sr * 1: continue
            
            # 增加 0.5s 前后缓冲区，彻底消除 sosfiltfilt 边界冲击响应瞬态
            pad_s = int(0.5 * sr)
            idx0_pad = max(0, idx0 - pad_s)
            idx1_pad = min(total_samples, idx1 + pad_s)
            pad_left = idx0 - idx0_pad
            pad_right = idx1_pad - idx1
            
            seg_padded = np.copy(repaired_sig[idx0_pad:idx1_pad])
            seg_core = seg_padded[pad_left : len(seg_padded) - pad_right]
            seg_mono = np.mean(seg_core, axis=1) if is_multichannel else seg_core
            
            fft_seg = np.abs(np.fft.rfft(seg_mono, axis=0))
            freqs_seg = np.fft.rfftfreq(len(seg_mono), 1.0 / sr)
            p_seg = fft_seg ** 2
            total_p_seg = np.sum(p_seg) + 1e-12
            seg_rms = float(20.0 * np.log10(np.sqrt(np.mean(seg_mono**2)) + 1e-12))
            
            # 计算各频段靠拢增益（对称底噪正则防空频段偏移，乘 0.70 阻尼，上限不超过 +max_eq_gain_db，下限不低于 -3.5dB）
            eq_gains = []
            for b_idx, (low, high) in enumerate(bands):
                m = (freqs_seg >= low) & (freqs_seg < high)
                seg_ratio = float(np.sum(p_seg[m]) / total_p_seg)
                ratio_diff = (ref_band_ratios[b_idx] + 1e-4) / (seg_ratio + 1e-4)
                gain_db = 10.0 * np.log10(ratio_diff)
                gain_capped = float(np.clip(gain_db * 0.70, -3.5, max_eq_gain_db))
                eq_gains.append(gain_capped)
                
            # 电平微调找平 (上限 +3.0dB, 下限 -1.5dB)
            gain_lvl = float(np.clip((ref_rms - seg_rms) * 0.75, -1.5, 3.0))
            linear_lvl = 10.0 ** (gain_lvl / 20.0)
            
            # 零相位双向滤波处理带缓冲片段 (支持任意声道数，消除 IIR 梳状滤波与边界瞬态)
            patch_padded = seg_padded * linear_lvl
            for b_idx, fc in enumerate(center_freqs):
                g_c = eq_gains[b_idx]
                if abs(g_c) > 0.4 and fc < (sr * 0.45):
                    sos = design_peaking_eq_filtfilt(fc, g_c, q=1.2, fs=sr)
                    if is_multichannel:
                        for c_idx in range(n_channels):
                            patch_padded[:, c_idx] = signal.sosfiltfilt(sos, patch_padded[:, c_idx]).astype(np.float32)
                    else:
                        patch_padded = signal.sosfiltfilt(sos, patch_padded).astype(np.float32)
                        
            # 截取去除缓冲后的核心段，无任何边界冲击
            patch_core = patch_padded[pad_left : len(patch_padded) - pad_right]
                        
            # 施加等增益升余弦 Hann 交叉淡化 (w_in + w_out == 1.0，杜绝 +3.01dB 鼓包)
            actual_cf = min(cf_samples, len(patch_core) // 4)
            if actual_cf > 4:
                t_cf = np.linspace(0.0, np.pi, actual_cf)
                fade_in = 0.5 * (1.0 - np.cos(t_cf)).astype(np.float32)
                fade_out = (1.0 - fade_in).astype(np.float32)
                if is_multichannel:
                    fade_in = fade_in[:, None]
                    fade_out = fade_out[:, None]
                    
                # 与当前 repaired_sig 交叉淡化，避免覆盖先前的修复成果
                patch_core[:actual_cf] = patch_core[:actual_cf] * fade_in + repaired_sig[idx0:idx0+actual_cf] * fade_out
                patch_core[-actual_cf:] = patch_core[-actual_cf:] * fade_out + repaired_sig[idx1-actual_cf:idx1] * fade_in
                
            repaired_sig[idx0:idx1] = patch_core
            repair_log.append({
                "type": "音色断层零相位频谱匹配与等增益找平",
                "range": [t0, t1],
                "gains_applied": [round(g, 1) for g in eq_gains],
                "level_gain_db": round(gain_lvl, 2),
                "crossfade_ms": crossfade_ms
            })
                    
        elif "硬削波" in iss_type:
            # 局部窗口三次样条去削波 (支持任意声道数)
            idx0 = max(0, int(t0 * sr))
            idx1 = min(total_samples, int(t1 * sr))
            if idx1 <= idx0:
                continue
            if is_multichannel:
                for ch in range(n_channels):
                    sub = repaired_sig[idx0:idx1, ch]
                    repaired_n = _declip_channel_local_spline(sub)
                    if repaired_n > 0:
                        declip_applied = True
                        repaired_sig[idx0:idx1, ch] = sub
                        repair_log.append({
                            "type": f"局部样条去削波(声道{ch})",
                            "range": [t0, t1],
                            "repaired_samples": repaired_n
                        })
            else:
                sub = repaired_sig[idx0:idx1]
                repaired_n = _declip_channel_local_spline(sub)
                if repaired_n > 0:
                    declip_applied = True
                    repaired_sig[idx0:idx1] = sub
                    repair_log.append({
                        "type": "局部样条去削波",
                        "range": [t0, t1],
                        "repaired_samples": repaired_n
                    })

    # 若样条去削波重构了 >0.985 的自然波峰，统一施加等比例余量缩放，防止导出时再次硬截顶
    if declip_applied:
        rebuilt_peak = float(np.max(np.abs(repaired_sig)))
        if rebuilt_peak > 0.985:
            repaired_sig = (repaired_sig * (0.985 / rebuilt_peak)).astype(np.float32)

    # 保存最终修复文件 (原子化写入 + 严格以输出扩展名决定封装格式)
    out_dir = os.path.dirname(abs_output)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)
        
    ext = os.path.splitext(abs_output)[1].lower()
    in_ext = os.path.splitext(abs_input)[1].lower()
    video_exts = {".mp4", ".mkv", ".mov", ".flv", ".webm", ".avi"}
    output_is_video = ext in video_exts
    mux_video = output_is_video and (in_ext in video_exts)

    fd_stage, staging_out = tempfile.mkstemp(prefix=".repair_tmp_", suffix=ext or ".wav", dir=out_dir)
    os.close(fd_stage)
    try:
        if ext == ".wav":
            sf.write(staging_out, repaired_sig, sr, subtype='FLOAT')
        else:
            fd_tmp, tmp_w = tempfile.mkstemp(suffix=".wav")
            os.close(fd_tmp)
            try:
                sf.write(tmp_w, repaired_sig, sr, subtype='FLOAT')
                if mux_video:
                    if ext == ".webm":
                        cmd_enc = [
                            ffmpeg_exe, "-y", "-hide_banner", "-nostats",
                            "-i", abs_input, "-i", tmp_w,
                            "-map", "0:v:0?", "-map", "1:a:0", "-map", "0:s?",
                            "-map_metadata", "0", "-map_chapters", "0",
                            "-c:v", "copy", "-c:s", "copy", "-c:a", "libopus", "-b:a", "192k",
                            staging_out
                        ]
                    else:
                        sub_flags = ["-map", "0:s?", "-c:s", "mov_text" if ext == ".mp4" else "copy"]
                        cmd_enc = [
                            ffmpeg_exe, "-y", "-hide_banner", "-nostats",
                            "-i", abs_input, "-i", tmp_w,
                            "-map", "0:v:0?", "-map", "1:a:0", *sub_flags,
                            "-map_metadata", "0", "-map_chapters", "0",
                            "-c:v", "copy", "-c:a", "aac", "-b:a", "320k",
                            staging_out
                        ]
                elif ext == ".flac":
                    cmd_enc = [ffmpeg_exe, "-y", "-hide_banner", "-nostats", "-i", tmp_w, "-vn", "-c:a", "flac", staging_out]
                elif ext in {".m4a", ".aac"}:
                    cmd_enc = [ffmpeg_exe, "-y", "-hide_banner", "-nostats", "-i", tmp_w, "-vn", "-c:a", "aac", "-b:a", "320k", staging_out]
                elif ext == ".mp3":
                    cmd_enc = [ffmpeg_exe, "-y", "-hide_banner", "-nostats", "-i", tmp_w, "-vn"]
                    if n_channels > 2:
                        cmd_enc.extend(["-ac", "2"])
                    if sr > 48000:
                        cmd_enc.extend(["-ar", "48000"])
                    cmd_enc.extend(["-c:a", "libmp3lame", "-b:a", "320k", staging_out])
                else:
                    cmd_enc = [ffmpeg_exe, "-y", "-hide_banner", "-nostats", "-i", tmp_w, "-vn", staging_out]
                enc_proc = subprocess.run(cmd_enc, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                if enc_proc.returncode != 0:
                    raise RuntimeError(f"FFmpeg 编码修复文件失败: {enc_proc.stderr.decode('utf-8', errors='replace')}")
            finally:
                if os.path.exists(tmp_w):
                    try: os.remove(tmp_w)
                    except Exception: pass
        os.replace(staging_out, abs_output)
    finally:
        if os.path.exists(staging_out):
            try: os.remove(staging_out)
            except Exception: pass
        
    return {
        "status": "success",
        "input_file": abs_input,
        "output_file": abs_output,
        "repairs_count": len(repair_log),
        "repair_log": repair_log
    }

def run_qc_comparison(
    original_file: str,
    repaired_file: str,
    target_issues: List[Dict[str, Any]],
    ffmpeg_exe: str = "ffmpeg"
) -> Dict[str, Any]:
    """
    复检对比与 QC 裁定：
    对原始音频与定向修复后的音频在问题区间重新提取特征，对比改善指标并给出 QC 结论
    """
    diag_orig = extract_feature_timeline(original_file, ffmpeg_exe=ffmpeg_exe)
    diag_rep = extract_feature_timeline(repaired_file, ffmpeg_exe=ffmpeg_exe)
    
    t_orig = np.array(diag_orig["timeline"]["times"])
    c_orig = np.array(diag_orig["timeline"]["centroid_hz"])
    hf_orig = np.array(diag_orig["timeline"]["hf_ratio_pct"])
    rms_orig = np.array(diag_orig["timeline"]["rms_db"])
    clip_orig = np.array(diag_orig["timeline"]["clip_counts"])
    
    t_rep = np.array(diag_rep["timeline"]["times"])
    c_rep = np.array(diag_rep["timeline"]["centroid_hz"])
    hf_rep = np.array(diag_rep["timeline"]["hf_ratio_pct"])
    rms_rep = np.array(diag_rep["timeline"]["rms_db"])
    clip_rep = np.array(diag_rep["timeline"]["clip_counts"])
    
    comparisons = []
    all_pass = True
    
    for iss in target_issues:
        if iss.get("severity") not in ["严重", "中等"]: continue
        t0, t1 = float(iss["start_sec"]), float(iss["end_sec"])
        
        m_o = (t_orig >= t0) & (t_orig <= t1)
        m_r = (t_rep >= t0) & (t_rep <= t1)
        
        if np.sum(m_o) < 2 or np.sum(m_r) < 2: continue
        
        c0, c1 = float(np.mean(c_orig[m_o])), float(np.mean(c_rep[m_r]))
        hf0, hf1 = float(np.mean(hf_orig[m_o])), float(np.mean(hf_rep[m_r]))
        r0, r1 = float(np.mean(rms_orig[m_o])), float(np.mean(rms_rep[m_r]))
        clips0, clips1 = int(np.sum(clip_orig[m_o])), int(np.sum(clip_rep[m_r]))
        
        delta_c = c1 - c0
        delta_hf = hf1 - hf0
        delta_r = r1 - r0
        
        qc_status = "PASS"
        if iss.get("type") == "音色断层":
            subtype = iss.get("subtype", "")
            if subtype == "尖锐突变":
                # 尖锐突变修复后频谱质心应向基线回落柔化
                if delta_c > -20.0:
                    qc_status = "WARN"
                    all_pass = False
            else:
                if delta_c < 20.0:
                    qc_status = "WARN"
                    all_pass = False
        elif "硬削波" in str(iss.get("type", "")):
            if clips0 > 0 and clips1 >= clips0:
                qc_status = "WARN"
                all_pass = False
            
        comparisons.append({
            "range": [t0, t1],
            "type": iss.get("type", ""),
            "subtype": iss.get("subtype"),
            "severity": iss.get("severity", ""),
            "before": {"centroid_hz": round(c0, 1), "hf_pct": round(hf0, 2), "rms_db": round(r0, 2), "clip_runs": clips0},
            "after": {"centroid_hz": round(c1, 1), "hf_pct": round(hf1, 2), "rms_db": round(r1, 2), "clip_runs": clips1},
            "improvement": {"centroid_gain_hz": round(delta_c, 1), "hf_gain_pct": round(delta_hf, 2), "rms_gain_db": round(delta_r, 2), "clip_runs_reduced": clips0 - clips1},
            "qc_result": qc_status
        })
        
    return {
        "overall_qc": "PASS" if all_pass else "WARN",
        "total_evaluated": len(comparisons),
        "comparisons": comparisons
    }


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        try: sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception: pass
    if hasattr(sys.stderr, "reconfigure"):
        try: sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception: pass
    import argparse
    parser = argparse.ArgumentParser(description="Audio Diagnosis & Targeted Repair Engine (v7)")
    parser.add_argument("input", nargs="?", default=None, help="待诊断音频文件路径")
    parser.add_argument("--issues", default=None, help="加载外部确认的 issues.json (例如 confirmed_issues.json)，打通人工听审回路")
    parser.add_argument("--export-clips", action="store_true", help="截取严重/中等问题点前后 5 秒片段")
    parser.add_argument("--repair", action="store_true", help="执行定向频谱匹配与局部修复")
    parser.add_argument("-o", "--output", default=None, help="指定修复输出文件名")
    parser.add_argument("--export-daw-markers", action="store_true", help="显式导出 Audacity 标签与 Reaper 标记点 (默认关闭)")
    parser.add_argument("--qc", action="store_true", help="与 --repair 配合使用，修复后自动执行 QC 复检对比")
    args = parser.parse_args()

    target = args.input
    if not target or not os.path.exists(target):
        parser.print_help()
        sys.exit(1)

    ffmpeg_exe = find_binary("ffmpeg")

    target_issues = None
    if args.issues:
        target_issues = load_issues_file(args.issues)
        print(f"已加载外部听审确认清单: {args.issues} (共 {len(target_issues)} 项问题)")

    if target_issues is None:
        res = diagnose_audio(target, ffmpeg_exe=ffmpeg_exe, export_daw_markers=args.export_daw_markers)
        target_issues = res["issues"]
    else:
        res = {"duration_seconds": 0.0, "issues_count": len(target_issues), "issues": target_issues}

    print("=== 自动诊断与修复引擎 (v7) ===")
    if res.get("saved_html"):
        print(f"HTML 报告已生成: {res['saved_html']}")
    if res.get('saved_audacity'):
        print(f"Audacity 标签已生成: {res['saved_audacity']}")
    if res.get('saved_reaper'):
        print(f"Reaper 标记已生成: {res['saved_reaper']}")
    if res.get("saved_json"):
        print(f"JSON 数据已生成: {res['saved_json']}")
    
    print("\n[核心问题摘要 (严重/中等)]")
    sev_order = {"严重": 0, "中等": 1, "轻微": 2}
    sorted_issues = sorted(target_issues, key=lambda x: (sev_order.get(x.get("severity", "轻微"), 3), x.get("start_sec", 0.0)))
    for iss in sorted_issues:
        if iss.get("severity") in ["严重", "中等"]:
            m0, s0 = int(iss['start_sec']//60), int(iss['start_sec']%60)
            m1, s1 = int(iss['end_sec']//60), int(iss['end_sec']%60)
            print(f"  [{iss['severity']}] {m0:02d}:{s0:02d}–{m1:02d}:{s1:02d} ({iss['start_sec']}s~{iss['end_sec']}s)  {iss['type']:<8}  {iss.get('description','')}  (置信度 {iss.get('confidence', 1.0)})")

    if args.export_clips:
        print("\n=== 正在导出试听片段 (--export-clips) ===")
        clips = export_issue_clips(target, target_issues, ffmpeg_exe=ffmpeg_exe)
        print(f"成功导出 {len(clips)} 个问题切片 (前后含 5s 上下文) 至目录:")
        for c in clips[:8]:
            print(f"  -> {os.path.basename(c)}")
        if len(clips) > 8:
            print(f"  ... 以及其余 {len(clips)-8} 个片段")

    if args.repair:
        in_base, in_ext = os.path.splitext(target)
        out_target = args.output or f"{in_base}_repaired{in_ext or '.mp3'}"
        print(f"\n=== 正在执行定向局部频谱匹配与等增益找平修复 -> {os.path.basename(out_target)} ===")
        rep_res = apply_targeted_repair(target, target_issues, out_target, ffmpeg_exe=ffmpeg_exe)
        print(f"完成修复！共应用 {rep_res['repairs_count']} 处局部定向粘合处理。")
        for log in rep_res["repair_log"]:
            print(f"  -> [{log['type']}] 区间 {log['range'][0]}s~{log['range'][1]}s (150ms 等增益交叉淡化)")

        if args.qc:
            print("\n=== 执行自动化 QC 复检对比 ===")
            qc_res = run_qc_comparison(target, out_target, target_issues, ffmpeg_exe=ffmpeg_exe)
            print(f"QC 总体结论: [{qc_res['overall_qc']}] (评估了 {qc_res['total_evaluated']} 项核心问题)")
            for cmp in qc_res["comparisons"]:
                t0, t1 = cmp["range"]
                m0, s0 = int(t0//60), int(t0%60)
                m1, s1 = int(t1//60), int(t1%60)
                imp = cmp["improvement"]
                print(f"  [{cmp['qc_result']}] {m0:02d}:{s0:02d}–{m1:02d}:{s1:02d} {cmp['type']}: 质心变化 {imp['centroid_gain_hz']:+.1f}Hz | 高频变化 {imp['hf_gain_pct']:+.2f}% | 电平变化 {imp['rms_gain_db']:+.2f}dB")

