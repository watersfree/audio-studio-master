#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Audio Enhancer CLI Tool (生产级语音与播客母带处理工具 v7)

基于工业级 DSP 信号流与严谨声学因果律重构：
1. 前置瞬态修复 (Pre-DSP):
   - 游程硬削波检测与修复: 统计连续满幅平顶样点游程 (|diff| < 3.5e-5, run >= 4) 与有损峰值堆积，仅在非不可逆硬削波时触发 adeclip
   - 互补零相位动态去喷麦 (Dynamic De-plosive): 210Hz 零相位互补低通 (low + high == ch)，覆盖 120~180Hz 气流冲击，零陷波、零相位畸变，多声道最大联动
   - 60Hz 1 阶高通滤波: 阻断超低频次声与工频交流底噪，同时保留男声基频与胸腔厚度
   - 温和去口水音 (adeclick): 参数放宽至 w=20:o=75:a=2:t=4.5，保留清辅音 (/t/, /k/) 与声门瞬态
2. 核心降噪 (Core Engine):
   - DeepFilterNet3 神经降噪 + 时变非对称最小跟踪维纳滤波双引擎，内置声学保真级联回退
   - 维纳降噪采用分声道独立底噪跟踪 + 多声道增益联动防声像漂移，保留环境底噪 (keep_ambience=0.05) 杜绝死寂抽吸
3. 后级塑形与两遍响度母带 (Post-DSP & Two-Pass Mastering):
   - 前级增益结构归一化至 -23.0 LUFS 广播参考电平
   - 柔性向下扩展门 (agate): range=0.45 (-6.9dB，严重削波放宽至 0.60 约 -4.4dB)，配合 250ms release 平滑淡出
   - 基于 LTAS 长时语音谱的四重护栏自适应 EQ + 稳态压缩器 + 温和去齿音 (deesser i=0.25) + 16.5kHz 1 阶柔和低通
   - 两遍 Post-DSP 渲染与零延迟砖墙限制 (alimiter level=disabled:latency=1)，常态响度偏差 <= 0.35 LU
4. 交付与批量 (Delivery & Batch):
   - 视频默认严格保持音画同步 (-c:v copy)，音频/视频均支持按需 VAD 呼吸垫裁切 (--trim-silence)
   - 全链路 float32 内部流转，支持任意声道数及视频转音频交付
   - 多进程批处理 (ProcessPoolExecutor): 脚本顶层强制单 Worker 线程隔离 (OMP=1, MKL=1) 防 CPU 踩踏
"""

import os
# 关键：在多进程批量 Worker 中必须在导入 numpy / scipy / torch 前锁死单线程，防止 CPU 踩踏；
# 单文件模式下允许 BLAS / PyTorch 使用适度多线程，显著加速长音频神经降噪。
if os.environ.get("_ASM_BATCH_WORKER") == "1":
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"

import sys
import io
import glob
import json
import math
import shutil
import argparse
import tempfile
import contextlib
import subprocess
import numpy as np
import scipy.signal as signal
import soundfile as sf
from typing import Dict, Any, Optional, Tuple, List
from concurrent.futures import ProcessPoolExecutor, as_completed

def _load_diagnose_engine():
    try:
        import diagnose_engine as _de
        return _de
    except ImportError:
        try:
            from . import diagnose_engine as _de
            return _de
        except ImportError:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            if script_dir not in sys.path:
                sys.path.insert(0, script_dir)
            try:
                import diagnose_engine as _de
                return _de
            except ImportError:
                return None

_de_mod = _load_diagnose_engine()
diagnose_audio = getattr(_de_mod, "diagnose_audio", None)
export_issue_clips = getattr(_de_mod, "export_issue_clips", None)
apply_targeted_repair = getattr(_de_mod, "apply_targeted_repair", None)
run_qc_comparison = getattr(_de_mod, "run_qc_comparison", None)

def safe_ffmpeg_path(path: str) -> str:
    if _de_mod is not None and hasattr(_de_mod, "safe_ffmpeg_path"):
        return _de_mod.safe_ffmpeg_path(path)
    return os.path.abspath(path)

def assert_distinct_paths(src: str, dst: str) -> None:
    if _de_mod is not None and hasattr(_de_mod, "assert_distinct_paths"):
        return _de_mod.assert_distinct_paths(src, dst)
    abs_src, abs_dst = os.path.abspath(src), os.path.abspath(dst)
    if os.path.normcase(os.path.realpath(abs_src)) == os.path.normcase(os.path.realpath(abs_dst)):
        raise ValueError(f"输出路径不能与输入路径相同: {src}")
    if os.path.exists(abs_src) and os.path.exists(abs_dst):
        try:
            if os.path.samefile(abs_src, abs_dst):
                raise ValueError(f"输出路径不能指向与输入相同的文件: {src}")
        except OSError:
            pass

def sanitize_samples(samples: np.ndarray) -> np.ndarray:
    if _de_mod is not None and hasattr(_de_mod, "sanitize_samples"):
        return _de_mod.sanitize_samples(samples)
    if samples.size > 0 and not np.all(np.isfinite(samples)):
        print("[音频清洗警告] 检测到 NaN/Inf 非有限样点，已自动清洗以保护后续 DSP 管线", file=sys.stderr)
        return np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32, copy=False)
    return samples

def load_issues_file(path: str) -> List[Dict[str, Any]]:
    """加载并校验问题清单 JSON，兼容数组格式 (HTML 导出) 与对象格式 ({"issues": [...]})"""
    if _de_mod is not None and hasattr(_de_mod, "load_issues_file"):
        return _de_mod.load_issues_file(path)
    if not os.path.exists(path):
        raise FileNotFoundError(f"指定的听审问题清单文件不存在: {path}")
    def _rej(tok: str) -> None:
        raise ValueError(f"非法 JSON 常量: {tok}")
    with open(path, "r", encoding="utf-8") as f:
        iss_data = json.load(f, parse_constant=_rej)
    if isinstance(iss_data, list):
        return iss_data
    if isinstance(iss_data, dict):
        issues = iss_data.get("issues", [])
        if isinstance(issues, list):
            return issues
    raise ValueError(f"无效的问题清单 JSON 格式（应为数组或包含 'issues' 数组的对象）: {path}")

FFMPEG_BIN = "ffmpeg"
FFPROBE_BIN = "ffprobe"
_DF_MODEL_CACHE: Optional[Tuple[Any, Any]] = None

def find_binary(name: str) -> str:
    candidates = [shutil.which(name)]
    if sys.platform == "win32":
        candidates.append(rf"C:\Program Files\ffmpeg\bin\{name}.exe")
    for c in candidates:
        if c and os.path.exists(c):
            return c
    return name

def run_command(cmd: list) -> Tuple[int, str, str]:
    proc = None
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace"
        )
        stdout, stderr = proc.communicate()
        return proc.returncode, stdout, stderr
    except BaseException as e:
        if proc is not None and proc.poll() is None:
            try: proc.kill()
            except Exception: pass
            try: proc.wait(timeout=5)
            except Exception: pass
        if isinstance(e, Exception):
            return -1, "", str(e)
        raise

def get_audio_info(file_path: str, ffprobe_exe: str) -> Dict[str, Any]:
    abs_path = safe_ffmpeg_path(file_path)
    cmd = [
        ffprobe_exe,
        "-v", "quiet",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        "-i", abs_path
    ]
    ret, out, err = run_command(cmd)
    if ret != 0 or not out:
        raise RuntimeError(f"ffprobe 解析音频流失败: {file_path} (错误: {err})")
    try:
        data = json.loads(out)
        all_streams = data.get("streams", [])
        audio_streams = [s for s in all_streams if s.get("codec_type") == "audio"]
        if not audio_streams:
            raise RuntimeError(f"未在文件中检测到音频流: {file_path}")
        stream = audio_streams[0]
        # 排除 MP3/FLAC/M4A 嵌入的封面图 (attached_pic=1)，杜绝播客音频被误判为视频
        has_video = any(
            s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")
            for s in all_streams
        )
        fmt = data.get("format", {})
        duration = float(fmt.get("duration", stream.get("duration", 0.0)) or 0.0)
        if duration <= 0:
            duration = float(stream.get("duration", 0.0) or 0.0)
        bit_rate = int(stream.get("bit_rate", 0) or 0)
        if bit_rate <= 0 and not has_video:
            bit_rate = int(fmt.get("bit_rate", 0) or 0)
        return {
            "duration": duration,
            "sample_rate": int(stream.get("sample_rate", 48000)),
            "channels": int(stream.get("channels", 2)),
            "codec_name": stream.get("codec_name", "unknown"),
            "bit_rate": bit_rate,
            "has_video": has_video
        }
    except Exception as e:
        raise RuntimeError(f"解析 ffprobe JSON 元数据失败: {str(e)}")

def detect_hard_clipping_runs(
    samples: np.ndarray,
    threshold: float = 0.995,
    diff_thresh: float = 3.5e-5,
    min_run: int = 4,
    min_runs: int = 8,
    sr: int = 48000
) -> Tuple[bool, int, int]:
    """
    连续满幅平顶样点游程检测 (Run-Length Flat-Top Clipping Detector)
    1. 原生平顶游程检测：
       - 样点绝对值接近满幅 (|x| >= threshold)
       - 相邻样点差值极小 (|diff| < diff_thresh，约 1 LSB 精度)
       - 连续游程长度 >= min_run
       检查全部声道并累加，彻底杜绝 50Hz/80Hz/120Hz/200Hz 归一化正弦波误触发 adeclip；
    2. 有损压缩峰值直方图异常堆积检测 (针对 MP3/AAC 编码破坏平顶后的 sinc 振铃)：
       - 若样点峰值 >= 0.95，且处于 [0.94*peak, peak] 的样点占比异常集中 (>= 1.2%)，
         且非纯单频正弦波 (加 Hann 窗局部主瓣纯度 < 0.98)，判定为有损硬削波。
    """
    if samples.size == 0:
        return False, 0, 0
    chs = [samples[:, c] for c in range(samples.shape[1])] if samples.ndim > 1 else [samples]
    total_runs = 0
    total_clipped = 0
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
        
        run_lengths = ends - starts
        valid_runs = run_lengths[run_lengths >= min_run]
        total_runs += len(valid_runs)
        total_clipped += int(np.sum(valid_runs))
        
    if total_runs >= min_runs:
        return True, total_runs, total_clipped

    # 有损格式直方图峰值堆积检测 (分 2s 窗口局部滑窗检测，防止全篇平均稀释局部 3 秒削波)
    win_chunk = min(len(chs[0]), sr * 2) if sr > 0 else 96000
    hop_chunk = max(1, win_chunk // 2)
    for ch in chs:
        if len(ch) < 32:
            continue
        for s_idx in range(0, len(ch), hop_chunk):
            sub_c = ch[s_idx : s_idx + win_chunk]
            if len(sub_c) < 32:
                continue
            abs_sub = np.abs(sub_c)
            sub_peak = float(np.max(abs_sub))
            if sub_peak >= 0.95:
                near_peak_count = int(np.sum(abs_sub >= 0.94 * sub_peak))
                ratio = near_peak_count / len(abs_sub)
                if ratio >= 0.012 and near_peak_count >= 15:
                    # 加 Hann 窗并用局部峰值邻域 (±3 bin) 测算纯度，杜绝非整数频率纯正弦波频谱泄漏误报
                    seg_fft = sub_c[:min(len(sub_c), sr * 2)]
                    w_hann = signal.windows.hann(len(seg_fft), sym=False).astype(np.float32)
                    fft = np.abs(np.fft.rfft(seg_fft * w_hann))
                    p = fft ** 2
                    pk = int(np.argmax(p))
                    lo = max(0, pk - 3)
                    hi = min(len(p), pk + 4)
                    purity = float(np.sum(p[lo:hi]) / (np.sum(p) + 1e-12))
                    if purity < 0.98:
                        detected_runs = int(near_peak_count // 10)
                        return True, max(detected_runs, min_runs), near_peak_count

    return False, total_runs, total_clipped

def analyze_clipping_severity(
    samples: np.ndarray,
    sr: int = 48000
) -> Dict[str, Any]:
    """
    分析音频的削波严重度与方波化失真评级 (多声道逐通道峰值监测，杜绝单通道削波被混音衰减漏判)：
    - clipped_ratio: 任意声道样点绝对值 >= 0.99 的比例
    - over_one_ratio: 任意声道样点绝对值 > 1.0 的比例 (浮点过载)
    - voiced_crest_factor_db: 各有声通道最小峰均比 (正常人声 9~15dB，纯正弦 3dB，纯方波 0dB)
    - is_severe_irreparable: 削波样点 >= 5% 或有声段峰均比 < 4.0 dB 且削波 >= 1% 判定为不可逆严重方波化失真
    - severity_grade: "clean" / "moderate" / "severe_irreparable"
    """
    samples = sanitize_samples(samples)
    if samples.ndim > 1:
        ch_list = [samples[:, c] for c in range(samples.shape[1])]
        abs_env = np.max(np.abs(samples), axis=1)
    else:
        ch_list = [samples]
        abs_env = np.abs(samples)
    total_len = len(abs_env)
    if total_len == 0:
        return {
            "clipped_ratio": 0.0,
            "over_one_ratio": 0.0,
            "voiced_crest_factor_db": 12.0,
            "is_severe_irreparable": False,
            "severity_grade": "clean"
        }

    clipped_ratio = float(np.sum(abs_env >= 0.99) / total_len)
    over_one_ratio = float(np.sum(abs_env > 1.0) / total_len)

    # 50ms 帧提取各通道有声段峰均比 (Crest Factor)，取最差有效通道
    f_len = max(1, int(sr * 0.05))
    n_f = total_len // f_len
    cf_candidates = []
    for ch in ch_list:
        if n_f > 0:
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
                cf_candidates.append(float(20 * np.log10((v_peak + 1e-12) / (v_rms + 1e-12))))
        else:
            v_peak = float(np.max(np.abs(ch)))
            v_rms = float(np.sqrt(np.mean(ch**2)))
            if v_rms > 1e-4:
                cf_candidates.append(float(20 * np.log10((v_peak + 1e-12) / (v_rms + 1e-12))))

    crest_factor_db = min(cf_candidates) if cf_candidates else 12.0

    is_severe = (clipped_ratio >= 0.05) or (crest_factor_db < 4.0 and clipped_ratio >= 0.01)
    grade = "severe_irreparable" if is_severe else ("moderate" if (clipped_ratio > 0.005 or np.any(abs_env >= 0.995)) else "clean")

    return {
        "clipped_ratio": round(clipped_ratio, 4),
        "over_one_ratio": round(over_one_ratio, 4),
        "voiced_crest_factor_db": round(crest_factor_db, 2),
        "is_severe_irreparable": is_severe,
        "severity_grade": grade
    }

def apply_complementary_deplosive(
    audio_data: np.ndarray,
    sr: int,
    cutoff_hz: float = 210.0,
    ratio_thresh: float = 3.0
) -> np.ndarray:
    """
    互补零相位分频动态去喷麦 (Complementary Zero-Phase Dynamic De-plosive v7)
    1. 互补分频：low = filtfilt(sos_lp), high = ch - low，旁路时 (G=1) 数学等价于原信号，零陷波、零相位畸变；
    2. 分频截止点 210Hz (覆盖人声 120~180Hz 气流喷麦冲击能带)；
    3. 检测带设为 20~220Hz 气流冲击 vs 300~1200Hz 人声中频辅音；
    4. 支持任意声道数，多声道最大能量比联动，杜绝声像漂移；逐通道释放临时缓存控制峰值内存。
    """
    audio_data = sanitize_samples(audio_data)
    orig_ndim = audio_data.ndim
    n_ch = audio_data.shape[1] if orig_ndim > 1 else 1
    n_samples = len(audio_data)
    if n_ch == 0 or n_samples <= 32 or sr < 1000:
        return audio_data.astype(np.float32)

    win = max(1, int(sr * 0.02)) # 20ms
    hop = max(1, int(sr * 0.01)) # 10ms
    n_frames = (n_samples - win) // hop
    if n_frames <= 0:
        return audio_data.astype(np.float32)

    actual_cutoff = min(cutoff_hz, sr * 0.45)
    sos_lp = signal.butter(2, actual_cutoff, 'lp', fs=sr, output='sos')
    sos_plosive = signal.butter(2, [20.0, min(220.0, sr * 0.45)], 'bandpass', fs=sr, output='sos')
    sos_ref = signal.butter(2, [300.0, min(1200.0, sr * 0.45)], 'bandpass', fs=sr, output='sos')

    # 第一阶段：逐声道测算喷麦能量比 R(t) 并立即释放临时滤波数组，大幅降低长音频峰值内存
    r_linked: Optional[np.ndarray] = None
    for c_idx in range(n_ch):
        ch = audio_data[:, c_idx] if orig_ndim > 1 else audio_data
        sig_plo = signal.sosfiltfilt(sos_plosive, ch).astype(np.float32)
        sig_ref = signal.sosfiltfilt(sos_ref, ch).astype(np.float32)

        shape = (n_frames, win)
        strides_p = (sig_plo.strides[0] * hop, sig_plo.strides[0])
        strides_r = (sig_ref.strides[0] * hop, sig_ref.strides[0])
        plo_frames = np.lib.stride_tricks.as_strided(sig_plo, shape=shape, strides=strides_p)
        ref_frames = np.lib.stride_tricks.as_strided(sig_ref, shape=shape, strides=strides_r)

        e_plo = np.mean(plo_frames**2, axis=1)
        e_ref = np.mean(ref_frames**2, axis=1)
        r = e_plo / (e_ref + 1e-6)
        r_linked = r if r_linked is None else np.maximum(r_linked, r)
        del sig_plo, sig_ref, plo_frames, ref_frames

    assert r_linked is not None
    gain_frames = np.ones_like(r_linked, dtype=np.float32)
    mask = r_linked > ratio_thresh
    if not np.any(mask):
        # 无喷麦触发时数学严格直通，零计算零内存复制
        return audio_data.astype(np.float32)
    gain_frames[mask] = (ratio_thresh / r_linked[mask]) ** 0.85

    t_frames = np.arange(len(r_linked)) * hop + win // 2
    gain_samples = np.interp(np.arange(n_samples), t_frames, gain_frames, left=1.0, right=1.0).astype(np.float32)
    kernel_sz = max(3, int(sr * 0.005) // 2 * 2 + 1)
    gain_samples = signal.medfilt(gain_samples, kernel_size=kernel_sz).astype(np.float32)

    # 第二阶段：逐声道互补分频重构 (low * G + (ch - low) == ch - low * (1 - G))
    out = np.empty_like(audio_data, dtype=np.float32)
    atten_delta = (1.0 - gain_samples).astype(np.float32)
    del gain_samples
    for c_idx in range(n_ch):
        ch = audio_data[:, c_idx] if orig_ndim > 1 else audio_data
        low = signal.sosfiltfilt(sos_lp, ch).astype(np.float32)
        cleaned = ch - low * atten_delta
        if orig_ndim > 1:
            out[:, c_idx] = cleaned
        else:
            out[:] = cleaned
        del low, cleaned
    return out

def analyze_signal_vad(audio_data: np.ndarray, sr: int) -> Dict[str, Any]:
    """
    10ms 帧移信号能量分析与 VAD 边界检测 (带 Hangover 状态保护)
    """
    ch = np.mean(audio_data, axis=1) if (audio_data.ndim > 1 and audio_data.shape[1] > 1) else (audio_data[:, 0] if audio_data.ndim > 1 else audio_data)
    win_len = int(sr * 0.02) # 20ms
    hop_len = int(sr * 0.01) # 10ms

    if len(ch) < win_len:
        return {
            "noise_floor_db": -60.0, "speech_peak_db": -12.0, "vad_threshold_db": -35.0,
            "speech_ratio": 100.0, "pitch_f0_hz": 0.0, "vocal_type": "unknown",
            "vad_mask": np.ones(len(ch), dtype=bool), "trim_bounds": (0.0, float(len(ch)) / sr)
        }

    n_frames = (len(ch) - win_len) // hop_len
    if n_frames <= 0:
        return {
            "noise_floor_db": -60.0, "speech_peak_db": -12.0, "vad_threshold_db": -35.0,
            "speech_ratio": 100.0, "pitch_f0_hz": 0.0, "vocal_type": "unknown",
            "vad_mask": np.ones(len(ch), dtype=bool), "trim_bounds": (0.0, float(len(ch)) / sr)
        }

    shape = (n_frames, win_len)
    strides = (ch.strides[0] * hop_len, ch.strides[0])
    frames = np.lib.stride_tricks.as_strided(ch, shape=shape, strides=strides)
    frame_rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    e_db = 20.0 * np.log10(frame_rms)

    noise_floor_db = float(np.percentile(e_db, 15))
    speech_peak_db = float(np.percentile(e_db, 92))
    vad_threshold_db = noise_floor_db + 0.35 * max(10.0, (speech_peak_db - noise_floor_db))
    raw_mask = e_db > vad_threshold_db

    # P1 改进：添加 100ms 最小发音时长与 150ms Hangover 延拓，避免高频嘶声误切
    hangover_frames = int(0.150 / (hop_len / sr))
    smoothed_mask = np.copy(raw_mask)
    count = 0
    for i in range(len(smoothed_mask)):
        if raw_mask[i]:
            count = hangover_frames
        elif count > 0:
            smoothed_mask[i] = True
            count -= 1

    speech_ratio = float(np.mean(smoothed_mask) * 100.0)

    t_f = np.arange(n_frames) * hop_len + win_len // 2
    vad_mask_samples = np.interp(np.arange(len(ch)), t_f, smoothed_mask.astype(float), left=0.0, right=0.0) > 0.5

    voiced_indices = np.where(smoothed_mask)[0]
    total_sec = float(len(ch)) / sr
    if len(voiced_indices) > 0:
        # 寻找真实的连续语音起始段 (避免开头孤立的短杂音/触碰爆音造成 10+ 秒静音未被裁切)
        gap_limit_frames = int(2.5 / (hop_len / sr))
        splits = np.where(np.diff(voiced_indices) > gap_limit_frames)[0]
        segments = []
        prev_idx = 0
        for sp in splits:
            segments.append(voiced_indices[prev_idx:sp+1])
            prev_idx = sp + 1
        segments.append(voiced_indices[prev_idx:])
        
        # 过滤开头/结尾孤立短杂音，严格保证 first_idx <= last_idx 防止 start_sec > end_sec 反转崩溃
        first_idx = 0
        last_idx = len(segments) - 1
        if first_idx < last_idx:
            dur_first = float(len(segments[first_idx]) * hop_len) / sr
            gap_to_next = float((segments[first_idx + 1][0] - segments[first_idx][-1]) * hop_len) / sr
            if dur_first < 1.5 and gap_to_next > 2.5:
                first_idx += 1
        if last_idx > first_idx:
            dur_last = float(len(segments[last_idx]) * hop_len) / sr
            gap_from_prev = float((segments[last_idx][0] - segments[last_idx - 1][-1]) * hop_len) / sr
            if dur_last < 1.5 and gap_from_prev > 2.5:
                last_idx -= 1

        first_real_seg = segments[first_idx]
        last_real_seg = segments[last_idx]
        start_sec = max(0.0, float(first_real_seg[0] * hop_len) / sr - 0.150)
        end_sec = min(total_sec, float(last_real_seg[-1] * hop_len + win_len) / sr + 0.250)
        if start_sec >= end_sec:
            start_sec, end_sec = 0.0, total_sec
    else:
        start_sec, end_sec = 0.0, total_sec

    # 基频 F0 自相关估算
    pitch_f0 = 0.0
    voiced_frames = frames[smoothed_mask]
    if len(voiced_frames) > 20:
        sample_step = max(1, len(voiced_frames) // 30)
        f0_candidates = []
        min_lag = int(sr / 400)
        max_lag = int(sr / 75)
        for vf in voiced_frames[::sample_step]:
            vf_norm = vf - np.mean(vf)
            corr = np.correlate(vf_norm, vf_norm, mode='full')[len(vf)-1:]
            corr = corr / (corr[0] + 1e-12)
            if max_lag < len(corr):
                peaks, _ = signal.find_peaks(corr[min_lag:max_lag], height=0.35, distance=min_lag)
                if len(peaks) > 0:
                    f0_candidates.append(sr / (min_lag + peaks[0]))
        if f0_candidates: pitch_f0 = float(np.median(f0_candidates))

    vocal_type = "female_or_tenor" if pitch_f0 > 155 else "male_or_baritone"

    return {
        "noise_floor_db": round(noise_floor_db, 2),
        "speech_peak_db": round(speech_peak_db, 2),
        "vad_threshold_db": round(vad_threshold_db, 2),
        "speech_ratio": round(speech_ratio, 1),
        "pitch_f0_hz": round(pitch_f0, 1),
        "vocal_type": vocal_type,
        "vad_mask": vad_mask_samples,
        "trim_bounds": (round(start_sec, 3), round(end_sec, 3))
    }

def _finite_float(val: Any, default: float) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def measure_loudness(file_path: str, ffmpeg_exe: str, target_i: float = -16.0, target_lra: float = 9.0, target_tp: float = -1.5) -> Dict[str, Any]:
    """通过 FFmpeg ebur128/loudnorm 度量标准 ITU-R BS.1770-4 响度（屏蔽 -inf/NaN 保 RFC 8259 JSON 安全）"""
    abs_path = safe_ffmpeg_path(file_path)
    filter_str = f"loudnorm=I={target_i}:LRA={target_lra}:TP={target_tp}:print_format=json"
    cmd = [
        ffmpeg_exe, "-hide_banner", "-nostats", "-threads", "2",
        "-i", abs_path, "-af", filter_str, "-f", "null", "-"
    ]
    ret, _, stderr = run_command(cmd)
    json_start = stderr.find("{\n\t\"input_i\"")
    if json_start == -1: json_start = stderr.find("{\n  \"input_i\"")
    if json_start == -1: json_start = stderr.find("{\"input_i\"")
    if json_start != -1:
        json_end = stderr.find("}", json_start)
        if json_end != -1 and json_end > json_start:
            try:
                data = json.loads(stderr[json_start:json_end+1])
                return {
                    "input_i": _finite_float(data.get("input_i", -99.0), -99.0),
                    "input_tp": _finite_float(data.get("input_tp", -99.0), -99.0),
                    "input_lra": _finite_float(data.get("input_lra", 0.0), 0.0),
                    "input_thresh": _finite_float(data.get("input_thresh", -99.0), -99.0),
                    "target_offset": _finite_float(data.get("target_offset", 0.0), 0.0)
                }
            except Exception:
                pass
    return {"input_i": -99.0, "input_tp": -99.0, "input_lra": 0.0, "input_thresh": -99.0, "target_offset": 0.0}

def process_neural_denoise_deepfilter(
    input_wav: str,
    output_wav: str,
    target_sr: int = 48000,
    atten_lim_db: float = 16.0,
    denoise_strength: float = 1.0,
    keep_ambience: float = 0.05,
    chunk_sec: float = 60.0
) -> bool:
    """
    DeepFilterNet3 神经降噪引擎适配器 (48kHz 全频段轻量级深度学习降噪)
    特性：
    1. 彻底杜绝 int16 溢出与爆音：直接读取 float32 tensor，并通过 soundfile float32 写入；
    2. 采样率严格对齐：DeepFilterNet 固定 48kHz 处理，若原采样率不同，通过高质量多相滤波 resample_poly 重采样回 target_sr；
    3. 长音频流式滑窗分块推理 (>75s 自动按 60s 块 + 0.5s GRU 预热 + 1.0s 等增益 Hann OLA 拼接)，
       将 47 分钟级播客峰值内存从 ~10 GB 压缩至 < 600 MB，彻底杜绝 OOM；
    4. 进程级模型缓存 + stdout 隔离：避免重复加载权重、杜绝 loguru 污染 --json 输出与生成冗余 enhance.log；
    5. 停顿底噪下限保护：通过 keep_ambience 混叠原信号，彻底杜绝 -85 dBFS 数字死寂。
    """
    global _DF_MODEL_CACHE
    if denoise_strength <= 0.01:
        data, sr = sf.read(input_wav, dtype='float32')
        _write_float_wav(output_wav, sanitize_samples(data), sr)
        return True
    try:
        with contextlib.redirect_stdout(sys.stderr):
            import torch
            from df.enhance import enhance, init_df, load_audio
            if os.environ.get("_ASM_BATCH_WORKER") == "1":
                torch.set_num_threads(1)
            else:
                torch.set_num_threads(min(4, max(1, os.cpu_count() or 1)))
            if _DF_MODEL_CACHE is None:
                try:
                    model, df_state, _ = init_df(log_level="ERROR", log_file=None)
                except TypeError:
                    model, df_state, _ = init_df()
                _DF_MODEL_CACHE = (model, df_state)
            else:
                model, df_state = _DF_MODEL_CACHE

            df_sr = int(df_state.sr())
            # 映射 denoise_strength 到合理衰减上限 (3dB ~ 20dB, 默认约 16dB，绝不过度压成方波/死寂)
            effective_atten = float(np.clip(atten_lim_db * max(0.2, denoise_strength), 3.0, 20.0))
            ambience_ratio = float(np.clip(keep_ambience, 0.0, 0.50)) if keep_ambience > 0.0 else 0.0

            sf_info = sf.info(input_wav)
            in_sr = int(sf_info.samplerate)
            total_in_frames = int(sf_info.frames)
            in_channels = int(sf_info.channels)
            out_sr = int(target_sr) if (target_sr and target_sr > 0) else df_sr

            def _resample_block(arr: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
                if src_sr == dst_sr or arr.size == 0:
                    return arr.astype(np.float32, copy=False)
                g = math.gcd(int(src_sr), int(dst_sr))
                return signal.resample_poly(arr, int(dst_sr) // g, int(src_sr) // g, axis=0).astype(np.float32)

            # 短音频 (<= chunk_sec * 1.25) 走单次直通推理，零分块开销
            if total_in_frames <= int(in_sr * max(10.0, chunk_sec * 1.25)):
                audio, _ = load_audio(input_wav, sr=df_sr)
                with torch.no_grad():
                    enhanced = enhance(model, df_state, audio, atten_lim_db=effective_atten)

                if torch.is_tensor(enhanced):
                    enhanced_np = enhanced.detach().cpu().numpy().astype(np.float32)
                else:
                    enhanced_np = np.asarray(enhanced, dtype=np.float32)

                if enhanced_np.ndim == 2:
                    enhanced_np = enhanced_np.T
                    if enhanced_np.shape[1] == 1:
                        enhanced_np = enhanced_np[:, 0]

                if ambience_ratio > 0.0:
                    raw_audio_np = audio.detach().cpu().numpy().astype(np.float32)
                    if raw_audio_np.ndim == 2:
                        raw_audio_np = raw_audio_np.T
                        if raw_audio_np.shape[1] == 1:
                            raw_audio_np = raw_audio_np[:, 0]
                    min_l = min(len(enhanced_np), len(raw_audio_np))
                    enhanced_np[:min_l] = (1.0 - ambience_ratio) * enhanced_np[:min_l] + ambience_ratio * raw_audio_np[:min_l]

                if out_sr != df_sr:
                    enhanced_np = _resample_block(enhanced_np, df_sr, out_sr)

                _write_float_wav(output_wav, enhanced_np, out_sr)
                return True

            # 长音频流式分块推理：60s 有效块 + 0.5s 左侧 GRU 上下文预热 + 1.0s 等增益 Hann 交叉淡化
            overlap_sec = min(1.0, chunk_sec * 0.1)
            warmup_sec = 0.5
            step_in = max(1, int(round((chunk_sec - overlap_sec) * in_sr)))
            chunk_in = max(step_in + 1, int(round(chunk_sec * in_sr)))
            warmup_in = int(round(warmup_sec * in_sr))
            overlap_out = max(1, int(round(overlap_sec * out_sr)))

            t_cf = np.linspace(0.0, np.pi, overlap_out, dtype=np.float32)
            fade_in = 0.5 * (1.0 - np.cos(t_cf))
            fade_out = 1.0 - fade_in
            if in_channels > 1:
                fade_in = fade_in[:, None]
                fade_out = fade_out[:, None]

            est_out_bytes = int(math.ceil(total_in_frames * (out_sr / max(1, in_sr)))) * max(1, in_channels) * 4
            out_fmt = "RF64" if est_out_bytes >= 1_800_000_000 else "WAV"

            prev_tail: Optional[np.ndarray] = None
            with sf.SoundFile(input_wav, mode="r") as f_in, \
                 sf.SoundFile(output_wav, mode="w", samplerate=out_sr, channels=in_channels, subtype="FLOAT", format=out_fmt) as f_out:
                pos = 0
                while pos < total_in_frames:
                    end_in = min(total_in_frames, pos + chunk_in)
                    pad_left_in = min(pos, warmup_in)
                    read_start = pos - pad_left_in
                    read_len = end_in - read_start

                    f_in.seek(read_start)
                    raw_blk = f_in.read(read_len, dtype="float32", always_2d=True)
                    raw_blk = sanitize_samples(raw_blk)

                    raw_48k = _resample_block(raw_blk, in_sr, df_sr)
                    t_in = torch.from_numpy(np.ascontiguousarray(raw_48k.T))
                    with torch.no_grad():
                        enh_t = enhance(model, df_state, t_in, atten_lim_db=effective_atten)

                    enh_48k = (enh_t.detach().cpu().numpy() if torch.is_tensor(enh_t) else np.asarray(enh_t)).astype(np.float32, copy=False).T
                    if ambience_ratio > 0.0:
                        m_l = min(len(enh_48k), len(raw_48k))
                        enh_48k[:m_l] = (1.0 - ambience_ratio) * enh_48k[:m_l] + ambience_ratio * raw_48k[:m_l]

                    enh_out = _resample_block(enh_48k, df_sr, out_sr)
                    del raw_blk, raw_48k, t_in, enh_t, enh_48k

                    # 裁掉左侧 GRU 预热垫并按精确比例对齐当前块有效长度
                    pad_left_out = int(round(pad_left_in * (out_sr / max(1, in_sr))))
                    expected_valid_out = int(round((end_in - pos) * (out_sr / max(1, in_sr))))
                    valid_blk = enh_out[pad_left_out : pad_left_out + expected_valid_out]
                    if len(valid_blk) == 0:
                        break
                    if in_channels == 1 and valid_blk.ndim == 2:
                        valid_blk = valid_blk[:, 0]

                    is_last = (end_in >= total_in_frames)
                    if prev_tail is not None:
                        cf_len = min(len(prev_tail), len(valid_blk))
                        if cf_len == overlap_out:
                            fi, fo = fade_in, fade_out
                        else:
                            t_s = np.linspace(0.0, np.pi, cf_len, dtype=np.float32)
                            fi = 0.5 * (1.0 - np.cos(t_s))
                            fo = 1.0 - fi
                            if in_channels > 1:
                                fi = fi[:, None]
                                fo = fo[:, None]
                        blended = prev_tail[:cf_len] * fo + valid_blk[:cf_len] * fi
                        f_out.write(blended.astype(np.float32, copy=False))
                        rest = valid_blk[cf_len:]
                    else:
                        rest = valid_blk

                    if is_last:
                        if len(rest) > 0:
                            f_out.write(rest.astype(np.float32, copy=False))
                        prev_tail = None
                        break
                    else:
                        if len(rest) > overlap_out:
                            f_out.write(rest[:-overlap_out].astype(np.float32, copy=False))
                            prev_tail = rest[-overlap_out:].copy()
                        else:
                            prev_tail = rest.copy()
                        pos += step_in

            return True
    except Exception as e:
        if not isinstance(e, ModuleNotFoundError):
            print(f"[DeepFilterNet 降噪警告] 引擎执行异常: {e}，自动回退至维纳滤波", file=sys.stderr)
        return False

def check_spectral_preservation(
    raw_data: np.ndarray,
    cleaned_data: np.ndarray,
    sr: int
) -> Tuple[float, float, bool]:
    """
    检查降噪前后频谱重心变化与 1~4kHz 关键语音辨识频段能量衰减
    返回: (delta_centroid_pct, delta_sb_db, is_passed)
    门限标准: delta_centroid_pct >= -15.0% 且 delta_sb_db >= -2.5 dB
    """
    if raw_data.ndim > 1: raw_data = np.mean(raw_data, axis=1)
    if cleaned_data.ndim > 1: cleaned_data = np.mean(cleaned_data, axis=1)
    min_len = min(len(raw_data), len(cleaned_data))
    if min_len < sr:
        return 0.0, 0.0, True
    r = raw_data[:min_len]
    c = cleaned_data[:min_len]
    f_len = 2048
    n_frames = min_len // f_len
    if n_frames < 4:
        return 0.0, 0.0, True
    # 超长音频均匀抽样至多 4000 帧，避免整轨 FFT 分配数百 MB 内存
    frame_stride = max(1, n_frames // 4000)
    f_r = r[:n_frames * f_len].reshape(n_frames, f_len)[::frame_stride]
    f_c = c[:n_frames * f_len].reshape(n_frames, f_len)[::frame_stride]
    rms_r = np.sqrt(np.mean(f_r**2, axis=1))
    v_mask = rms_r > np.percentile(rms_r, 40)
    if np.sum(v_mask) < 2:
        return 0.0, 0.0, True
    fft_r = np.abs(np.fft.rfft(f_r[v_mask]))
    fft_c = np.abs(np.fft.rfft(f_c[v_mask]))
    freqs = np.fft.rfftfreq(f_len, 1/sr)
    p_r = np.sum(fft_r**2, axis=0) + 1e-12
    p_c = np.sum(fft_c**2, axis=0) + 1e-12
    c_r = float(np.sum(freqs * p_r) / np.sum(p_r))
    c_c = float(np.sum(freqs * p_c) / np.sum(p_c))
    delta_c_pct = float((c_c - c_r) / (c_r + 1e-6) * 100.0)
    m_speech = (freqs >= 1000) & (freqs < 4000)
    r_r = float(np.sum(p_r[m_speech]) / np.sum(p_r))
    r_c = float(np.sum(p_c[m_speech]) / np.sum(p_c))
    delta_sb_db = float(10 * np.log10((r_c + 1e-6) / (r_r + 1e-6)))
    is_passed = (delta_c_pct >= -15.0) and (delta_sb_db >= -2.5)
    return round(delta_c_pct, 1), round(delta_sb_db, 2), is_passed

def compute_adaptive_vocal_eq(
    audio_data: np.ndarray,
    sr: int,
    vad_mask: Optional[np.ndarray] = None,
    vocal_warmth: float = 1.0,
    speech_clarity: float = 1.0,
    profile: str = "adobe_studio",
    is_severe_clipped: bool = False
) -> List[str]:
    """
    基于长时平均语音谱 (LTAS) 与大振膜广播电台目标曲线的自适应 EQ 算法
    1. 真实语音帧判定：使用 VAD 掩码仅对有声语音段执行分析，彻底排除静音底噪干扰；
    2. 100Hz~11kHz 全频覆盖与相对占比自洽归一：
       6 个无缝声学子带覆盖 100~11000Hz，目标能量分布总和严格归一化为 1.0；
       输入音频对应 6 频段能量同样在 100~11000Hz 内归一化 (总和为 1.0)；
    3. 动态差值对比：Delta_dB = 10 * log10(T_i / R_i)，阻尼系数 0.35；
    4. 四重声学防线 (Guardrails)：
       - 1~4kHz 语音清晰度防线：咬字频带衰减严格限制 <= 1.5 dB (绝不削超 3 dB)；若源素材严重削波则绝对不削；
       - 200~500Hz 箱体浑浊度防线：低频温暖度上限 1.8 dB，380Hz 箱体频段只切不增；
       - 频谱重心防线 (Centroid Guardrail)：预期质心下降严格受限于 <= 12.0%，杜绝声音发闷发沉；
       - 严重削波保护防线：若输入属于不可逆方波化失真，禁止失真谐波带偏均衡器。
    """
    mono = np.mean(audio_data, axis=1) if audio_data.ndim > 1 else audio_data
    mono = sanitize_samples(mono)
    vocal_warmth = max(0.0, float(vocal_warmth))
    speech_clarity = max(0.0, float(speech_clarity))
    n_fft = 4096
    hop = 1024
    if len(mono) < n_fft:
        return []

    # 分块流式累加有声长时平均谱 (LTAS)，杜绝 1h+ 长音频分配 GB 级全量 STFT 复数矩阵
    win_eq = signal.windows.hann(n_fft, sym=False).astype(np.float32)
    f = np.fft.rfftfreq(n_fft, 1.0 / sr)
    n_bins = len(f)
    block_samples = max(n_fft * 16, sr * 15)
    ltas_sum = np.zeros(n_bins, dtype=np.float64)
    ltas_all_sum = np.zeros(n_bins, dtype=np.float64)
    voiced_count = 0
    total_count = 0
    has_vad = vad_mask is not None and len(vad_mask) == len(mono)

    for start in range(0, len(mono) - n_fft + 1, block_samples):
        seg = mono[start : min(len(mono), start + block_samples + n_fft - hop)]
        if len(seg) < n_fft:
            break
        _, t_b, Z_b = signal.stft(seg, fs=sr, window=win_eq, nperseg=n_fft, noverlap=n_fft - hop, boundary=None, padded=False)
        if Z_b.shape[1] == 0:
            continue
        p_b = (np.abs(Z_b) ** 2).astype(np.float64)
        ltas_all_sum += np.sum(p_b, axis=1)
        total_count += p_b.shape[1]
        if has_vad:
            t_idx = np.clip((start + (t_b * sr).astype(int)), 0, len(vad_mask) - 1)
            v_b = vad_mask[t_idx]
        else:
            fe = np.mean(p_b, axis=0)
            v_b = fe > np.percentile(fe, 35)
        n_v = int(np.sum(v_b))
        if n_v > 0:
            ltas_sum += np.sum(p_b[:, v_b], axis=1)
            voiced_count += n_v

    if total_count == 0:
        return []
    ltas = (ltas_sum / voiced_count) if voiced_count >= 8 else (ltas_all_sum / total_count)
    in_centroid = float(np.sum(f * ltas) / (np.sum(ltas) + 1e-12))

    # 6 个无缝连续声学子带，按采样率 Nyquist 预先裁剪，避免 8k/16k 低采样率子带缺失导致比例偏置
    all_subbands = [
        (160, (100, 240), 0.28, 1.2, "warmth"),      # 胸腔近讲
        (380, (240, 500), 0.24, 1.4, "box"),         # 箱体浑浊控制
        (800, (500, 1200), 0.25, 1.2, "body"),       # 发音频段
        (1800, (1200, 2500), 0.14, 1.2, "presence"), # 齿唇辨识
        (4000, (2500, 5500), 0.07, 1.4, "clarity"),  # 清晰度与开阔感
        (8000, (5500, 11000), 0.02, 1.6, "air")      # 空气感
    ]
    subbands = [sb for sb in all_subbands if sb[0] < (sr * 0.45)]
    if not subbands:
        return []
    
    # 调节目标比例分布并自洽归一化 (总和严格为 1.0)
    target_proportions = []
    for fc, (f_lo, f_hi), base_prop, q, ctrl in subbands:
        p = base_prop
        if ctrl == "warmth":
            p *= (vocal_warmth ** 0.8)
        elif ctrl in ("clarity", "air"):
            p *= (speech_clarity ** 0.8)
        target_proportions.append(p)
    sum_t = sum(target_proportions) + 1e-12
    target_proportions = [p / sum_t for p in target_proportions]
    
    # 计算输入信号在 100Hz~11kHz 内各子带实际能量分布
    actual_powers = []
    for fc, (f_lo, f_hi), _, _, _ in subbands:
        m = (f >= f_lo) & (f < f_hi)
        actual_powers.append(float(np.sum(ltas[m])))
    total_speech_band_p = sum(actual_powers) + 1e-12
    actual_proportions = [p / total_speech_band_p for p in actual_powers]
    
    raw_gains = []
    for idx, (fc, (f_lo, f_hi), _, q, ctrl) in enumerate(subbands):
        t_prop = target_proportions[idx]
        a_prop = actual_proportions[idx]
        
        diff_db = 10.0 * np.log10(t_prop / (a_prop + 1e-6))
        applied_g = float(np.clip(diff_db * 0.35, -2.0, 2.5))
        
        # 防线 1: 1~4kHz 语音辨识频带衰减下限保护 (最多削 1.5 dB, 绝不超 3 dB)
        if ctrl in ("presence", "clarity"):
            applied_g = max(-1.5, applied_g)
            if is_severe_clipped:
                applied_g = max(0.0, applied_g)
                
        # 防线 2: 200~500Hz 箱体浑浊度防线 (只切不增，温暖度上限 1.8dB)
        if ctrl == "box" and applied_g > 0:
            applied_g = min(0.0, applied_g)
        elif ctrl == "warmth":
            applied_g = min(1.8, applied_g)
            if is_severe_clipped:
                applied_g = min(0.8, applied_g)
                
        raw_gains.append(applied_g)

    # 防线 3: 质心防线保护 (Centroid Guardrail)
    # 模拟估算 EQ 滤波后的预期质心，若预期质心下降 > 12.0%，按比例回拉负向与低频增益
    h_total = np.ones_like(f)
    for idx, (fc, _, _, q, _) in enumerate(subbands):
        g = raw_gains[idx]
        if abs(g) >= 0.1:
            # 简化的 Peaking EQ 频响模拟
            f_ratio = np.log((f + 1e-6) / fc)
            band_resp = g * np.exp(-0.5 * (f_ratio * q) ** 2)
            h_total *= (10.0 ** (band_resp / 20.0))
            
    expected_ltas = ltas * (h_total ** 2)
    expected_centroid = float(np.sum(f * expected_ltas) / (np.sum(expected_ltas) + 1e-12))
    delta_c_pct = (expected_centroid - in_centroid) / (in_centroid + 1e-6) * 100.0
    
    if delta_c_pct < -12.0:
        scale_back = max(0.2, 12.0 / abs(delta_c_pct))
        for idx in range(len(raw_gains)):
            ctrl = subbands[idx][4]
            if ctrl in ("warmth", "box") and raw_gains[idx] > 0:
                raw_gains[idx] *= scale_back
            elif ctrl in ("presence", "clarity", "air") and raw_gains[idx] < 0:
                raw_gains[idx] *= scale_back

    eq_filters = []
    for idx, (fc, (f_lo, f_hi), _, q, ctrl) in enumerate(subbands):
        if fc >= (sr * 0.45):
            continue
        g = raw_gains[idx]
        if abs(g) >= 0.35:
            eq_filters.append(f"equalizer=f={fc}:width_type=q:width={q:.1f}:g={g:.1f}")
            
    return eq_filters

def process_fullband_spectral_denoise(
    input_wav: str,
    output_wav: str,
    denoise_strength: float = 1.0,
    keep_ambience: float = 0.05,
    floor_db: float = -18.0
) -> Dict[str, Any]:
    """
    时变分块非对称最小跟踪维纳降噪 (v7 Core Engine)
    1. 接线 --denoise-strength：支持 0.0 (完全旁路) ~ 2.0 (强力降噪) 线性调控；
    2. 支持任意声道数，各声道独立维护底噪基线，多声道增益最大联动防声像漂移；
    3. 规范非对称泄漏最小跟踪：快速捕获下降底噪，严格限制语音能量回漏；
    4. 增益下限与 VAD 平滑融合，衰减上限控制在 18~20 dB，杜绝停顿死寂与弱辅音损失。
    """
    data, sr = sf.read(input_wav, dtype='float32')
    data = sanitize_samples(data)
    orig_ndim = data.ndim
    channels = [data[:, c] for c in range(data.shape[1])] if orig_ndim > 1 else [data]
    n_ch = len(channels)
    vad_info = analyze_signal_vad(data, sr)
    
    # 若降噪强度设为 0、空音频或极短片段 (< 64 样点)，直接直通输出，零损伤
    if denoise_strength <= 0.01 or n_ch == 0 or len(channels[0]) < 64:
        sf.write(output_wav, data, sr, subtype='FLOAT')
        return vad_info
    
    total_samples = len(channels[0])
    # 对超短音频 (< 2048 样点) 自适应缩减 n_fft，杜绝 signal.stft 窗口越界崩溃
    n_fft = 2048
    while n_fft > total_samples and n_fft > 64:
        n_fft //= 2
    stft_hop = max(1, n_fft // 4)
    win_stft = signal.windows.hann(n_fft, sym=False).astype(np.float32)
    chunk_len = max(n_fft, min(total_samples, int(sr * 16.0)))
    hop_len = max(1, chunk_len // 2)
    base_ola_win = signal.windows.hann(chunk_len, sym=False).astype(np.float32)
    alpha_dd = 0.95

    # 规范增益下限 (受 denoise_strength 调控，衰减严格限制在 18~20 dB 内防死寂)
    base_floor = max(10.0 ** (floor_db / 20.0), keep_ambience)
    effective_floor = float(np.clip(base_floor ** max(0.5, denoise_strength), 0.10, 0.35))

    out_sigs = [np.zeros(total_samples + chunk_len, dtype=np.float32) for _ in range(n_ch)]
    weight = np.zeros(total_samples + chunk_len, dtype=np.float32)
    running_noise_pows: List[Optional[np.ndarray]] = [None] * n_ch

    starts_list = list(range(0, total_samples, hop_len))
    for chunk_idx, start in enumerate(starts_list):
        end = min(total_samples, start + chunk_len)
        actual_len = end - start

        # 首/尾块采用半平顶 Hann 窗，保证 [0..total_samples) 全区间 weight >= 1.0，彻底消除首部 5ms 阶跃点击音
        ola_win = base_ola_win.copy()
        half = chunk_len // 2
        if chunk_idx == 0:
            ola_win[:half] = 1.0
        if chunk_idx == len(starts_list) - 1 or end >= total_samples:
            ola_win[half:] = 1.0

        ch_stfts = []
        ch_mags = []
        ch_gains = []

        for ch_idx, ch in enumerate(channels):
            block = ch[start:end]
            if actual_len < chunk_len:
                block = np.pad(block, (0, chunk_len - actual_len))

            _, t, Z = signal.stft(block, fs=sr, window=win_stft, nperseg=n_fft, noverlap=n_fft - stft_hop)
            mag = np.abs(Z)
            power = mag ** 2
            n_frames = power.shape[1]

            # 排除末尾零填充帧
            valid_time_limit = float(actual_len) / sr
            valid_frame_mask = (t <= valid_time_limit)
            if not np.any(valid_frame_mask):
                valid_frame_mask = np.ones(n_frames, dtype=bool)

            frame_e = np.mean(power, axis=0)
            valid_e = frame_e[valid_frame_mask]

            n_n = max(1, min(len(valid_e), max(3, int(len(valid_e) * 0.15))))
            valid_indices = np.where(valid_frame_mask)[0]
            sorted_valid = valid_indices[np.argsort(valid_e)[:n_n]]

            chunk_noise = np.mean(power[:, sorted_valid], axis=1, keepdims=True)
            r_pow = running_noise_pows[ch_idx]
            if r_pow is None:
                r_pow = np.copy(chunk_noise)
            else:
                # 规范非对称泄漏最小跟踪：下降快 (跟踪真实底噪)，上升慢 (严防人声污染底噪)
                lower_mask = chunk_noise < r_pow
                r_pow[lower_mask] = 0.70 * r_pow[lower_mask] + 0.30 * chunk_noise[lower_mask]
                r_pow[~lower_mask] = np.minimum(chunk_noise[~lower_mask], r_pow[~lower_mask] * 1.015)
            running_noise_pows[ch_idx] = r_pow

            # 根据 denoise_strength 计算有效噪声功率
            active_noise = r_pow * denoise_strength

            e_db = 10.0 * np.log10(frame_e + 1e-12)
            noise_floor_db = np.percentile(e_db[valid_frame_mask], 15)
            speech_peak_db = np.percentile(e_db[valid_frame_mask], 90)
            vad_thresh_db = noise_floor_db + 0.35 * max(10.0, (speech_peak_db - noise_floor_db))
            speech_prob = 1.0 / (1.0 + np.exp(-0.7 * (e_db - vad_thresh_db)))

            gain = np.zeros_like(power, dtype=np.float32)
            s_prev = np.zeros((power.shape[0], 1), dtype=np.float32)

            for i in range(n_frames):
                post_snr = power[:, i:i+1] / (active_noise + 1e-12)
                prior_snr = alpha_dd * (s_prev / (active_noise + 1e-12)) + (1.0 - alpha_dd) * np.maximum(post_snr - 1.0, 1e-4)
                w_gain = prior_snr / (1.0 + prior_snr)
                p = speech_prob[i]
                target_gain = w_gain * (0.85 + 0.15 * p)
                frame_gain = np.clip(target_gain, effective_floor, 1.0)
                gain[:, i:i+1] = frame_gain
                s_prev = (frame_gain * mag[:, i:i+1]) ** 2

            ch_stfts.append(Z)
            ch_mags.append(mag)
            ch_gains.append(gain)

        # 多声道最大增益联动 + 中值平滑后重新钳位至 [effective_floor, 1.0] 杜绝边界补零跌穿底噪地板
        linked_gain = np.maximum.reduce(ch_gains) if n_ch > 1 else ch_gains[0]
        if linked_gain.shape[0] >= 3 and linked_gain.shape[1] >= 3:
            linked_gain = np.clip(signal.medfilt2d(linked_gain, kernel_size=(3, 3)), effective_floor, 1.0)

        for ch_idx in range(n_ch):
            Z_c = linked_gain * ch_mags[ch_idx] * np.exp(1j * np.angle(ch_stfts[ch_idx]))
            _, clean_block = signal.istft(Z_c, fs=sr, window=win_stft, nperseg=n_fft, noverlap=n_fft - stft_hop)
            clean_block = clean_block[:chunk_len] * ola_win
            out_sigs[ch_idx][start:start+chunk_len] += clean_block
        weight[start:start+chunk_len] += ola_win

    weight[weight < 1e-6] = 1.0
    cleaned_channels = [(sig_acc / weight)[:total_samples].astype(np.float32) for sig_acc in out_sigs]
    out = np.column_stack(cleaned_channels) if orig_ndim > 1 else cleaned_channels[0]
    sf.write(output_wav, out, sr, subtype='FLOAT')
    return vad_info

def _write_float_wav(path: str, data: np.ndarray, sr: int) -> None:
    """写入 float32 WAV，超大音频 (>=1.8GB) 自动切换 RF64 避免 4GB RIFF 头溢出"""
    arr = np.asarray(data, dtype=np.float32)
    fmt = "RF64" if arr.nbytes >= 1_800_000_000 else "WAV"
    sf.write(path, arr, int(sr), subtype="FLOAT", format=fmt)

def evaluate_master_quality(
    input_file: str,
    output_file: str,
    ffmpeg_exe: str = "ffmpeg",
    trim_bounds: Optional[Tuple[float, float]] = None
) -> Dict[str, Any]:
    """
    生产级母带质量多维质检 (Multi-Dimensional Master QC Evaluator)
    - 频谱重心变化率 (delta_centroid_pct >= -15.0%，防发闷发浑)
    - 1~4kHz 语音辨识频段能量变化 (delta_speech_band_db >= -2.5dB，防咬字模糊)
    - 停顿处衰减与底噪下限 (pause_floor >= -75dBFS, attenuation <= 23.5dB，防死寂硬切抽吸)
    - 波形动态展宽与削波残留评估
    - 支持 trim_bounds 时间对齐，避免 --trim-silence 场景下前后帧索引错位
    """
    try:
        def _read_pcm(p, ss: float = 0.0, dur: float = 120.0):
            cmd = [
                ffmpeg_exe, "-y", "-hide_banner", "-nostats",
                "-ss", f"{max(0.0, ss):.3f}", "-t", f"{max(0.5, dur):.3f}",
                "-i", safe_ffmpeg_path(p), "-vn", "-c:a", "pcm_f32le",
                "-ar", "22050", "-ac", "1", "-f", "wav", "pipe:1"
            ]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            try:
                out_bytes, _ = proc.communicate()
            except BaseException:
                if proc.poll() is None:
                    try: proc.kill()
                    except Exception: pass
                    try: proc.wait(timeout=5)
                    except Exception: pass
                raise
            if proc.returncode != 0:
                return None, 22050
            sig_read, sr_read = sf.read(io.BytesIO(out_bytes), dtype='float32')
            return sanitize_samples(sig_read), sr_read

        if trim_bounds is not None and trim_bounds[1] > trim_bounds[0]:
            in_ss = float(trim_bounds[0])
            in_dur = min(120.0, float(trim_bounds[1] - trim_bounds[0]))
            s_in, sr = _read_pcm(input_file, ss=in_ss, dur=in_dur)
            s_out, _ = _read_pcm(output_file, ss=0.0, dur=in_dur)
        else:
            s_in, sr = _read_pcm(input_file, ss=0.0, dur=120.0)
            s_out, _ = _read_pcm(output_file, ss=0.0, dur=120.0)
        if s_in is None or s_out is None or len(s_in) == 0 or len(s_out) == 0:
            return {"status": "skipped", "message": "无法解码对比音频样本"}

        f_len = max(1, int(sr * 0.05)) # 50ms 帧
        min_len = min(len(s_in), len(s_out))
        n_f = min_len // f_len
        if n_f < 4:
            return {"status": "skipped", "message": "样本时长过短"}

        f_in = s_in[:n_f * f_len].reshape(n_f, f_len)
        f_out = s_out[:n_f * f_len].reshape(n_f, f_len)
        rms_in = np.sqrt(np.mean(f_in**2, axis=1))
        rms_out = np.sqrt(np.mean(f_out**2, axis=1))

        v_mask = rms_in > np.percentile(rms_in, 40)
        p_mask = rms_in <= np.percentile(rms_in, 25)

        # 1. 频谱重心 (有声帧)
        if np.sum(v_mask) > 0:
            fft_in = np.abs(np.fft.rfft(f_in[v_mask]))
            fft_out = np.abs(np.fft.rfft(f_out[v_mask]))
            freqs = np.fft.rfftfreq(f_len, 1/sr)
            p_in = np.sum(fft_in**2, axis=0) + 1e-12
            p_out = np.sum(fft_out**2, axis=0) + 1e-12
            c_in = float(np.sum(freqs * p_in) / np.sum(p_in))
            c_out = float(np.sum(freqs * p_out) / np.sum(p_out))
            delta_c_pct = float((c_out - c_in) / (c_in + 1e-6) * 100.0)

            # 2. 1~4kHz 语音辨识频段
            m_speech = (freqs >= 1000) & (freqs < 4000)
            r_in = float(np.sum(p_in[m_speech]) / np.sum(p_in))
            r_out = float(np.sum(p_out[m_speech]) / np.sum(p_out))
            delta_sb_db = float(10 * np.log10((r_out + 1e-6) / (r_in + 1e-6)))
        else:
            c_in, c_out, delta_c_pct = 500.0, 500.0, 0.0
            delta_sb_db = 0.0

        # 3. 停顿自然度与底噪下限 (扣除人声整体增益后的“相对压制量”科学裁定)
        if np.sum(v_mask) > 0:
            v_in_db = float(20 * np.log10(np.percentile(rms_in[v_mask], 50) + 1e-12))
            v_out_db = float(20 * np.log10(np.percentile(rms_out[v_mask], 50) + 1e-12))
            speech_gain_db = v_out_db - v_in_db
        else:
            speech_gain_db = 0.0

        if np.sum(p_mask) > 0:
            p_in_db = float(20 * np.log10(np.percentile(rms_in[p_mask], 20) + 1e-12))
            p_out_db = float(20 * np.log10(np.percentile(rms_out[p_mask], 20) + 1e-12))
            p_abs_atten_db = float(p_in_db - p_out_db)
            # 扣除人声整体增益后的停顿相对压制量 (停顿比人声多压的量)
            p_rel_atten_db = float(p_abs_atten_db + speech_gain_db)
        else:
            p_in_db, p_out_db, p_abs_atten_db, p_rel_atten_db = -50.0, -65.0, 15.0, 15.0

        # 4. 波形动态健康度与削波残留度 (Percentile Spread on Active Speech)
        if np.sum(v_mask) > 0:
            a_out_v = np.abs(f_out[v_mask].flatten())
            p90 = float(np.percentile(a_out_v, 90))
            p99 = float(np.percentile(a_out_v, 99))
            spread_p99_p90_db = float(20 * np.log10((p99 + 1e-6) / (p90 + 1e-6)))
        else:
            spread_p99_p90_db = 4.0

        is_dynamic_squashed = (spread_p99_p90_db < 1.8)

        c_pass = (delta_c_pct >= -15.0)
        sb_pass = (delta_sb_db >= -2.5)
        # 停顿质检标准：底噪下限 >= -75 dBFS，且相对人声的净压制量 <= 23.5 dB (留足声学安全余量)
        pause_pass = (p_out_db >= -75.0 and p_rel_atten_db <= 23.5)

        overall = "PASS" if (c_pass and sb_pass and pause_pass) else "WARN"

        return {
            "overall_qc": overall,
            "centroid": {
                "in_hz": round(c_in, 1),
                "out_hz": round(c_out, 1),
                "delta_pct": round(delta_c_pct, 1),
                "status": "PASS" if c_pass else "WARN (发闷)"
            },
            "speech_band_1_4k": {
                "delta_db": round(delta_sb_db, 2),
                "status": "PASS" if sb_pass else "WARN (清晰度下降)"
            },
            "pause_naturalness": {
                "in_floor_dbfs": round(p_in_db, 1),
                "out_floor_dbfs": round(p_out_db, 1),
                "abs_attenuation_db": round(p_abs_atten_db, 1),
                "relative_attenuation_db": round(p_rel_atten_db, 1),
                "attenuation_db": round(p_rel_atten_db, 1),
                "status": "PASS" if pause_pass else "WARN (过度死寂/抽吸)"
            },
            "waveform_dynamics": {
                "spread_p99_p90_db": round(spread_p99_p90_db, 1),
                "is_squashed": is_dynamic_squashed,
                "status": "WARN (方波截顶残留)" if is_dynamic_squashed else "PASS (动态自然)",
                "note": "P99与P90电平差仅 {:.1f}dB (<1.8dB)，源片波形方波化截顶；母带保真处理未恶化听感，但物理失真需回到剪辑软件归零增益重导源片方能消除".format(spread_p99_p90_db) if is_dynamic_squashed else "动态舒展"
            }
        }
    except Exception as e:
        return {"status": "error", "error": str(e)}

def process_audio(
    input_file: str,
    output_file: str,
    master_profile: str = "auto",
    auto_declip: bool = True,
    auto_declick: bool = True,
    auto_deplosive: bool = True,
    auto_repair_dropouts: bool = True,
    export_repaired_file: Optional[str] = None,
    enable_notch_380: bool = False,
    trim_silence: bool = False,
    denoise_strength: float = 1.0,
    keep_ambience: float = 0.05,
    vocal_warmth: float = 1.0,
    speech_clarity: float = 1.0,
    target_lufs: Optional[float] = None,
    max_true_peak: Optional[float] = None,
    sample_rate: Optional[int] = None,
    delivery_preset: str = "standard",
    denoise_engine: str = "auto",
    df_atten_lim: float = 16.0,
    adaptive_eq: bool = True,
    issues_list: Optional[List[Dict[str, Any]]] = None,
    issues_file: Optional[str] = None
) -> Dict[str, Any]:
    """
    两遍 Post-DSP 渲染与 VAD 线性响度对齐流水线 (v7 工业级架构)
    """
    ffmpeg_exe = find_binary(FFMPEG_BIN)
    ffprobe_exe = find_binary(FFPROBE_BIN)

    if not os.path.isfile(input_file):
        raise FileNotFoundError(f"输入文件不存在: {input_file}")

    # 严格校验参数边界与有限性，杜绝 NaN/Inf 或非法数值透传至 DSP/FFmpeg
    valid_engines = {"auto", "wiener", "deepfilternet"}
    if denoise_engine not in valid_engines:
        raise ValueError(f"未知的降噪引擎: '{denoise_engine}'，有效选项为: {sorted(list(valid_engines))}")
    valid_profiles = {"auto", "adobe_studio", "jianyin_standard"}
    if master_profile not in valid_profiles:
        raise ValueError(f"未知的声学预设: '{master_profile}'，有效选项为: {sorted(list(valid_profiles))}")
    valid_presets = {"standard", "podcast_stream"}
    if delivery_preset not in valid_presets:
        raise ValueError(f"未知的交付预设: '{delivery_preset}'，有效选项为: {sorted(list(valid_presets))}")

    for _name, _val, _lo, _hi in [
        ("denoise_strength", denoise_strength, 0.0, 10.0),
        ("keep_ambience", keep_ambience, 0.0, 1.0),
        ("vocal_warmth", vocal_warmth, 0.0, 5.0),
        ("speech_clarity", speech_clarity, 0.0, 5.0),
        ("df_atten_lim", df_atten_lim, 0.1, 100.0),
    ]:
        if not isinstance(_val, (int, float)) or not math.isfinite(float(_val)) or not (_lo <= float(_val) <= _hi):
            raise ValueError(f"参数 {_name}={_val} 无效，必须为 [{_lo}, {_hi}] 范围内的有限数值")
    if target_lufs is not None:
        if not isinstance(target_lufs, (int, float)) or not math.isfinite(float(target_lufs)) or not (-70.0 <= float(target_lufs) <= -1.0):
            raise ValueError(f"参数 target_lufs={target_lufs} 无效，必须为 [-70.0, -1.0] 范围内的有限数值")
        target_lufs = float(target_lufs)
    if max_true_peak is not None:
        if not isinstance(max_true_peak, (int, float)) or not math.isfinite(float(max_true_peak)) or not (-24.0 <= float(max_true_peak) <= 0.0):
            raise ValueError(f"参数 max_true_peak={max_true_peak} 无效，必须为 [-24.0, 0.0] 范围内的有限数值")
        max_true_peak = float(max_true_peak)
    if sample_rate is not None:
        if not isinstance(sample_rate, int) or isinstance(sample_rate, bool) or not (8000 <= sample_rate <= 192000):
            raise ValueError(f"参数 sample_rate={sample_rate} 无效，必须为 [8000, 192000] 范围内的整数")

    if issues_file is not None:
        issues_list = load_issues_file(issues_file)
    elif issues_list is not None and _de_mod is not None and hasattr(_de_mod, "validate_issues_list"):
        issues_list = _de_mod.validate_issues_list(issues_list)

    # 拦截输入与输出（及导出修复文件）指向同一文件（兼容 Windows 大小写不敏感与符号链接）
    assert_distinct_paths(input_file, output_file)
    if export_repaired_file:
        assert_distinct_paths(input_file, export_repaired_file)
        assert_distinct_paths(output_file, export_repaired_file)

    ext = os.path.splitext(output_file)[1].lower()
    if (delivery_preset == "podcast_stream" or ext == ".mp3") and sample_rate is not None and sample_rate > 48000:
        raise ValueError(f"MP3 / podcast_stream 编码器最高支持 48000 Hz，无法设置 sample_rate={sample_rate}")

    safe_in = safe_ffmpeg_path(input_file)
    info = get_audio_info(input_file, ffprobe_exe)
    sr = sample_rate or info["sample_rate"]
    in_ext = os.path.splitext(input_file)[1].lower()
    video_exts = {".mp4", ".mkv", ".mov", ".flv", ".webm", ".avi"}
    input_is_video = in_ext in video_exts or bool(info.get("has_video", False))
    output_is_video = ext in video_exts
    mux_video = output_is_video and input_is_video

    # 策略与目标响度设定
    resolved_profile = master_profile
    if master_profile == "auto":
        resolved_profile = "jianyin_standard" if (output_is_video or (input_is_video and delivery_preset != "podcast_stream")) else "adobe_studio"

    if delivery_preset == "podcast_stream":
        target_lufs = target_lufs if target_lufs is not None else -16.0
        max_true_peak = max_true_peak if max_true_peak is not None else -1.5
    elif resolved_profile == "jianyin_standard":
        target_lufs = target_lufs if target_lufs is not None else -12.0
        max_true_peak = max_true_peak if max_true_peak is not None else -1.0
    else: # adobe_studio
        target_lufs = target_lufs if target_lufs is not None else -16.0
        max_true_peak = max_true_peak if max_true_peak is not None else -1.5

    target_lra = 7.0 if resolved_profile == "jianyin_standard" else 9.0

    # 1. 测量输入音频初始响度 (Pass 1 度量)
    before_metrics = measure_loudness(
        input_file, ffmpeg_exe, 
        target_i=target_lufs, target_lra=target_lra, target_tp=max_true_peak
    )

    temp_files = []

    try:
        # 全流程采用 pcm_f32le 提取，杜绝三次 16-bit 量化与截顶
        fd_raw, raw_wav = tempfile.mkstemp(suffix=".wav")
        os.close(fd_raw); temp_files.append(raw_wav)
        
        # 先以 float32 提取原始无损 PCM (自动启用 RF64 支持 >4GB 超长音轨)
        cmd_extract_raw = [
            ffmpeg_exe, "-y", "-hide_banner", "-nostats", "-threads", "2",
            "-i", safe_in, "-vn", "-c:a", "pcm_f32le", "-ar", str(sr),
            "-rf64", "auto", raw_wav
        ]
        ret, _, err = run_command(cmd_extract_raw)
        if ret != 0: raise RuntimeError(f"FFmpeg PCM 提取失败: {err}")

        # 连续满幅平顶游程与不可逆方波化严重度分析
        raw_samples, _ = sf.read(raw_wav, dtype='float32')
        raw_samples = sanitize_samples(raw_samples)
        if raw_samples.size == 0:
            raise ValueError(f"输入音频不含有效采样数据: {input_file}")
        clip_eval = analyze_clipping_severity(raw_samples, sr)
        is_hard_clipped, n_clip_runs, total_clipped = detect_hard_clipping_runs(raw_samples, sr=sr)
        has_clipping = (is_hard_clipped or clip_eval["is_severe_irreparable"]) and auto_declip

        if clip_eval["is_severe_irreparable"]:
            print("\n" + "=" * 78, file=sys.stderr)
            print("[严重声学警报] 检测到源音频发生不可逆方波化硬削波 (Crest Factor 极低)！", file=sys.stderr)
            print(f"  - 贴近满幅样点占比: {clip_eval['clipped_ratio']*100:.1f}% (溢出满幅占比: {clip_eval['over_one_ratio']*100:.1f}%)", file=sys.stderr)
            print(f"  - 有声段峰均比:     {clip_eval['voiced_crest_factor_db']:.1f} dB (正常人声 9~15 dB，纯方波 0 dB)", file=sys.stderr)
            print("  - 声学判定:         波形顶部物理信息已彻底丢失，传统样条插值/adeclip 无法恢复原声！", file=sys.stderr)
            print("  - 根源排查:         剪辑软件（如剪映 / Premiere / DaVinci）工程内音量增益过大或叠加响度统一导致方波截顶。", file=sys.stderr)
            print("  - 处置建议:", file=sys.stderr)
            print("    1. 首选: 回到剪辑工程将音量增益调回 0 dB，确保真峰值 <= -1 dBTP 后重新导出；", file=sys.stderr)
            print("    2. 次选: 建议改用 VoiceFixer / Adobe Podcast Enhance 等生成式 AI 补全模型。", file=sys.stderr)
            print("  - 自动化保护:       系统已自动限制自适应 EQ 修正量与停顿过度衰减，防止失真谐波劣化听感。", file=sys.stderr)
            print("=" * 78 + "\n", file=sys.stderr)

        # 自动断层自愈：检测音色断层并局部零相位等增益无感修复 (融入母带链路，设置 save_files=False 绝不生成冗余文件)
        auto_repair_status = "none"
        timbre_issues: List[Dict[str, Any]] = []
        auto_clip_issues: List[Dict[str, Any]] = []
        if (auto_repair_dropouts or export_repaired_file) and apply_targeted_repair is not None:
            if issues_list is not None:
                # 显式传入听审问题清单时，严禁静默吞错
                timbre_issues = [x for x in issues_list if "音色断层" in x.get("type", "")]
                if auto_repair_dropouts and timbre_issues:
                    fd_rep_tmp, rep_tmp = tempfile.mkstemp(suffix=".wav")
                    os.close(fd_rep_tmp); temp_files.append(rep_tmp)
                    apply_targeted_repair(
                        raw_wav, timbre_issues, rep_tmp,
                        ffmpeg_exe=ffmpeg_exe, target_sr=sr
                    )
                    rep_samples, rep_sr = sf.read(rep_tmp, dtype='float32')
                    rep_samples = sanitize_samples(rep_samples)
                    if rep_sr != sr and rep_sr > 0:
                        gcd = math.gcd(int(sr), int(rep_sr))
                        rep_samples = signal.resample_poly(rep_samples, int(sr) // gcd, int(rep_sr) // gcd, axis=0).astype(np.float32)
                    raw_samples = rep_samples
                    auto_repair_status = f"repaired_{len(timbre_issues)}_timbre_issues"
                    try: os.remove(rep_tmp)
                    except Exception: pass
            elif diagnose_audio is not None:
                try:
                    # 复用已提取的 raw_wav，常规母带跳过重复削波扫描；仅当需要 --export-repaired 时一并收集可修复硬削波项
                    diag_src = raw_wav if (not export_repaired_file or sample_rate is None) else input_file
                    diag = diagnose_audio(
                        diag_src, ffmpeg_exe=ffmpeg_exe, export_daw_markers=False,
                        save_files=False, skip_clipping_scan=(not export_repaired_file)
                    )
                    # 自动母带自愈防线：仅针对置信度 >= 0.90 且严重度为“严重”的真正断层触发自动修复，绝不误修正常语音
                    timbre_issues = [
                        x for x in diag.get("issues", [])
                        if "音色断层" in x.get("type", "") and x.get("severity") == "严重" and x.get("confidence", 0.0) >= 0.90
                    ]
                    if export_repaired_file and not clip_eval["is_severe_irreparable"]:
                        auto_clip_issues = [
                            x for x in diag.get("issues", [])
                            if "硬削波" in x.get("type", "")
                        ]
                    if auto_repair_dropouts and timbre_issues:
                        fd_rep_tmp, rep_tmp = tempfile.mkstemp(suffix=".wav")
                        os.close(fd_rep_tmp); temp_files.append(rep_tmp)
                        apply_targeted_repair(
                            raw_wav, timbre_issues, rep_tmp,
                            ffmpeg_exe=ffmpeg_exe, target_sr=sr
                        )
                        rep_samples, rep_sr = sf.read(rep_tmp, dtype='float32')
                        rep_samples = sanitize_samples(rep_samples)
                        if rep_sr != sr and rep_sr > 0:
                            gcd = math.gcd(int(sr), int(rep_sr))
                            rep_samples = signal.resample_poly(rep_samples, int(sr) // gcd, int(rep_sr) // gcd, axis=0).astype(np.float32)
                        raw_samples = rep_samples
                        auto_repair_status = f"repaired_{len(timbre_issues)}_timbre_issues"
                        try: os.remove(rep_tmp)
                        except Exception: pass
                except Exception as e:
                    auto_repair_status = f"failed: {str(e)}"

        # raw_wav 已不再需要，尽早释放临时磁盘占用
        try: os.remove(raw_wav)
        except Exception: pass

        # 若用户显式要求导出定向修复中间件，按目标后缀正确编码封装（杜绝 WAV 伪装 MP3/MP4 丢画）
        exported_repaired_path = None
        if export_repaired_file and apply_targeted_repair is not None:
            export_issues = issues_list if issues_list is not None else (timbre_issues + auto_clip_issues)
            apply_targeted_repair(
                input_file, export_issues, export_repaired_file,
                ffmpeg_exe=ffmpeg_exe, target_sr=sample_rate
            )
            exported_repaired_path = os.path.abspath(export_repaired_file)

        # 互补零相位去喷麦 (210Hz 分频覆盖 120~180Hz 气流冲击，旁路严格零损耗，不影响正常人声基频)
        if auto_deplosive:
            raw_samples = apply_complementary_deplosive(raw_samples, sr, cutoff_hz=210.0, ratio_thresh=3.0)

        # 写入 Pre-DSP 中间层 (float32) 后立即释放原始大数组内存
        fd_pre, pre_wav = tempfile.mkstemp(suffix=".wav")
        os.close(fd_pre); temp_files.append(pre_wav)
        _write_float_wav(pre_wav, raw_samples, sr)
        del raw_samples

        # 执行前置高通与可选 adeclip / adeclick
        fd_filtered, filtered_wav = tempfile.mkstemp(suffix=".wav")
        os.close(fd_filtered); temp_files.append(filtered_wav)
        
        pre_filters = []
        if has_clipping and not clip_eval["is_severe_irreparable"]:
            pre_filters.append("adeclip=w=55:o=75:a=8:t=10")
            pre_filters.append("volume=-3dB")
        elif has_clipping and clip_eval["is_severe_irreparable"]:
            # 严重方波化硬削波场景下，样条插值 adeclip 无法恢复物理信息且徒增人工伪影，直接安全旁路
            pass
        if auto_declick:
            pre_filters.append("adeclick=w=20:o=75:a=2:t=4.5")
        # 前置高通优化为一级 60Hz (斜率 -6dB/oct)，杜绝 75Hz 四阶滤波导致男声发薄
        pre_filters.append("highpass=f=60:poles=1")

        cmd_pre = [
            ffmpeg_exe, "-y", "-hide_banner", "-nostats", "-threads", "2",
            "-i", pre_wav, "-af", ",".join(pre_filters),
            "-c:a", "pcm_f32le", "-rf64", "auto", filtered_wav
        ]
        ret, _, err = run_command(cmd_pre)
        if ret != 0: raise RuntimeError(f"Pre-DSP 滤波失败: {err}")
        try: os.remove(pre_wav)
        except Exception: pass

        # 2. 核心降噪调度 (支持 DeepFilterNet3 神经降噪与原生时变维纳滤波双引擎体系，内置声学保真自适应级联回退)
        fd_cleaned, cleaned_wav = tempfile.mkstemp(suffix=".wav")
        os.close(fd_cleaned); temp_files.append(cleaned_wav)

        cascade_candidates = []
        if denoise_engine == "deepfilternet":
            cascade_candidates = [
                {"type": "dfn", "atten": df_atten_lim, "ambience": keep_ambience, "label": f"DFN3 强制模式 ({df_atten_lim:.0f}dB)"}
            ]
        elif denoise_engine == "wiener":
            cascade_candidates = [
                {"type": "wiener", "strength": denoise_strength, "ambience": keep_ambience, "floor": -18.0, "label": "原生时变维纳滤波 (Wiener)"}
            ]
        else: # "auto"
            if clip_eval["is_severe_irreparable"]:
                # 针对严重方波化失真素材，DFN3 会将方波谐波当成噪声切除致发闷，直接采用时变维纳降噪
                cascade_candidates = [
                    {"type": "wiener", "strength": denoise_strength, "ambience": max(0.08, keep_ambience), "floor": -15.0, "label": "原生时变维纳滤波 (Wiener, 严重削波首选引擎)"}
                ]
            else:
                cascade_candidates = [
                    {"type": "dfn", "atten": df_atten_lim, "ambience": keep_ambience, "label": f"DFN3 标准模式 ({df_atten_lim:.0f}dB)"},
                    {"type": "dfn", "atten": 6.0, "ambience": 0.15, "label": "DFN3 柔和模式 (6dB)"},
                    {"type": "dfn", "atten": 6.0, "ambience": 0.30, "label": "DFN3 高保真模式 (6dB+amb0.3)"},
                    {"type": "wiener", "strength": denoise_strength, "ambience": keep_ambience, "floor": -18.0, "label": "原生时变维纳滤波 (Wiener, 防发闷终极回退)"}
                ]

        d_filtered = None
        if any(c["type"] == "dfn" for c in cascade_candidates):
            d_filtered, _ = sf.read(filtered_wav, dtype='float32')

        actual_engine = "wiener"
        vad_metrics = None
        denoise_succeeded = False

        for cand in cascade_candidates:
            c_type = cand["type"]
            c_label = cand["label"]
            if c_type == "dfn":
                ok = process_neural_denoise_deepfilter(
                    filtered_wav, cleaned_wav,
                    target_sr=sr,
                    atten_lim_db=cand["atten"],
                    denoise_strength=denoise_strength,
                    keep_ambience=cand["ambience"]
                )
                if ok:
                    d_cl, _ = sf.read(cleaned_wav, dtype='float32')
                    d_cl = sanitize_samples(d_cl)
                    d_c_pct, d_sb_db, is_safe = check_spectral_preservation(d_filtered, d_cl, sr)
                    if is_safe or cand == cascade_candidates[-1]:
                        actual_engine = "deepfilternet3"
                        vad_metrics = analyze_signal_vad(d_cl, sr)
                        del d_cl
                        denoise_succeeded = True
                        break
                    else:
                        del d_cl
                        print(f"[降噪声学自愈] 检测到 {c_label} 导致音色发闷 (重心 {d_c_pct:+.1f}%, 1~4kHz {d_sb_db:+.1f} dB)，启动声学保护降级...", file=sys.stderr)
            elif c_type == "wiener":
                vad_metrics = process_fullband_spectral_denoise(
                    filtered_wav, cleaned_wav,
                    denoise_strength=cand["strength"],
                    keep_ambience=cand["ambience"],
                    floor_db=cand["floor"]
                )
                actual_engine = "wiener"
                denoise_succeeded = True
                break

        if d_filtered is not None:
            del d_filtered

        if not denoise_succeeded:
            raise RuntimeError(
                f"降噪引擎 '{denoise_engine}' 未能成功执行。"
                "若指定了 deepfilternet，请确认已安装 torch 与 deepfilternet，或改用 --denoise-engine auto / wiener。"
            )

        if vad_metrics is None:
            d_cl, _ = sf.read(cleaned_wav, dtype='float32')
            vad_metrics = analyze_signal_vad(sanitize_samples(d_cl), sr)
            del d_cl

        fd_post, post_dsp_wav = tempfile.mkstemp(suffix=".wav")
        os.close(fd_post); temp_files.append(post_dsp_wav)

        abs_output = os.path.abspath(output_file)
        out_dir = os.path.dirname(abs_output)
        if out_dir and not os.path.exists(out_dir):
            os.makedirs(out_dir, exist_ok=True)

        # 底噪自适应扩展门深度：降噪后若底噪已极静 (<= -56 dBFS)，大幅柔化扩展门防止把安静录音压入 <-75 dBFS 数字死寂
        nf_post_db = float(vad_metrics.get("noise_floor_db", -45.0))
        if clip_eval["is_severe_irreparable"]:
            gate_range = 0.60
        elif nf_post_db <= -56.0:
            gate_range = 0.90
        elif nf_post_db <= -51.0:
            gate_range = 0.65
        else:
            gate_range = 0.45
        deesser_intensity = 0.25
        lp_f = min(16500, int(sr * 0.45))

        is_lossy = ext in {".mp3", ".m4a", ".aac", ".ogg", ".opus"} or output_is_video
        base_tp_headroom = 1.0 if is_lossy else 0.2

        def _make_stage_path() -> str:
            fd_s, s_path = tempfile.mkstemp(prefix=".asm_stage_", suffix=(ext or ".wav"), dir=out_dir)
            os.close(fd_s)
            temp_files.append(s_path)
            return s_path

        def render_master_output(gain_db: float, limit_val: float, target_path: str, trim_flag: bool, t0_s: float, t1_s: float) -> Tuple[int, str]:
            safe_lim = float(np.clip(limit_val, 0.0625, 1.0))
            filters = [
                f"volume={gain_db:.2f}dB",
                f"alimiter=level=disabled:limit={safe_lim:.4f}:attack=5:release=50:asc=1:asc_level=0.5:latency=1"
            ]
            c = [ffmpeg_exe, "-y", "-hide_banner", "-nostats", "-threads", "2"]
            if mux_video:
                if ext == ".mp4":
                    sub_flags = ["-map", "0:s?", "-c:s", "mov_text"]
                elif ext == ".webm":
                    sub_flags = ["-sn"]
                else:
                    sub_flags = ["-map", "0:s?", "-c:s", "copy"]
                if trim_flag:
                    v_codec_flags = (
                        ["-c:v", "libvpx-vp9", "-crf", "30", "-b:v", "0", "-deadline", "realtime"]
                        if ext == ".webm"
                        else ["-c:v", "libx264", "-crf", "18", "-preset", "veryfast"]
                    )
                    c.extend([
                        "-ss", f"{t0_s:.3f}", "-to", f"{t1_s:.3f}", "-i", safe_in,
                        "-ss", f"{t0_s:.3f}", "-to", f"{t1_s:.3f}", "-i", post_dsp_wav,
                        "-map", "0:v:0?", "-map", "1:a:0", *sub_flags,
                        "-map_metadata", "0", "-map_chapters", "0",
                        *v_codec_flags
                    ])
                else:
                    c.extend([
                        "-i", safe_in,
                        "-i", post_dsp_wav,
                        "-map", "0:v:0?", "-map", "1:a:0", *sub_flags,
                        "-map_metadata", "0", "-map_chapters", "0",
                        "-c:v", "copy"
                    ])
            else:
                if trim_flag:
                    c.extend(["-ss", f"{t0_s:.3f}", "-to", f"{t1_s:.3f}"])
                c.extend(["-i", post_dsp_wav])
                
            c.extend(["-af", ",".join(filters)])
            
            in_codec = str(info.get("codec_name", "")).lower()
            in_is_pcm_or_lossless = in_codec.startswith("pcm_") or in_codec in {"flac", "alac", "wavpack"}
            in_bitrate = info.get("bit_rate", 0)
            if in_bitrate > 0 and not in_is_pcm_or_lossless:
                target_bitrate_k = min(512, max(320, in_bitrate // 1000))
            else:
                target_bitrate_k = 320

            if output_is_video:
                if ext == ".webm":
                    if sample_rate in {8000, 12000, 16000, 24000, 48000}:
                        c.extend(["-ar", str(sample_rate)])
                    c.extend(["-c:a", "libopus", "-b:a", "192k"])
                else:
                    if sample_rate: c.extend(["-ar", str(sample_rate)])
                    c.extend(["-c:a", "aac", "-b:a", f"{target_bitrate_k}k"])
            elif delivery_preset == "podcast_stream":
                pod_sr = str(sample_rate or 44100)
                c.extend(["-vn", "-c:a", "libmp3lame", "-b:a", "64k", "-ac", "1", "-ar", pod_sr])
            else:
                if ext == ".mp3":
                    mp3_sr = sample_rate if sample_rate else (48000 if sr > 48000 else None)
                    if mp3_sr: c.extend(["-ar", str(mp3_sr)])
                    if info.get("channels", 2) > 2: c.extend(["-ac", "2"])
                    c.extend(["-vn", "-c:a", "libmp3lame", "-b:a", "320k"])
                elif ext in {".m4a", ".aac"}:
                    if sample_rate: c.extend(["-ar", str(sample_rate)])
                    c.extend(["-vn", "-c:a", "aac", "-b:a", f"{target_bitrate_k}k"])
                elif ext == ".flac":
                    if sample_rate: c.extend(["-ar", str(sample_rate)])
                    c.extend(["-vn", "-c:a", "flac"])
                elif ext == ".wav":
                    if sample_rate: c.extend(["-ar", str(sample_rate)])
                    c.extend(["-vn", "-c:a", "pcm_s16le", "-rf64", "auto"])
                elif ext in {".ogg", ".opus"}:
                    if sample_rate in {8000, 12000, 16000, 24000, 48000}:
                        c.extend(["-ar", str(sample_rate)])
                    c.extend(["-vn", "-c:a", "libopus", "-b:a", "192k"])
                else:
                    if sample_rate: c.extend(["-ar", str(sample_rate)])
                    c.extend(["-vn"])
            c.append(safe_ffmpeg_path(target_path))
            ret_code, _, err_out = run_command(c)
            return ret_code, err_out

        def _run_post_and_master_pass(cur_vad: Dict[str, Any]) -> Dict[str, Any]:
            # 前级增益结构预归一化到 -23.0 LUFS 广播标准电平并预留 3.0 dB 动态余量 (实入动态链 -26.0 LUFS，
            # 使 -38 dB 柔性扩展门与 -20 dB 压缩器处于 2~4 dB 最佳工作区，同时支持 >=0 LUFS 过载音频下压)
            m_cl = measure_loudness(cleaned_wav, ffmpeg_exe, target_i=-23.0)
            c_lufs_val = m_cl["input_i"]
            if math.isfinite(c_lufs_val) and c_lufs_val > -70.0:
                staging_gain = float(np.clip(-23.0 - c_lufs_val, -25.0, 25.0) - 3.0)
            else:
                staging_gain = -3.0

            p_filters = [f"volume={staging_gain:.2f}dB"]
            p_filters.append(f"agate=threshold=-38dB:ratio=1.5:range={gate_range}:attack=15:release=250")

            eq_filters: List[str] = []
            if adaptive_eq:
                data_for_eq, _ = sf.read(cleaned_wav, dtype='float32')
                eq_filters = compute_adaptive_vocal_eq(
                    sanitize_samples(data_for_eq), sr,
                    vad_mask=cur_vad.get("vad_mask"),
                    vocal_warmth=vocal_warmth,
                    speech_clarity=speech_clarity,
                    profile=resolved_profile,
                    is_severe_clipped=clip_eval["is_severe_irreparable"]
                )
                del data_for_eq

            if eq_filters:
                p_filters.extend(eq_filters)
                if enable_notch_380 and 380 < sr * 0.45:
                    p_filters.append("equalizer=f=380:width_type=q:width=1.8:g=-2.5")
                if resolved_profile == "adobe_studio":
                    p_filters.append("acompressor=threshold=-20dB:ratio=3.2:attack=8:release=100:makeup=3.0dB")
                else:
                    p_filters.append("acompressor=threshold=-18dB:ratio=2.8:attack=10:release=100:makeup=2.5dB")
                p_filters.append(f"deesser=i={deesser_intensity}:m=0.5:f=0.5:s=o")
                p_filters.append(f"lowpass=f={lp_f}:poles=1")
            else:
                f0_val = cur_vad.get("pitch_f0_hz", 0.0)
                is_male = (f0_val > 0.0 and f0_val < 155.0)
                if resolved_profile == "adobe_studio":
                    warmth_fc = 200 if is_male else 240
                    w_gain = (1.8 if is_male else 2.2) * vocal_warmth
                    if warmth_fc < sr * 0.45:
                        p_filters.append(f"equalizer=f={warmth_fc}:width_type=q:width=1.2:g={w_gain:.1f}")
                    if enable_notch_380 and 380 < sr * 0.45:
                        p_filters.append("equalizer=f=380:width_type=q:width=1.8:g=-2.5")
                    c_gain = 1.8 * speech_clarity
                    if 4200 < sr * 0.45:
                        p_filters.append(f"equalizer=f=4200:width_type=q:width=1.0:g={c_gain:.1f}")
                    p_filters.append("acompressor=threshold=-20dB:ratio=3.2:attack=8:release=100:makeup=3.0dB")
                else:
                    w_gain = 1.2 * vocal_warmth
                    if 200 < sr * 0.45:
                        p_filters.append(f"equalizer=f=200:width_type=q:width=1.2:g={w_gain:.1f}")
                    if enable_notch_380 and 380 < sr * 0.45:
                        p_filters.append("equalizer=f=380:width_type=q:width=1.8:g=-2.5")
                    c_gain = 1.5 * speech_clarity
                    if 3800 < sr * 0.45:
                        p_filters.append(f"equalizer=f=3800:width_type=q:width=1.5:g={c_gain:.1f}")
                    p_filters.append("acompressor=threshold=-18dB:ratio=2.8:attack=10:release=100:makeup=2.5dB")
                p_filters.append(f"deesser=i={deesser_intensity}:m=0.5:f=0.5:s=o")
                p_filters.append(f"lowpass=f={lp_f}:poles=1")

            cmd_post = [
                ffmpeg_exe, "-y", "-hide_banner", "-nostats", "-threads", "2",
                "-i", cleaned_wav, "-af", ",".join(p_filters),
                "-c:a", "pcm_f32le", "-rf64", "auto", post_dsp_wav
            ]
            r_post, _, e_post = run_command(cmd_post)
            if r_post != 0:
                raise RuntimeError(f"Post-DSP 渲染失败: {e_post}")

            m_p = measure_loudness(post_dsp_wav, ffmpeg_exe, target_i=target_lufs, target_lra=target_lra, target_tp=max_true_peak)
            meas_post_lufs = m_p["input_i"] if (math.isfinite(m_p["input_i"]) and m_p["input_i"] > -70.0) else target_lufs
            gain_db = float(np.clip(target_lufs - meas_post_lufs, -20.0, 20.0))

            eff_limit_db = max_true_peak - base_tp_headroom
            lin_limit = float(np.clip(10.0 ** (eff_limit_db / 20.0), 0.0625, 1.0))
            t0_s, t1_s = cur_vad["trim_bounds"]
            trim_flag = trim_silence and (t0_s > 0.05 or t1_s < (info["duration"] - 0.05))

            stage_path = _make_stage_path()
            r_out, e_out = render_master_output(gain_db, lin_limit, stage_path, trim_flag, t0_s, t1_s)
            if r_out != 0:
                raise RuntimeError(f"FFmpeg 导出合并失败: {e_out}")

            a_metrics = measure_loudness(stage_path, ffmpeg_exe, target_i=target_lufs, target_lra=target_lra, target_tp=max_true_peak)
            res_corr = False
            lim_const = False

            # 后验响度闭环迭代逼近 (最多 2 次，每次渲染到独立暂存文件，杜绝中途失败截断成品)
            if abs(a_metrics["input_i"] - target_lufs) > 0.35 and a_metrics["input_i"] > -70.0:
                for _ in range(2):
                    curr_dev = target_lufs - a_metrics["input_i"]
                    if abs(curr_dev) <= 0.15:
                        break
                    # 若当前真峰已超标，在推高主体响度的同时微收限幅阈值防止 ISP 溢出
                    if curr_dev > 0 and a_metrics["input_tp"] > max_true_peak:
                        eff_limit_db -= (a_metrics["input_tp"] - max_true_peak + 0.10)
                        lin_limit = float(np.clip(10.0 ** (eff_limit_db / 20.0), 0.0625, 1.0))
                    new_gain = float(np.clip(gain_db + curr_dev, -25.0, 25.0))
                    next_stage = _make_stage_path()
                    r_it, e_it = render_master_output(new_gain, lin_limit, next_stage, trim_flag, t0_s, t1_s)
                    if r_it != 0:
                        raise RuntimeError(f"FFmpeg 响度迭代重渲染失败: {e_it}")
                    old_stage = stage_path
                    stage_path = next_stage
                    try: os.remove(old_stage)
                    except Exception: pass
                    gain_db = new_gain
                    new_m = measure_loudness(stage_path, ffmpeg_exe, target_i=target_lufs, target_lra=target_lra, target_tp=max_true_peak)
                    if abs(new_m["input_i"] - a_metrics["input_i"]) < 0.15 and abs(curr_dev) > 0.5:
                        lim_const = True
                        a_metrics = new_m
                        res_corr = True
                        break
                    a_metrics = new_m
                    res_corr = True

            # 终极真峰值安全保护 (同样通过原子暂存文件重渲染，绝不静默吞错)
            if a_metrics["input_tp"] > max_true_peak and a_metrics["input_tp"] > -60.0:
                tp_overshoot = a_metrics["input_tp"] - max_true_peak
                eff_limit_db -= (tp_overshoot + 0.15)
                lin_limit = float(np.clip(10.0 ** (eff_limit_db / 20.0), 0.0625, 1.0))
                next_stage = _make_stage_path()
                r_tp1, e_tp1 = render_master_output(gain_db, lin_limit, next_stage, trim_flag, t0_s, t1_s)
                if r_tp1 != 0:
                    raise RuntimeError(f"FFmpeg 真峰值限幅重渲染失败: {e_tp1}")
                old_stage = stage_path
                stage_path = next_stage
                try: os.remove(old_stage)
                except Exception: pass
                a_metrics = measure_loudness(stage_path, ffmpeg_exe, target_i=target_lufs, target_lra=target_lra, target_tp=max_true_peak)

                if a_metrics["input_tp"] > max_true_peak and a_metrics["input_tp"] > -60.0:
                    tp_overshoot = a_metrics["input_tp"] - max_true_peak
                    new_gain = gain_db - (tp_overshoot + 0.08)
                    next_stage2 = _make_stage_path()
                    r_tp2, e_tp2 = render_master_output(new_gain, lin_limit, next_stage2, trim_flag, t0_s, t1_s)
                    if r_tp2 != 0:
                        raise RuntimeError(f"FFmpeg 真峰值增益回拉重渲染失败: {e_tp2}")
                    old_stage = stage_path
                    stage_path = next_stage2
                    try: os.remove(old_stage)
                    except Exception: pass
                    gain_db = new_gain
                    a_metrics = measure_loudness(stage_path, ffmpeg_exe, target_i=target_lufs, target_lra=target_lra, target_tp=max_true_peak)

            is_tp_saturated = (a_metrics["input_tp"] >= max_true_peak - 0.15)
            lim_const = lim_const or bool(abs(a_metrics["input_i"] - target_lufs) > 0.35 and is_tp_saturated and a_metrics["input_i"] > -70.0)

            qc = evaluate_master_quality(
                input_file, stage_path, ffmpeg_exe,
                trim_bounds=(t0_s, t1_s) if trim_flag else None
            )
            return {
                "stage_path": stage_path,
                "pre_staging_gain_db": staging_gain,
                "applied_adaptive_filters": eq_filters,
                "measured_post_lufs": meas_post_lufs,
                "exact_gain_db": gain_db,
                "after_metrics": a_metrics,
                "residual_corrected": res_corr,
                "limiter_constrained": lim_const,
                "do_trim": trim_flag,
                "t_start": t0_s,
                "t_end": t1_s,
                "qc_eval": qc
            }

        # 3-6. 执行后级塑形、两遍响度闭环与多维 QC
        pass_res = _run_post_and_master_pass(vad_metrics)

        # 质检闭环自动纠偏回路 (仅在 denoise_engine == "auto" 时允许回退至维纳降噪，完整重跑后级响度与真峰值保护)
        if pass_res["qc_eval"].get("overall_qc") == "WARN" and actual_engine != "wiener" and denoise_engine == "auto":
            c_stat = pass_res["qc_eval"].get("centroid", {}).get("status", "")
            sb_stat = pass_res["qc_eval"].get("speech_band_1_4k", {}).get("status", "")
            if "WARN" in c_stat or "WARN" in sb_stat:
                print(
                    f"[质检闭环自愈] 触发发闷/辨识度下降告警 (重心: {pass_res['qc_eval'].get('centroid', {}).get('delta_pct')}%, "
                    f"1~4kHz: {pass_res['qc_eval'].get('speech_band_1_4k', {}).get('delta_db')} dB)，自动切换至时变维纳降噪重渲染...",
                    file=sys.stderr
                )
                prev_stage = pass_res["stage_path"]
                w_amb = max(0.08, keep_ambience) if clip_eval["is_severe_irreparable"] else keep_ambience
                w_floor = -16.0 if clip_eval["is_severe_irreparable"] else -18.0
                vad_metrics = process_fullband_spectral_denoise(
                    filtered_wav, cleaned_wav,
                    denoise_strength=denoise_strength,
                    keep_ambience=w_amb,
                    floor_db=w_floor
                )
                actual_engine = "wiener"
                pass_res = _run_post_and_master_pass(vad_metrics)
                try: os.remove(prev_stage)
                except Exception: pass

        # 全部渲染与 QC 完成后原子提交最终交付文件，绝不产生半成品
        os.replace(pass_res["stage_path"], abs_output)

        pre_staging_gain_db = pass_res["pre_staging_gain_db"]
        applied_adaptive_filters = pass_res["applied_adaptive_filters"]
        measured_post_lufs = pass_res["measured_post_lufs"]
        exact_gain_db = pass_res["exact_gain_db"]
        after_metrics = pass_res["after_metrics"]
        residual_corrected = pass_res["residual_corrected"]
        limiter_constrained = pass_res["limiter_constrained"]
        do_trim = pass_res["do_trim"]
        t_start = pass_res["t_start"]
        t_end = pass_res["t_end"]
        qc_eval = pass_res["qc_eval"]

        final_info = get_audio_info(abs_output, ffprobe_exe)
        status_str = "delivered_with_qc_warnings" if qc_eval.get("overall_qc") == "WARN" else "success"
        actual_bitrate_kbps = final_info.get("bit_rate", 0) // 1000 if final_info.get("bit_rate") else 0
        soft_expander_range_db = round(20.0 * np.log10(gate_range), 1)
        dev_from_target = (
            round(abs(after_metrics["input_i"] - target_lufs), 2)
            if (math.isfinite(after_metrics["input_i"]) and after_metrics["input_i"] > -90.0)
            else 0.0
        )

        return {
            "status": status_str,
            "input_file": os.path.abspath(input_file),
            "output_file": abs_output,
            "exported_repaired_file": exported_repaired_path,
            "duration_seconds": final_info.get("duration", info["duration"]),
            "audio_codec": final_info.get("codec_name", "unknown"),
            "audio_bitrate_kbps": actual_bitrate_kbps,
            "sample_rate": final_info.get("sample_rate", sr),
            "channels": final_info.get("channels", info["channels"]),
            "master_profile": resolved_profile,
            "denoise_engine_used": actual_engine,
            "trimmed": do_trim,
            "trim_bounds": [round(t_start, 3), round(t_end, 3)] if do_trim else None,
            "clipping_analysis": clip_eval,
            "qc_evaluation": qc_eval,
            "signal_analyzer": {
                "noise_floor_dbfs": vad_metrics["noise_floor_db"],
                "speech_peak_dbfs": vad_metrics["speech_peak_db"],
                "active_speech_ratio_pct": vad_metrics["speech_ratio"],
                "speaker_f0_hz": vad_metrics.get("pitch_f0_hz", 0.0),
                "vocal_type": vad_metrics.get("vocal_type", "unknown"),
                "gain_staging_applied_db": round(pre_staging_gain_db, 2),
                "post_dsp_measured_lufs": round(measured_post_lufs, 2),
                "linear_gain_applied_db": round(exact_gain_db, 2),
                "residual_correction_applied": residual_corrected,
                "limiter_constrained_by_true_peak": limiter_constrained,
                "auto_timbre_repair_status": auto_repair_status
            },
            "operations": {
                "hard_clipping_detected": is_hard_clipped,
                "clip_runs_count": n_clip_runs,
                "auto_declip_applied": auto_declip and has_clipping and not clip_eval["is_severe_irreparable"],
                "dynamic_deplosive": auto_deplosive,
                "deplosive_cutoff_hz": 210.0 if auto_deplosive else None,
                "auto_declick": auto_declick,
                "soft_expander_range": gate_range,
                "soft_expander_range_db": soft_expander_range_db,
                "denoise_engine_used": actual_engine,
                "adaptive_eq_applied": len(applied_adaptive_filters) > 0,
                "adaptive_eq_filters": applied_adaptive_filters,
                "deesser_intensity": deesser_intensity,
                "climiter_ceiling_dbtp": max_true_peak
            },
            "metrics": {
                "before": {
                    "integrated_lufs": before_metrics["input_i"],
                    "true_peak_dbtp": before_metrics["input_tp"],
                    "loudness_range_lu": before_metrics["input_lra"]
                },
                "after": {
                    "integrated_lufs": after_metrics["input_i"],
                    "true_peak_dbtp": after_metrics["input_tp"],
                    "loudness_range_lu": after_metrics["input_lra"],
                    "deviation_from_target_lu": dev_from_target
                }
            }
        }
    finally:
        for tmp in temp_files:
            if os.path.exists(tmp):
                try: os.remove(tmp)
                except Exception: pass

def process_file_worker(args_dict: dict) -> dict:
    """子进程独立 Worker"""
    return process_audio(**args_dict)

def _is_output_dir_arg(out_arg: Optional[str], is_multi: bool, known_exts: set) -> bool:
    """判断 -o / --report-html 是否代表目标目录（兼容新建目录、尾斜杠、带点号目录名如 out_v1.0）"""
    if not out_arg:
        return False
    if os.path.isdir(out_arg):
        return True
    if out_arg.endswith(("/", "\\")) or out_arg.endswith(os.sep):
        return True
    ext = os.path.splitext(out_arg)[1].lower()
    if ext == "":
        return True
    return ext not in known_exts

def _allocate_unique_path(
    dest_dir: str,
    base_stem: str,
    suffix_tag: str,
    out_ext: str,
    in_ext: str,
    src_path: str,
    used_keys: set
) -> str:
    """为批量输出分配零碰撞绝对路径：先尝试常规命名，冲突时依次追加源后缀、父目录名与序号"""
    candidates = [
        os.path.join(dest_dir, f"{base_stem}{suffix_tag}{out_ext}"),
    ]
    in_tag = in_ext.lstrip(".").lower()
    if in_tag:
        candidates.append(os.path.join(dest_dir, f"{base_stem}_{in_tag}{suffix_tag}{out_ext}"))
    parent_tag = os.path.basename(os.path.dirname(os.path.abspath(src_path)))
    if parent_tag:
        clean_parent = "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in parent_tag).strip("_")
        if clean_parent:
            candidates.append(os.path.join(dest_dir, f"{clean_parent}_{base_stem}{suffix_tag}{out_ext}"))
            if in_tag:
                candidates.append(os.path.join(dest_dir, f"{clean_parent}_{base_stem}_{in_tag}{suffix_tag}{out_ext}"))
    for cand in candidates:
        abs_c = os.path.abspath(cand)
        key = os.path.normcase(abs_c)
        if key not in used_keys:
            used_keys.add(key)
            return abs_c
    idx = 2
    while True:
        abs_c = os.path.abspath(os.path.join(dest_dir, f"{base_stem}_{idx}{suffix_tag}{out_ext}"))
        key = os.path.normcase(abs_c)
        if key not in used_keys:
            used_keys.add(key)
            return abs_c
        idx += 1

def main():
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            try:
                _stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

    parser = argparse.ArgumentParser(
        description="Audio Enhancer CLI: 生产级语音与播客母带处理工具 (v7)",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("inputs", nargs="*", default=None, help="输入文件路径、目录或通配符")
    parser.add_argument("-i", "--input", default=None, help="单文件输入路径")
    parser.add_argument("-o", "--output", help="输出文件路径或输出目录")
    
    # 声学预设与交付
    parser.add_argument("--profile", choices=["auto", "adobe_studio", "jianyin_standard"], default="auto", 
                        help="声学预设策略：auto (自适应调度，推荐), adobe_studio (播客电台大振膜质感, -16LUFS) 或 jianyin_standard (短视频高冲击力标准, -12LUFS)")
    parser.add_argument("--delivery", choices=["standard", "podcast_stream"], default="standard",
                        help="交付分发预设：standard (正常编码导出), podcast_stream (64k 单声道 MP3 极速分发规格)")
    
    # 模块开关
    parser.add_argument("--no-declip", action="store_true", help="禁用游程硬削波修复")
    parser.add_argument("--no-declick", action="store_true", help="禁用温和口水音消除 (adeclick)")
    parser.add_argument("--no-deplosive", action="store_true", help="禁用互补零相位去喷麦 (Dynamic De-plosive)")
    parser.add_argument("--no-auto-repair", action="store_true", help="禁用母带前置阶段的局部音色断层自动自愈修复")
    parser.add_argument("--notch-380", action="store_true", help="显式开启 380Hz -2.5dB 箱体浑浊感陷波 (默认关闭)")
    parser.add_argument("--trim-silence", action="store_true", help="主动开启基于 VAD 的首尾静音裁切 (默认关闭；开启时对音频和视频均执行智能裁剪并保留呼吸垫)")
    
    # 调节参数
    parser.add_argument("--denoise-engine", choices=["auto", "wiener", "deepfilternet"], default="auto",
                        help="降噪引擎架构：auto (优先使用 DeepFilterNet3 神经网络降噪，若未就绪自动无缝回退至维纳滤波), wiener (原生时变非对称最小跟踪维纳滤波), deepfilternet (强制使用 DeepFilterNet3)")
    parser.add_argument("--df-atten-lim", type=float, default=16.0, help="DeepFilterNet3 最大衰减上限 (dB，默认 16.0，防停顿死寂与抽吸)")
    parser.add_argument("--adaptive-eq", dest="adaptive_eq", action="store_true", default=True,
                        help="启用基于长时平均语音谱 (LTAS) 的自适应 EQ (默认开启)")
    parser.add_argument("--no-adaptive-eq", dest="adaptive_eq", action="store_false",
                        help="禁用基于长时平均语音谱 (LTAS) 的自适应 EQ，回退至基频联动固定两点均衡")
    parser.add_argument("--denoise-strength", type=float, default=1.0, help="降噪强度倍数 (0.0 ~ 2.0)，默认 1.0")
    parser.add_argument("--keep-ambience", type=float, default=0.05, help="环境底噪保留度 (默认 0.05 约 -26dB，避免死寂抽吸)")
    parser.add_argument("--vocal-warmth", type=float, default=1.0, help="胸腔低频共鸣倍数 (0.0 ~ 2.0)，默认 1.0")
    parser.add_argument("--speech-clarity", type=float, default=1.0, help="咬字辅音清晰度倍数 (0.0 ~ 2.0)，默认 1.0")

    # 并发与工程参数
    parser.add_argument("--jobs", "-j", type=int, default=4, help="并发处理进程数 (默认 4，强制单 Worker 线程隔离)")
    parser.add_argument("--target-lufs", type=float, default=None, help="强制指定目标响度 (LUFS)")
    parser.add_argument("--max-true-peak", type=float, default=None, help="强制指定最大真峰值 (dBTP)")
    parser.add_argument("--sample-rate", type=int, default=None, help="目标采样率 (44100 / 48000)")
    parser.add_argument("--analyze-only", action="store_true", help="只测算音频指标，不修改文件")
    parser.add_argument("--diagnose", action="store_true", help="开启全自动问题定位与诊断模式 (扫描音色断层、沉闷段、电平跳变、削波并生成交互式 HTML 报告与 JSON 数据)")
    parser.add_argument("--export-daw-markers", action="store_true", help="显式导出 Audacity 标签 (.txt) 与 Reaper 标记点 (.csv)，默认关闭以避免生成冗余文件")
    parser.add_argument("--report-html", default=None, help="指定 HTML 诊断报告保存路径 (默认自动生成)")
    parser.add_argument("--issues", default=None, help="加载人工听审确认的 issues.json (例如 confirmed_issues.json)，打通听审回路精准定向修复")
    parser.add_argument("--export-clips", action="store_true", help="截取严重/中等问题点前后 5 秒片段供逐条听审")
    parser.add_argument("--repair", action="store_true", help="仅执行定向局部频谱匹配与电平找平修复 (仅修复异常区间，150ms Hann交叉淡化，仅在用户显式要求时使用)")
    parser.add_argument("--export-repaired", action="store_true", help="显式额外导出定向修复版文件 (默认关闭；系统默认仅输出广播母带版，并在母带链路中自动包含断层自愈)")
    parser.add_argument("--qc", action="store_true", help="修复后自动执行二次声学扫描与 QC 复检对比")
    parser.add_argument("--json", action="store_true", help="以标准 JSON 格式输出结果")

    args = parser.parse_args()

    try:
        raw_inputs = list(args.inputs or [])
        if args.input:
            raw_inputs.append(args.input)
        if not raw_inputs:
            if args.json:
                print(json.dumps({"status": "error", "error_message": "未提供输入文件或目录"}, ensure_ascii=False, indent=2, allow_nan=False))
            else:
                parser.print_help()
            sys.exit(1)

        if args.jobs < 1:
            raise ValueError(f"--jobs 必须为 >= 1 的整数，当前值: {args.jobs}")
        if args.sample_rate is not None and not (8000 <= args.sample_rate <= 192000):
            raise ValueError(f"--sample-rate 必须在 [8000, 192000] 范围内，当前值: {args.sample_rate}")
        for _flag, _val, _lo, _hi in [
            ("--denoise-strength", args.denoise_strength, 0.0, 10.0),
            ("--keep-ambience", args.keep_ambience, 0.0, 1.0),
            ("--vocal-warmth", args.vocal_warmth, 0.0, 5.0),
            ("--speech-clarity", args.speech_clarity, 0.0, 5.0),
            ("--df-atten-lim", args.df_atten_lim, 0.1, 100.0),
        ]:
            if not math.isfinite(float(_val)) or not (_lo <= float(_val) <= _hi):
                raise ValueError(f"{_flag}={_val} 无效，必须在 [{_lo}, {_hi}] 范围内")
        if args.target_lufs is not None and (not math.isfinite(args.target_lufs) or not (-70.0 <= args.target_lufs <= -1.0)):
            raise ValueError(f"--target-lufs={args.target_lufs} 无效，必须在 [-70.0, -1.0] 范围内")
        if args.max_true_peak is not None and (not math.isfinite(args.max_true_peak) or not (-24.0 <= args.max_true_peak <= 0.0)):
            raise ValueError(f"--max-true-peak={args.max_true_peak} 无效，必须在 [-24.0, 0.0] 范围内")

        def _is_generated_artifact(fname: str) -> bool:
            stem, _ = os.path.splitext(fname)
            return stem.endswith("_enhanced_master") or stem.endswith("_repaired")

        valid_exts = {".mp4", ".mkv", ".mov", ".flv", ".webm", ".avi", ".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus"}
        known_media_exts = valid_exts | {".wma", ".m4v", ".ts", ".aiff", ".aif"}
        known_html_exts = {".html", ".htm"}

        discovered: Dict[str, Tuple[str, Optional[str]]] = {}
        for inp in raw_inputs:
            if os.path.isdir(inp):
                abs_root = os.path.abspath(inp)
                for root, dirs, files in os.walk(abs_root):
                    # 跳过诊断切片目录，避免批量处理时递归误处理切片
                    dirs[:] = sorted([d for d in dirs if not d.endswith("_clips")])
                    for f in sorted(files):
                        if os.path.splitext(f)[1].lower() in valid_exts and not _is_generated_artifact(f):
                            abs_f = os.path.abspath(os.path.join(root, f))
                            key = os.path.normcase(os.path.realpath(abs_f))
                            discovered.setdefault(key, (abs_f, abs_root))
            elif "*" in inp or "?" in inp:
                for m in sorted(glob.glob(inp)):
                    if os.path.isfile(m) and os.path.splitext(m)[1].lower() in valid_exts and not _is_generated_artifact(os.path.basename(m)):
                        abs_f = os.path.abspath(m)
                        key = os.path.normcase(os.path.realpath(abs_f))
                        discovered.setdefault(key, (abs_f, None))
            elif os.path.isfile(inp):
                abs_f = os.path.abspath(inp)
                key = os.path.normcase(os.path.realpath(abs_f))
                discovered.setdefault(key, (abs_f, None))

        file_entries = sorted(discovered.values(), key=lambda item: item[0])
        file_list = [item[0] for item in file_entries]
        if not file_list:
            raise FileNotFoundError("未匹配到任何有效的音频或视频文件")

        external_issues = None
        if args.issues:
            external_issues = load_issues_file(args.issues)
            if not args.json:
                print(f"[听审闭环] 成功载入外部确认问题清单: {args.issues} (共 {len(external_issues)} 项)")

        if args.diagnose or args.repair:
            if diagnose_audio is None:
                raise RuntimeError("未找到 diagnose_engine 模块，请检查 diagnose_engine.py 是否存在！")
            ffmpeg_exe = find_binary(FFMPEG_BIN)
            ffprobe_exe = find_binary(FFPROBE_BIN)

            multi_diag = len(file_entries) > 1
            html_is_dir = _is_output_dir_arg(args.report_html, multi_diag, known_html_exts)
            out_is_dir = _is_output_dir_arg(args.output, multi_diag, known_media_exts)
            used_html_keys: set = set()
            used_rep_keys: set = set()

            results = []
            for f, walk_root in file_entries:
                base_name, ext = os.path.splitext(f)
                base_leaf = os.path.basename(base_name)

                report_html_target = args.report_html
                if report_html_target:
                    if html_is_dir:
                        sub_dir = os.path.relpath(os.path.dirname(f), walk_root) if walk_root else ""
                        h_dir = os.path.normpath(os.path.join(os.path.abspath(report_html_target), sub_dir))
                        os.makedirs(h_dir, exist_ok=True)
                        report_html_target = _allocate_unique_path(h_dir, base_leaf, "_diagnose", ".html", ext, f, used_html_keys)
                    elif multi_diag:
                        r_base, r_ext = os.path.splitext(os.path.abspath(report_html_target))
                        report_html_target = _allocate_unique_path(
                            os.path.dirname(r_base), f"{os.path.basename(r_base)}_{base_leaf}", "", r_ext or ".html", ext, f, used_html_keys
                        )

                if external_issues is not None:
                    res = {
                        "status": "success",
                        "file": os.path.abspath(f),
                        "duration_seconds": get_audio_info(f, ffprobe_exe)["duration"],
                        "issues_count": len(external_issues),
                        "issues": external_issues,
                        "saved_html": None, "saved_json": os.path.abspath(args.issues)
                    }
                else:
                    res = diagnose_audio(
                        f, ffmpeg_exe=ffmpeg_exe,
                        output_html=report_html_target,
                        export_daw_markers=args.export_daw_markers
                    )
                
                if args.export_clips:
                    clips = export_issue_clips(f, res["issues"], ffmpeg_exe=ffmpeg_exe)
                    res["exported_clips_count"] = len(clips)
                    res["exported_clips_dir"] = os.path.dirname(clips[0]) if clips else None

                if args.repair:
                    if args.output and out_is_dir:
                        sub_dir = os.path.relpath(os.path.dirname(f), walk_root) if walk_root else ""
                        r_dir = os.path.normpath(os.path.join(os.path.abspath(args.output), sub_dir))
                        os.makedirs(r_dir, exist_ok=True)
                        out_repaired = _allocate_unique_path(r_dir, base_leaf, "_repaired", ext, ext, f, used_rep_keys)
                    elif args.output and multi_diag:
                        o_base, o_ext = os.path.splitext(os.path.abspath(args.output))
                        out_repaired = _allocate_unique_path(
                            os.path.dirname(o_base), f"{os.path.basename(o_base)}_{base_leaf}", "", o_ext or ext, ext, f, used_rep_keys
                        )
                    else:
                        out_repaired = os.path.abspath(args.output) if args.output else f"{base_name}_repaired{ext}"
                    rep_res = apply_targeted_repair(f, res["issues"], out_repaired, ffmpeg_exe=ffmpeg_exe, target_sr=args.sample_rate)
                    res["repaired_file"] = os.path.abspath(out_repaired)
                    res["repair_log"] = rep_res["repair_log"]
                    
                    if args.qc:
                        qc_res = run_qc_comparison(f, out_repaired, res["issues"], ffmpeg_exe=ffmpeg_exe)
                        res["qc_result"] = qc_res

                results.append(res)
                if not args.json:
                    print(f"\n=== 音频全自动声学诊断报告: {os.path.basename(f)} ===")
                    print(f"  文件时长:         {res['duration_seconds']:.2f} s ({res['duration_seconds']/60:.1f} 分钟)")
                    print(f"  检测到问题项:     {res['issues_count']} 处")
                    print(f"  交互式 HTML 报告: {res['saved_html']}")
                    if res.get('saved_audacity'):
                        print(f"  Audacity 标签文件:{res['saved_audacity']}")
                    if res.get('saved_reaper'):
                        print(f"  Reaper 标记 CSV:  {res['saved_reaper']}")
                    print(f"  JSON 详细数据:    {res['saved_json']}")
                    if args.export_clips:
                        print(f"  试听切片导出:     {res.get('exported_clips_count', 0)} 个 (存放在: {res.get('exported_clips_dir')})")
                    if args.repair:
                        print(f"  定向修复交付:     {res.get('repaired_file')} (已执行 {len(res.get('repair_log', []))} 处 Hann 交叉淡化定向修整)")
                        if args.qc:
                            qc_info = res.get("qc_result", {})
                            print(f"  QC 综合判定:      [{qc_info.get('overall_qc')}] (评估了 {qc_info.get('total_evaluated')} 项核心断层)")
                    print("\n  [控制台核心问题清单摘要 (严重/中等)]")
                    sev_order = {"严重": 0, "中等": 1, "轻微": 2}
                    sorted_issues = sorted(res["issues"], key=lambda x: (sev_order.get(x.get("severity", ""), 3), x.get("start_sec", 0.0)))
                    for iss in sorted_issues:
                        sev = iss.get("severity", "未知")
                        if sev in ["严重", "中等"]:
                            st_s = float(iss.get("start_sec", 0.0))
                            ed_s = float(iss.get("end_sec", 0.0))
                            m0, s0 = int(st_s // 60), int(st_s % 60)
                            m1, s1 = int(ed_s // 60), int(ed_s % 60)
                            iss_type = iss.get("type", "未知")
                            iss_desc = iss.get("description", "")
                            iss_conf = iss.get("confidence", "N/A")
                            print(f"    [{sev}] {m0:02d}:{s0:02d}–{m1:02d}:{s1:02d} ({st_s}s~{ed_s}s)  {iss_type:<8}  {iss_desc} (置信度 {iss_conf})")
                    
                    if args.repair and args.qc:
                        print("\n  [定向修复前后指标改善对比 (QC 明细)]")
                        for cmp in res.get("qc_result", {}).get("comparisons", []):
                            t0, t1 = cmp["range"]
                            m0, s0 = int(t0//60), int(t0%60)
                            m1, s1 = int(t1//60), int(t1%60)
                            imp = cmp["improvement"]
                            print(f"    [{cmp['qc_result']}] {m0:02d}:{s0:02d}–{m1:02d}:{s1:02d} {cmp['type']}: 质心提升 +{imp['centroid_gain_hz']}Hz | 高频占比 +{imp['hf_gain_pct']}% | 电平增益 +{imp['rms_gain_db']}dB")

            if args.json:
                print(json.dumps(results if len(results) > 1 else results[0], ensure_ascii=False, indent=2, allow_nan=False))
            sys.exit(0)

        if args.analyze_only:
            ffmpeg_exe = find_binary(FFMPEG_BIN)
            ffprobe_exe = find_binary(FFPROBE_BIN)
            results = []
            for f in file_list:
                info = get_audio_info(f, ffprobe_exe)
                m = measure_loudness(f, ffmpeg_exe, target_i=args.target_lufs or -12.0, target_lra=7.0, target_tp=args.max_true_peak or -1.0)
                
                fd_tmp, tmp_wav = tempfile.mkstemp(suffix=".wav")
                os.close(fd_tmp)
                try:
                    ret_a, _, err_a = run_command([ffmpeg_exe, "-y", "-hide_banner", "-nostats", "-ss", "0", "-t", "60", "-i", safe_ffmpeg_path(f), "-vn", "-c:a", "pcm_f32le", "-ar", "48000", tmp_wav])
                    if ret_a != 0:
                        raise RuntimeError(f"FFmpeg 解码探测失败: {err_a}")
                    d_tmp, sr_tmp = sf.read(tmp_wav, dtype='float32')
                    d_tmp = sanitize_samples(d_tmp)
                    vad = analyze_signal_vad(d_tmp, sr_tmp)
                    is_clip, n_runs, _ = detect_hard_clipping_runs(d_tmp, sr=sr_tmp)
                finally:
                    if os.path.exists(tmp_wav):
                        try: os.remove(tmp_wav)
                        except Exception: pass

                res = {
                    "file": f,
                    "duration_seconds": info["duration"], "sample_rate": info["sample_rate"],
                    "hard_clipping": {"detected": is_clip, "runs_ge_4": n_runs},
                    "signal_analyzer": {
                        "noise_floor_dbfs": vad["noise_floor_db"],
                        "speech_peak_dbfs": vad["speech_peak_db"],
                        "speech_ratio_pct": vad["speech_ratio"],
                        "speaker_f0_hz": vad["pitch_f0_hz"],
                        "vocal_type": vad["vocal_type"]
                    },
                    "metrics": {"integrated_lufs": m["input_i"], "true_peak_dbtp": m["input_tp"]}
                }
                results.append(res)
                if not args.json:
                    print(f"=== Audio Analysis: {os.path.basename(f)} ===")
                    print(f"  Duration:         {res['duration_seconds']:.2f} s")
                    print(f"  Speaker Pitch F0: {vad['pitch_f0_hz']} Hz ({vad['vocal_type']})")
                    print(f"  Hard Clipping:    {'True ('+str(n_runs)+' runs >= 4)' if is_clip else 'Clean'}")
                    print(f"  Overall:          {m['input_i']} LUFS, True Peak: {m['input_tp']} dBTP\n")
            
            if args.json:
                print(json.dumps(results if len(results) > 1 else results[0], ensure_ascii=False, indent=2, allow_nan=False))
            sys.exit(0)

        # 任务分发与零碰撞输出路径规划
        out_arg = args.output
        is_multi = len(file_entries) > 1
        out_is_dir = _is_output_dir_arg(out_arg, is_multi, known_media_exts)
        if out_arg and is_multi and not out_is_dir:
            raise ValueError(f"批量处理 {len(file_entries)} 个文件时，-o 必须为目录路径，不能为单个文件路径: {out_arg}")
        if out_arg and out_is_dir:
            os.makedirs(out_arg, exist_ok=True)

        tasks = []
        used_out_keys: set = set()
        used_rep_keys: set = set()
        input_keys = {os.path.normcase(os.path.realpath(f)) for f in file_list}

        for f, walk_root in file_entries:
            base_name, in_ext = os.path.splitext(os.path.basename(f))
            out_ext = ".mp3" if args.delivery == "podcast_stream" else in_ext

            if out_arg and out_is_dir:
                sub_dir = os.path.relpath(os.path.dirname(f), walk_root) if walk_root else ""
                dest_dir = os.path.normpath(os.path.join(os.path.abspath(out_arg), sub_dir))
                os.makedirs(dest_dir, exist_ok=True)
                target_out = _allocate_unique_path(dest_dir, base_name, "_enhanced_master", out_ext, in_ext, f, used_out_keys)
            elif out_arg:
                target_out = os.path.abspath(out_arg)
                key = os.path.normcase(target_out)
                if key in used_out_keys:
                    raise ValueError(f"检测到重复输出路径冲突: {target_out}")
                used_out_keys.add(key)
            else:
                dest_dir = os.path.dirname(os.path.abspath(f))
                target_out = _allocate_unique_path(dest_dir, base_name, "_enhanced_master", out_ext, in_ext, f, used_out_keys)

            if os.path.normcase(os.path.realpath(target_out)) in input_keys:
                raise ValueError(f"输出路径不能覆盖输入源文件: {target_out}")

            if args.export_repaired:
                rep_dir = os.path.dirname(os.path.abspath(target_out))
                repaired_target = _allocate_unique_path(rep_dir, base_name, "_repaired", in_ext, in_ext, f, used_rep_keys)
                if os.path.normcase(os.path.realpath(repaired_target)) in input_keys:
                    raise ValueError(f"定向修复输出路径不能覆盖输入源文件: {repaired_target}")
            else:
                repaired_target = None

            tasks.append({
                "input_file": f,
                "output_file": target_out,
                "export_repaired_file": repaired_target,
                "master_profile": args.profile,
                "auto_declip": not args.no_declip,
                "auto_declick": not args.no_declick,
                "auto_deplosive": not args.no_deplosive,
                "enable_notch_380": args.notch_380,
                "trim_silence": args.trim_silence,
                "denoise_strength": args.denoise_strength,
                "keep_ambience": args.keep_ambience,
                "vocal_warmth": args.vocal_warmth,
                "speech_clarity": args.speech_clarity,
                "target_lufs": args.target_lufs,
                "max_true_peak": args.max_true_peak,
                "sample_rate": args.sample_rate,
                "delivery_preset": args.delivery,
                "denoise_engine": args.denoise_engine,
                "auto_repair_dropouts": not args.no_auto_repair,
                "issues_list": external_issues,
                "df_atten_lim": args.df_atten_lim,
                "adaptive_eq": args.adaptive_eq
            })

        results: List[Optional[Dict[str, Any]]] = [None] * len(tasks)
        if len(tasks) == 1:
            results[0] = process_audio(**tasks[0])
        else:
            max_workers = min(args.jobs, len(tasks))
            if not args.json:
                print(f"=== 启动工业级批量并发处理 (任务数: {len(tasks)}, 线程隔离 Worker: {max_workers}) ===")
            prev_worker_flag = os.environ.get("_ASM_BATCH_WORKER")
            os.environ["_ASM_BATCH_WORKER"] = "1"
            try:
                with ProcessPoolExecutor(max_workers=max_workers) as executor:
                    future_to_idx = {executor.submit(process_file_worker, t): idx for idx, t in enumerate(tasks)}
                    for future in as_completed(future_to_idx):
                        idx = future_to_idx[future]
                        src = tasks[idx]["input_file"]
                        try:
                            res = future.result()
                            results[idx] = res
                            if not args.json:
                                print(f"  [OK 完成] {os.path.basename(src)} -> {os.path.basename(res['output_file'])} ({res['metrics']['before']['integrated_lufs']} -> {res['metrics']['after']['integrated_lufs']} LUFS, 误差 {res['metrics']['after']['deviation_from_target_lu']} LU, TP: {res['metrics']['after']['true_peak_dbtp']} dBTP)")
                        except Exception as exc:
                            err_res = {"status": "error", "input_file": src, "error_message": str(exc)}
                            results[idx] = err_res
                            if not args.json:
                                print(f"  [X 失败] {os.path.basename(src)}: {exc}", file=sys.stderr)
            finally:
                if prev_worker_flag is None:
                    os.environ.pop("_ASM_BATCH_WORKER", None)
                else:
                    os.environ["_ASM_BATCH_WORKER"] = prev_worker_flag

        final_results = [r for r in results if r is not None]
        has_errors = any(r.get("status") == "error" for r in final_results)

        if args.json:
            print(json.dumps(final_results if len(final_results) > 1 else final_results[0], ensure_ascii=False, indent=2, allow_nan=False))
        else:
            if len(tasks) == 1 and final_results[0]["status"] in {"success", "delivered_with_qc_warnings"}:
                res = final_results[0]
                header_suffix = " (QC 警告交付)" if res["status"] == "delivered_with_qc_warnings" else ""
                print(f"\n=== Audio Studio Master Processing Completed (v7{header_suffix}) ===")
                print(f"  Input:         {res['input_file']}")
                print(f"  Output:        {res['output_file']}")
                if res.get("exported_repaired_file"):
                    print(f"  Repaired File: {res['exported_repaired_file']}")
                print(f"  Duration:      {res['duration_seconds']:.2f}s")
                print(f"  Profile:       {res['master_profile']}")
                gate_rng = res['operations'].get('soft_expander_range', 0.45)
                deess_i = res['operations'].get('deesser_intensity', 0.25)
                codec_lbl = str(res.get('audio_codec', 'audio')).upper()
                print(f"  Pre-DSP:       Hard-Clip: {res['operations']['hard_clipping_detected']} ({res['operations']['clip_runs_count']} runs), Declick: {res['operations']['auto_declick']}, Deplosive: {res['operations']['dynamic_deplosive']} (210Hz)")
                print(f"  Post-DSP Flow: Soft Expander (range {gate_rng}) -> Guarded Adaptive EQ -> Compressor -> Gentle De-esser (i={deess_i}) -> Soft Cutoff (1-pole 16.5kHz)")
                print(f"  Two-Pass Master: Post-DSP Measured {res['signal_analyzer']['post_dsp_measured_lufs']} LUFS -> Linear Gain {res['signal_analyzer']['linear_gain_applied_db']} dB")
                print(f"  Limiter Ceiling: {res['operations']['climiter_ceiling_dbtp']} dBTP (alimiter level=disabled)")
                print("  --- Final Metrics ---")
                print(f"  Integrated:    {res['metrics']['before']['integrated_lufs']:.1f} LUFS -> {res['metrics']['after']['integrated_lufs']:.1f} LUFS (Deviation: {res['metrics']['after']['deviation_from_target_lu']} LU)")
                print(f"  True Peak:     {res['metrics']['before']['true_peak_dbtp']:.2f} dBTP -> {res['metrics']['after']['true_peak_dbtp']:.2f} dBTP")
                print(f"  LRA:           {res['metrics']['before']['loudness_range_lu']:.1f} LU -> {res['metrics']['after']['loudness_range_lu']:.1f} LU")
                if res.get("audio_bitrate_kbps"):
                    print(f"  Audio Bitrate: {res['audio_bitrate_kbps']} kbps ({codec_lbl} 实际编码码率)")
                print(f"  Denoise Engine: {res['operations']['denoise_engine_used']}")
                
                qc = res.get("qc_evaluation", {})
                if qc.get("overall_qc"):
                    overall_tag = "[PASS 全部达标]" if qc.get("overall_qc") == "PASS" else "[WARN 未全达标 - 已交付听审]"
                    print(f"  --- 声学多维 QC 质检: {overall_tag} ---")
                    c_info = qc.get("centroid", {})
                    print(f"  频谱重心变化:  [{c_info.get('status', 'N/A')}] {c_info.get('in_hz', 0)}Hz -> {c_info.get('out_hz', 0)}Hz ({c_info.get('delta_pct', 0):+.1f}%, 门限 >= -15.0%)")
                    sb_info = qc.get("speech_band_1_4k", {})
                    print(f"  1~4kHz 辨识度: [{sb_info.get('status', 'N/A')}] 能量比变化 {sb_info.get('delta_db', 0):+.1f} dB (门限 >= -2.5 dB)")
                    p_info = qc.get("pause_naturalness", {})
                    print(f"  停顿自然度:    [{p_info.get('status', 'N/A')}] 相对衰减 {p_info.get('relative_attenuation_db', p_info.get('attenuation_db', 0)):.1f} dB (底噪 {p_info.get('out_floor_dbfs', 0):.1f} dBFS, 门限 <= 23.5 dB & >= -75 dBFS)")
                    dyn = qc.get("waveform_dynamics", {})
                    if dyn:
                        print(f"  波形动态展宽:  [{dyn.get('status', 'N/A')}] P99-P90 展宽 {dyn.get('spread_p99_p90_db', 0):.1f} dB (健康人声 3~6 dB)")
                        if dyn.get("is_squashed"):
                            print(f"                 -> {dyn.get('note', '')}")

                clip_eval = res.get("clipping_analysis", {})
                if clip_eval.get("is_severe_irreparable"):
                    print("  [提示] 源素材存在不可逆方波化严重削波 (峰均比仅 {:.1f}dB)，建议回到剪辑软件归零增益重新导出以获得最佳音质。".format(clip_eval.get("voiced_crest_factor_db", 0.0)))
            else:
                success_count = sum(1 for r in final_results if r.get("status") in {"success", "delivered_with_qc_warnings"})
                print(f"\n=== 批量处理完成: 成功 {success_count} / {len(tasks)} ===")

        if has_errors:
            sys.exit(1)
    except Exception as exc:
        if args.json:
            print(json.dumps({"status": "error", "error_message": str(exc)}, ensure_ascii=False, indent=2, allow_nan=False))
        else:
            print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
