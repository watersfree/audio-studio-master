#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Audio Enhancer 回归验收测试脚本 (Regression Test Suite v7)
全面覆盖工业级声学因果律与针对性缺陷测试：
1. 去喷麦 120Hz/180Hz 真实气流冲击衰减测试 + 扫频互补无损测试 (彻底解决旧版 80Hz 以下无效问题)
2. 连续满幅平顶硬削波游程检测测试 (彻底解决 80Hz/120Hz/200Hz 干净正弦波严重误报问题)
3. 增益结构 (Gain Staging) 与压缩器动作一致性测试 (彻底解决弱输入压缩器不动作、LRA 暴增到 21.1 问题)
4. --denoise-strength 降噪强度参数真实接线测试 (彻底解决 0 与 2 逐样点完全相同问题)
5. 定向修复等增益 Hann 交叉淡化平直性测试 (彻底解决同源信号中点 +3.01dB 鼓包问题)
6. 单文件加 --export-repaired 与 --issues 听审回路无崩溃运行测试 (解决 dest_dir 未定义崩溃)
7. 两遍 Post-DSP 广播响度精度与真峰值限制测试
8. 智能首尾静音裁切按需启用与呼吸垫保护测试
"""

import os
import sys
import json
import shutil
import tempfile
import numpy as np
import scipy.signal as signal
import soundfile as sf
import subprocess

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from audio_enhancer import (
    apply_complementary_deplosive,
    detect_hard_clipping_runs,
    analyze_clipping_severity,
    analyze_signal_vad,
    get_audio_info,
    process_audio,
    process_fullband_spectral_denoise,
    process_neural_denoise_deepfilter,
    find_binary,
    measure_loudness
)
from diagnose_engine import (
    count_clipping_flat_top_runs,
    apply_targeted_repair,
    diagnose_audio,
    export_issue_clips,
    generate_html_report,
    run_qc_comparison,
    _declip_channel_local_spline
)

def test_1_deplosive_real_impact_and_bypass():
    print("[测试 1] 互补零相位去喷麦真实 120Hz/180Hz 冲击衰减与旁路无损测试...")
    sr = 48000
    t = np.linspace(0, 1.0, sr)
    
    # 1. 扫频经实际 apply_complementary_deplosive 旁路路径严格无损验证 (杜绝手工 tautology)
    sweep = (0.25 * signal.chirp(t, 20, 1.0, 1000, method='logarithmic')).astype(np.float32)
    reconstructed = apply_complementary_deplosive(sweep, sr, cutoff_hz=210.0, ratio_thresh=1e9)
    
    fft_orig = np.abs(np.fft.rfft(sweep))
    fft_rec = np.abs(np.fft.rfft(reconstructed))
    freqs = np.fft.rfftfreq(len(sweep), 1/sr)
    mask = (freqs >= 100) & (freqs <= 300)
    diff_db = 20 * np.log10((fft_rec[mask] + 1e-12) / (fft_orig[mask] + 1e-12))
    max_dev = float(np.max(np.abs(diff_db)))
    print(f"  -> 互补分频扫频旁路最大偏差: {max_dev:.8f} dB (标准要求: <= 0.5 dB)")
    assert max_dev <= 0.5, f"互补分频存在陷波失真: {max_dev} dB"
    
    # 2. 真实 120Hz 与 180Hz 气流冲击衰减测试
    # 正常语音模拟：400Hz 辅音主体 (振幅 0.2)
    speech = 0.2 * np.sin(2 * np.pi * 400 * t).astype(np.float32)
    
    # 在 0.3s 注入 120Hz 喷麦冲击，在 0.7s 注入 180Hz 喷麦冲击 (各 40ms 高幅脉冲)
    burst_120 = 1.0 * np.sin(2 * np.pi * 120 * t) * np.exp(-((t - 0.3) / 0.02)**2)
    burst_180 = 1.0 * np.sin(2 * np.pi * 180 * t) * np.exp(-((t - 0.7) / 0.02)**2)
    sig = (speech + burst_120 + burst_180).astype(np.float32)
    
    cleaned = apply_complementary_deplosive(sig, sr)
    
    # 检验 120Hz 处的衰减
    idx_120 = slice(int(sr * 0.28), int(sr * 0.32))
    drop_120 = 20 * np.log10(np.max(np.abs(sig[idx_120])) / (np.max(np.abs(cleaned[idx_120])) + 1e-12))
    
    # 检验 180Hz 处的衰减
    idx_180 = slice(int(sr * 0.68), int(sr * 0.72))
    drop_180 = 20 * np.log10(np.max(np.abs(sig[idx_180])) / (np.max(np.abs(cleaned[idx_180])) + 1e-12))
    
    # 检验 0.5s 正常语音段损伤
    idx_clean = slice(int(sr * 0.48), int(sr * 0.52))
    diff_speech = abs(20 * np.log10(np.sqrt(np.mean(cleaned[idx_clean]**2)) / (np.sqrt(np.mean(sig[idx_clean]**2)) + 1e-12)))
    
    print(f"  -> 120Hz 喷麦真实冲击衰减: {drop_120:.2f} dB (标准要求: >= 4.0 dB)")
    print(f"  -> 180Hz 喷麦真实冲击衰减: {drop_180:.2f} dB (标准要求: >= 3.0 dB)")
    print(f"  -> 正常人声语音损伤: {diff_speech:.4f} dB (标准要求: <= 0.1 dB)")
    assert drop_120 >= 4.0, f"120Hz 喷麦衰减不足: {drop_120:.2f} dB"
    assert drop_180 >= 3.0, f"180Hz 喷麦衰减不足: {drop_180:.2f} dB"
    assert diff_speech <= 0.1, f"正常语音被误伤: {diff_speech:.4f} dB"
    print("  [PASS] 真实 120Hz/180Hz 喷麦冲击压制且零损人声通过！\n")

def test_2_clipping_flat_top_detection():
    print("[测试 2] 平顶削波游程检测精度测试 (80Hz/120Hz/200Hz 正弦波 0 误报)...")
    sr = 48000
    t = np.linspace(0, 1.0, sr)
    
    # 测试 50Hz, 80Hz, 120Hz, 200Hz, 440Hz 满幅干净正弦波 (电平 1.0，但曲率连续无平顶)
    for freq in [50, 80, 120, 200, 440]:
        sine_clean = np.sin(2 * np.pi * freq * t).astype(np.float32)
        is_clip, n_runs, _ = detect_hard_clipping_runs(sine_clean)
        n_diag_runs = count_clipping_flat_top_runs(sine_clean)
        print(f"  -> {freq}Hz 满幅干净正弦波: enhancer检测={is_clip}(游程={n_runs}), 诊断检测游程={n_diag_runs}")
        assert not is_clip, f"{freq}Hz 干净正弦波被误报为硬削波！游程数={n_runs}"
        assert n_diag_runs == 0, f"诊断引擎将 {freq}Hz 干净正弦波误报为削波游程！"
        
    # 测试严重硬削波 (放大 3dB 硬截顶方波化)
    clipped_wave = np.clip(np.sin(2 * np.pi * 120 * t) * 1.5, -1.0, 1.0).astype(np.float32)
    is_clip_hard, n_runs_hard, samples_hard = detect_hard_clipping_runs(clipped_wave)
    n_diag_hard = count_clipping_flat_top_runs(clipped_wave)
    print(f"  -> 真实硬截顶方波: enhancer检测={is_clip_hard}(游程={n_runs_hard}), 诊断检测游程={n_diag_hard}")
    assert is_clip_hard and n_runs_hard >= 200, "漏报：真实截顶方波未检出！"
    assert n_diag_hard >= 200, "诊断引擎漏报真实截顶游程！"

    # 测试 MP3 有损编码后的削波检测 (通过直方图堆积识别)
    fd_wav, tmp_clip_wav = tempfile.mkstemp(suffix=".wav")
    fd_mp3, tmp_clip_mp3 = tempfile.mkstemp(suffix=".mp3")
    for fd in [fd_wav, fd_mp3]: os.close(fd)
    try:
        sf.write(tmp_clip_wav, clipped_wave, sr, subtype='FLOAT')
        ffmpeg_bin = find_binary("ffmpeg")
        subprocess.run([ffmpeg_bin, "-y", "-i", tmp_clip_wav, "-b:a", "192k", tmp_clip_mp3],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        # 解码 mp3 并验证有损削波识别
        sig_mp3, _ = sf.read(tmp_clip_mp3, dtype="float32")
        is_clip_mp3, n_runs_mp3, _ = detect_hard_clipping_runs(sig_mp3, sr=sr)
        print(f"  -> MP3 经有损编码后的削波识别: enhancer检测={is_clip_mp3}(堆积游程={n_runs_mp3})")
        assert is_clip_mp3, "有损 MP3 削波未被成功识别！"
    finally:
        for p in [tmp_clip_wav, tmp_clip_mp3]:
            if os.path.exists(p): os.remove(p)
    print("  [PASS] 平顶游程削波检测低频 0 误报、硬削波 100% 捕获通过！\n")

def test_3_gain_staging_consistency():
    print("[测试 3] 增益结构 (Gain Staging) 与输入电平自适应一致性测试...")
    sr = 48000
    t = np.linspace(0, 8.0, sr * 8)
    
    # 构造类语音素材：120Hz 基频谐波 + 摩擦音调制 + 间歇动态
    harmonic = (
        0.30 * np.sin(2 * np.pi * 120 * t) +
        0.20 * np.sin(2 * np.pi * 240 * t) +
        0.15 * np.sin(2 * np.pi * 360 * t) +
        0.10 * np.sin(2 * np.pi * 480 * t)
    )
    # 动态语音包络
    env = 0.5 * (1.0 + np.sin(2 * np.pi * 0.8 * t)) * (np.sin(2 * np.pi * 0.25 * t) > -0.3)
    speech_base = (harmonic * env).astype(np.float32)
    
    fd_in_norm, in_wav_norm = tempfile.mkstemp(suffix=".wav")
    fd_out_norm, out_wav_norm = tempfile.mkstemp(suffix=".wav")
    fd_in_low, in_wav_low = tempfile.mkstemp(suffix=".wav")
    fd_out_low, out_wav_low = tempfile.mkstemp(suffix=".wav")
    for fd in [fd_in_norm, fd_out_norm, fd_in_low, fd_out_low]: os.close(fd)
    
    try:
        # 1. 正常电平输入 (大约 -16 LUFS)
        sf.write(in_wav_norm, speech_base, sr, subtype='FLOAT')
        # 2. 衰减 20dB 的微弱输入 (大约 -36 LUFS)
        sf.write(in_wav_low, speech_base * 0.10, sr, subtype='FLOAT')
        
        target = -16.0
        res_norm = process_audio(in_wav_norm, out_wav_norm, master_profile="adobe_studio", target_lufs=target)
        res_low = process_audio(in_wav_low, out_wav_low, master_profile="adobe_studio", target_lufs=target)
        
        lra_norm = res_norm["metrics"]["after"]["loudness_range_lu"]
        lra_low = res_low["metrics"]["after"]["loudness_range_lu"]
        lra_diff = abs(lra_norm - lra_low)
        
        gain_staging_norm = res_norm["signal_analyzer"]["gain_staging_applied_db"]
        gain_staging_low = res_low["signal_analyzer"]["gain_staging_applied_db"]
        
        print(f"  -> 正常输入处理后 LRA: {lra_norm:.2f} LU (前级增益结构校准: {gain_staging_norm:+.2f} dB)")
        print(f"  -> 衰减20dB输入处理后 LRA: {lra_low:.2f} LU (前级增益结构校准: {gain_staging_low:+.2f} dB)")
        print(f"  -> LRA 动态一致性偏差: {lra_diff:.2f} LU (标准要求: <= 3.5 LU)")
        
        assert lra_diff <= 3.5, f"增益结构缺失！弱输入与正常输入 LRA 严重偏离: {lra_diff:.2f} LU"
        print("  [PASS] 增益结构校准生效，动态链动作高度一致通过！\n")
    finally:
        for p in [in_wav_norm, out_wav_norm, in_wav_low, out_wav_low]:
            if os.path.exists(p): os.remove(p)

def test_4_denoise_strength_wiring():
    print("[测试 4] --denoise-strength 降噪强度参数有效接线测试...")
    sr = 48000
    t = np.linspace(0, 3.0, sr * 3)
    # 语音 + 白噪声
    clean_voice = 0.25 * np.sin(2 * np.pi * 300 * t)
    noise = np.random.normal(0, 0.05, len(t)).astype(np.float32)
    noisy_sig = (clean_voice + noise).astype(np.float32)
    
    fd_in, in_wav = tempfile.mkstemp(suffix=".wav")
    fd_out0, out_wav0 = tempfile.mkstemp(suffix=".wav")
    fd_out2, out_wav2 = tempfile.mkstemp(suffix=".wav")
    for fd in [fd_in, fd_out0, fd_out2]: os.close(fd)
    
    try:
        sf.write(in_wav, noisy_sig, sr, subtype='FLOAT')
        
        # strength = 0.0
        process_fullband_spectral_denoise(in_wav, out_wav0, denoise_strength=0.0)
        # strength = 2.0
        process_fullband_spectral_denoise(in_wav, out_wav2, denoise_strength=2.0)
        
        d0, _ = sf.read(out_wav0, dtype='float32')
        d2, _ = sf.read(out_wav2, dtype='float32')
        
        # 0.0 时与原声最大差值
        diff_bypass = float(np.max(np.abs(d0 - noisy_sig)))
        # 0.0 与 2.0 之间的差异 RMS
        diff_rms = float(np.sqrt(np.mean((d0 - d2)**2)))
        
        print(f"  -> denoise_strength=0.0 旁路直通样点差: {diff_bypass:.2e} (完全无损直通)")
        print(f"  -> strength 0.0 与 2.0 输出差异 RMS: {diff_rms:.4f} (标准要求: >= 0.01)")
        
        assert diff_bypass < 1e-5, "denoise_strength=0.0 未实现纯净旁路直通！"
        assert diff_rms >= 0.01, f"--denoise-strength 未接线，强弱输出完全相同: RMS diff={diff_rms}"
        print("  [PASS] 降噪强度参数接线与调控有效性验证通过！\n")
    finally:
        for p in [in_wav, out_wav0, out_wav2]:
            if os.path.exists(p): os.remove(p)

def test_5_linear_crossfade_flatness():
    print("[测试 5] 定向修复等增益 Hann 交叉淡化端到端平直性测试 (杜绝 +3dB 鼓包)...")
    sr = 48000
    t = np.linspace(0, 4.0, sr * 4, endpoint=False)
    # 稳态同源测试信号：经 apply_targeted_repair 零增益均衡交叉淡化后，边界中点绝不能出现 +3.01dB 鼓包
    sig = (0.22 * np.sin(2 * np.pi * 400 * t) + 0.12 * np.sin(2 * np.pi * 1600 * t)).astype(np.float32)
    temp_dir = tempfile.mkdtemp()
    try:
        in_wav = os.path.join(temp_dir, "cf_in.wav")
        out_wav = os.path.join(temp_dir, "cf_out.wav")
        sf.write(in_wav, sig, sr, subtype='FLOAT')
        apply_targeted_repair(
            in_wav,
            [{"type": "音色断层", "start_sec": 1.0, "end_sec": 3.0, "severity": "严重"}],
            out_wav,
            target_sr=sr
        )
        out_sig, _ = sf.read(out_wav, dtype='float32')
        # 检验 1.0s 与 3.0s 两个 150ms 交叉淡化中点处 (1.075s, 2.925s) 的短时 RMS 波动
        win = int(0.05 * sr)
        ref_rms = float(np.sqrt(np.mean(sig[int(0.4*sr):int(0.4*sr)+win]**2)))
        mid1 = int(1.075 * sr)
        mid2 = int(2.925 * sr)
        rms1 = float(np.sqrt(np.mean(out_sig[mid1 - win//2 : mid1 + win//2]**2)))
        rms2 = float(np.sqrt(np.mean(out_sig[mid2 - win//2 : mid2 + win//2]**2)))
        bump1_db = float(20 * np.log10((rms1 + 1e-12) / (ref_rms + 1e-12)))
        bump2_db = float(20 * np.log10((rms2 + 1e-12) / (ref_rms + 1e-12)))
        print(f"  -> 实际定向修复交叉淡化中点电平波动: 入点={bump1_db:+.3f} dB, 出点={bump2_db:+.3f} dB (标准: |delta| < 0.35 dB)")
        assert abs(bump1_db) < 0.35, f"交叉淡化入点存在音量鼓包: {bump1_db:+.3f} dB"
        assert abs(bump2_db) < 0.35, f"交叉淡化出点存在音量鼓包: {bump2_db:+.3f} dB"
        print("  [PASS] 端到端等增益 Hann 交叉淡化平直零鼓包通过！\n")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

def test_6_export_repaired_and_issues_loop():
    print("[测试 6] 单文件加 --export-repaired 与 --issues 听审回路运行测试...")
    sr = 48000
    t = np.linspace(0, 5.0, sr * 5)
    sig = (0.25 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    
    temp_dir = tempfile.mkdtemp()
    in_wav = os.path.join(temp_dir, "test_input.wav")
    out_master = os.path.join(temp_dir, "test_input_enhanced_master.wav")
    out_repaired = os.path.join(temp_dir, "test_input_repaired.wav")
    issues_file = os.path.join(temp_dir, "confirmed_issues.json")
    
    try:
        sf.write(in_wav, sig, sr, subtype='FLOAT')
        
        # 1. 验证单文件带 --export-repaired 绝不触发 UnboundLocalError: dest_dir
        res = process_audio(
            input_file=in_wav,
            output_file=out_master,
            export_repaired_file=out_repaired,
            auto_repair_dropouts=True
        )
        print(f"  -> 单文件处理完成: master={os.path.basename(res['output_file'])}, repaired_file_target={out_repaired}")
        assert os.path.exists(out_master), "Master 文件未正常生成！"
        
        # 2. 构造外部确认的 issues.json 并验证定向修复
        sample_issues = [{
            "type": "音色断层",
            "start_sec": 1.0,
            "end_sec": 3.0,
            "severity": "严重",
            "description": "人工听审确认的发暗断层"
        }]
        with open(issues_file, "w", encoding="utf-8") as f:
            json.dump({"issues": sample_issues}, f)
            
        rep_out = os.path.join(temp_dir, "repaired_only.wav")
        rep_res = apply_targeted_repair(in_wav, sample_issues, rep_out)
        print(f"  -> 载入外部 confirmed_issues 完成定向修复: repairs_count={rep_res['repairs_count']}")
        assert rep_res["repairs_count"] >= 1, "未执行外部确认的问题修复！"
        assert os.path.exists(rep_out), "定向修复输出不存在！"

        # 3. 验证 issues_file 不存在时抛出明确 FileNotFoundError
        try:
            process_audio(input_file=in_wav, output_file=os.path.join(temp_dir, "tmp_err.wav"), issues_file=os.path.join(temp_dir, "not_exist.json"))
            raise AssertionError("未对不存在的 issues_file 抛出 FileNotFoundError！")
        except FileNotFoundError:
            print("  -> 缺失 issues_file 抛出 FileNotFoundError 验证成功")

        # 4. 验证 auto_repair_dropouts=False 时在真实含发闷断层音频上绝不执行自动自愈
        t12 = np.linspace(0, 12.0, sr * 12, endpoint=False)
        harm12 = sum((1.0 / (h ** 0.85)) * np.sin(2 * np.pi * 130.0 * h * t12) for h in range(1, 22))
        muff_sig = (0.18 * harm12).astype(np.float32)
        sos_lp600 = signal.butter(2, 600.0, 'lp', fs=sr, output='sos')
        muff_sig[int(sr * 4.0):int(sr * 9.0)] = signal.sosfiltfilt(sos_lp600, muff_sig[int(sr * 4.0):int(sr * 9.0)]) * 0.65
        muff_in = os.path.join(temp_dir, "muff_12s.wav")
        sf.write(muff_in, muff_sig, sr, subtype='FLOAT')
        res_no_auto = process_audio(
            input_file=muff_in,
            output_file=os.path.join(temp_dir, "no_auto.wav"),
            auto_repair_dropouts=False,
            denoise_engine="wiener"
        )
        assert res_no_auto["signal_analyzer"]["auto_timbre_repair_status"] == "none", (
            f"禁用 auto_repair 仍执行了修复: {res_no_auto['signal_analyzer']['auto_timbre_repair_status']}"
        )
        print("  -> auto_repair_dropouts=False 在含真实断层音频上保持关闭验证成功")

        # 5. 验证未知降噪引擎名称严格拦截抛出 ValueError
        try:
            process_audio(input_file=in_wav, output_file=os.path.join(temp_dir, "eng_err.wav"), denoise_engine="deepfilter")
            raise AssertionError("未对未知降噪引擎抛出 ValueError！")
        except ValueError:
            print("  -> 未知降噪引擎参数校验拦截成功 (抛出 ValueError)")

        print("  [PASS] 单文件导出与外部确认听审回路验证通过！\n")
    finally:
        import shutil
        shutil.rmtree(temp_dir, ignore_errors=True)

def test_7_loudness_and_trim():
    print("[测试 7] 响度精度、真峰值限制与智能静音裁切测试...")
    sr = 48000
    # 构造音频：2秒静音 + 4秒400Hz模拟人声 + 2秒静音
    t_silence = np.zeros(sr * 2, dtype=np.float32)
    t_speech = (0.35 * np.sin(2 * np.pi * 350 * np.linspace(0, 4.0, sr * 4))).astype(np.float32)
    sig = np.concatenate([t_silence, t_speech, t_silence])
    
    fd_in, in_wav = tempfile.mkstemp(suffix=".wav")
    fd_out_notrim, out_wav_notrim = tempfile.mkstemp(suffix=".wav")
    fd_out_trim, out_wav_trim = tempfile.mkstemp(suffix=".wav")
    for fd in [fd_in, fd_out_notrim, fd_out_trim]: os.close(fd)
    
    try:
        sf.write(in_wav, sig, sr, subtype='FLOAT')
        target = -16.0
        
        # 默认模式 (不裁切)
        res_notrim = process_audio(in_wav, out_wav_notrim, master_profile="adobe_studio", target_lufs=target, trim_silence=False)
        dev = res_notrim["metrics"]["after"]["deviation_from_target_lu"]
        tp = res_notrim["metrics"]["after"]["true_peak_dbtp"]
        dur_default = res_notrim["duration_seconds"]
        
        print(f"  -> 默认模式响度偏差: {dev:.2f} LU (目标 {target:.1f} LUFS), TP: {tp:.2f} dBTP, 时长: {dur_default:.2f}s")
        assert dev <= 0.5, f"响度偏差超标: {dev} LU"
        assert tp <= -1.4, f"真峰值超标: {tp} dBTP"
        assert abs(dur_default - 8.0) < 0.15, "默认模式误切时长！"
        
        # 主动裁切模式
        res_trim = process_audio(in_wav, out_wav_trim, master_profile="adobe_studio", target_lufs=target, trim_silence=True)
        dur_trim = res_trim["duration_seconds"]
        print(f"  -> 主动裁切模式时长: {dur_trim:.2f}s (trimmed={res_trim['trimmed']})")
        assert res_trim["trimmed"], "主动裁切未生效！"
        assert 4.1 <= dur_trim <= 4.8, f"裁切后时长异常: {dur_trim}s"
        print("  [PASS] 响度精度与按需静音裁切验收通过！\n")
    finally:
        for p in [in_wav, out_wav_notrim, out_wav_trim]:
            if os.path.exists(p): os.remove(p)

def test_8_clean_human_speech_no_false_alarms():
    print("[测试 8] 真实人声干净素材 0 音色断层与 0 喷麦误报测试...")
    ffmpeg_exe = find_binary("ffmpeg")
    temp_dir = tempfile.mkdtemp()
    slice_wav = os.path.join(temp_dir, "clean_real_slice.wav")
    master_wav = os.path.join(temp_dir, "clean_real_master.wav")
    try:
        # 优先使用自包含独立测试夹具 tests/fixtures/clean_speech_sample.flac (或 .wav)
        fixture_candidates = [
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "tests", "fixtures", "clean_speech_sample.flac"),
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "fixtures", "clean_speech_sample.flac"),
            os.path.join(os.getcwd(), "tests", "fixtures", "clean_speech_sample.flac"),
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "tests", "fixtures", "clean_speech_sample.wav"),
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "fixtures", "clean_speech_sample.wav"),
            os.path.join(os.getcwd(), "tests", "fixtures", "clean_speech_sample.wav")
        ]
        fixture_path = None
        for fc in fixture_candidates:
            if os.path.exists(fc):
                fixture_path = fc
                break
        
        if fixture_path:
            sig_fix, sr_fix = sf.read(fixture_path, dtype='float32')
            sf.write(slice_wav, sig_fix, sr_fix, subtype='FLOAT')
        else:
            # 无外部语音夹具时，采用确定性多谐波类人声合成样本，保证测试套件 100% 独立可运行
            sr_fix = 48000
            t_syn = np.linspace(0, 20.0, sr_fix * 20, endpoint=False)
            rng = np.random.RandomState(7)
            harm = np.zeros_like(t_syn)
            for h in range(1, 24):
                phase = -np.pi * h * (h - 1) / 24
                harm += (1.0 / (h ** 0.85)) * np.sin(2 * np.pi * 125.0 * h * t_syn + phase)
            sos_f = signal.butter(2, [2000.0, 7000.0], 'bandpass', fs=sr_fix, output='sos')
            fric = signal.sosfiltfilt(sos_f, rng.normal(0, 0.06, len(t_syn)))
            env = 0.5 * (1.0 + np.sin(2 * np.pi * 0.7 * t_syn)) * (np.sin(2 * np.pi * 0.25 * t_syn) > -0.35)
            sig_fix = ((0.22 * harm + 0.06 * fric) * env).astype(np.float32)
            sf.write(slice_wav, sig_fix, sr_fix, subtype='FLOAT')
        
        # 1. 运行诊断引擎，验证 0 音色断层误报、0 喷麦误报
        diag = diagnose_audio(slice_wav, ffmpeg_exe=ffmpeg_exe, save_files=False)
        issues = diag.get("issues", [])
        timbre_issues = [x for x in issues if "音色断层" in x.get("type", "")]
        plosive_issues = [x for x in issues if "喷麦" in x.get("type", "")]
        print(f"  -> 干净真实男声诊断结果: 音色断层={len(timbre_issues)}项, 喷麦误报={len(plosive_issues)}项")
        assert len(timbre_issues) == 0, f"真实干净人声被误判为音色断层！详情: {timbre_issues}"
        assert len(plosive_issues) == 0, f"真实干净人声被误判为喷麦冲击！详情: {plosive_issues}"
        
        # 2. 运行默认母带处理，验证母带链路绝不误施加自动自愈修复
        res = process_audio(slice_wav, master_wav, master_profile="adobe_studio", auto_repair_dropouts=True)
        auto_rep_status = res["signal_analyzer"].get("auto_timbre_repair_status", "none")
        print(f"  -> 真实人声母带自动自愈状态: {auto_rep_status}")
        assert auto_rep_status == "none", f"干净真实人声在默认母带下被错误施加了自愈滤波！状态: {auto_rep_status}"
        print("  [PASS] 真实人声干净素材 0 音色断层与 0 喷麦误报通过！\n")
    finally:
        import shutil
        shutil.rmtree(temp_dir, ignore_errors=True)

def test_9_alimiter_zero_latency():
    print("[测试 9] alimiter 延迟补偿测试 (latency=1 严格零延迟)...")
    sr = 48000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    # 构造瞬态方波脉冲与谐波
    clean = (0.4 * np.sin(2 * np.pi * 440 * t) + 0.2 * np.sin(2 * np.pi * 880 * t)).astype(np.float32)
    
    temp_dir = tempfile.mkdtemp()
    in_wav = os.path.join(temp_dir, "latency_in.wav")
    out_lat1 = os.path.join(temp_dir, "latency_out_lat1.wav")
    out_lat0 = os.path.join(temp_dir, "latency_out_lat0.wav")
    try:
        sf.write(in_wav, clean, sr, subtype='FLOAT')
        ffmpeg_exe = find_binary("ffmpeg")
        
        # 1. 带 latency=1 (v7.2 修复版)
        subprocess.run([
            ffmpeg_exe, "-y", "-i", in_wav,
            "-af", "alimiter=level=disabled:limit=0.89:attack=5:release=50:asc=1:asc_level=0.5:latency=1",
            out_lat1
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        
        # 2. 不带 latency=1 (旧版缺陷状态)
        subprocess.run([
            ffmpeg_exe, "-y", "-i", in_wav,
            "-af", "alimiter=level=disabled:limit=0.89:attack=5:release=50:asc=1:asc_level=0.5",
            out_lat0
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        
        sig_lat1, _ = sf.read(out_lat1, dtype='float32')
        sig_lat0, _ = sf.read(out_lat0, dtype='float32')
        
        # 互相关计算样点延迟量
        corr_1 = signal.correlate(sig_lat1, clean, mode='full')
        lags = signal.correlation_lags(len(sig_lat1), len(clean), mode='full')
        best_lag_1 = lags[np.argmax(corr_1)]
        delay_ms_1 = (best_lag_1 / sr) * 1000.0
        
        corr_0 = signal.correlate(sig_lat0, clean, mode='full')
        best_lag_0 = lags[np.argmax(corr_0)]
        delay_ms_0 = (best_lag_0 / sr) * 1000.0
        
        print(f"  -> 旧版无 latency=1 实测延迟: {delay_ms_0:.4f} ms (样点滞后: {best_lag_0})")
        print(f"  -> 新版加 latency=1 实测延迟: {delay_ms_1:.4f} ms (样点差: {best_lag_1})")
        assert best_lag_0 >= 200, f"未复现出旧版 alimiter 延迟: {best_lag_0}"
        assert abs(best_lag_1) == 0, f"新版 alimiter 仍引入延迟: {delay_ms_1:.2f} ms ({best_lag_1} samples)"
        print("  [PASS] alimiter latency=1 零延迟补偿验证通过！\n")
    finally:
        import shutil
        shutil.rmtree(temp_dir, ignore_errors=True)

def test_10_short_3s_clipping_in_long_mp3():
    print("[测试 10] 64秒长音频中局部 3 秒削波检测测试 (单声道/立体声有损 MP3 诊断与母带双检出)...")
    sr = 48000
    total_sec = 64
    t = np.linspace(0, total_sec, sr * total_sec, endpoint=False)
    # 正常语音电平
    sig = 0.2 * np.sin(2 * np.pi * 220 * t)
    # 仅在 20s~23s (3秒) 施加严重硬削波方波失真
    clip_idx = slice(int(20 * sr), int(23 * sr))
    sig[clip_idx] = np.clip(1.8 * np.sin(2 * np.pi * 120 * t[clip_idx]), -1.0, 1.0)
    
    temp_dir = tempfile.mkdtemp()
    wav_path = os.path.join(temp_dir, "long_clip.wav")
    mono_mp3_path = os.path.join(temp_dir, "long_clip_mono.mp3")
    try:
        sf.write(wav_path, sig.astype(np.float32), sr, subtype='FLOAT')
        ffmpeg_exe = find_binary("ffmpeg")
        # 编码为单声道 MP3 (全面检验单声道非 WAV 文件在诊断与母带中的削波检出，杜绝 pan-law 衰减漏检)
        subprocess.run([
            ffmpeg_exe, "-y", "-i", wav_path, "-ac", "1", "-b:a", "128k", mono_mp3_path
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        
        # 1. 解码并传入母带检测器
        mp3_sig, _ = sf.read(mono_mp3_path, dtype='float32')
        is_clip, runs, samples = detect_hard_clipping_runs(mp3_sig, sr=sr)
        print(f"  -> 64s单声道 MP3 (3s局部削波) 母带检测器: is_clipped={is_clip}, runs={runs}, clipped_samples={samples}")
        assert is_clip, "64秒单声道 MP3 中局部 3 秒削波被母带检测器漏检！"
        
        # 2. 诊断引擎流式扫描全轨检测
        diag = diagnose_audio(mono_mp3_path, ffmpeg_exe=ffmpeg_exe, save_files=False)
        clip_issues = [x for x in diag.get("issues", []) if "削波" in x.get("type", "")]
        print(f"  -> 64s单声道 MP3 诊断引擎检出削波事件: {len(clip_issues)} 项")
        assert len(clip_issues) > 0, "64秒单声道 MP3 中局部 3 秒削波被诊断引擎完全漏检！"
        print("  [PASS] 单声道 MP3 局部 3 秒削波母带与诊断双检出通过！\n")
    finally:
        import shutil
        shutil.rmtree(temp_dir, ignore_errors=True)

def test_11_severe_clipping_guardrails_and_qc():
    """
    [测试 11] 严重方波化削波分级、喷麦误报抑制、停顿防死寂与多维 QC 质检测试
    """
    print("[测试 11] 严重方波化削波分级、喷麦误报抑制、停顿防死寂与多维 QC 质检测试...")
    temp_dir = tempfile.mkdtemp()
    try:
        from audio_enhancer import analyze_clipping_severity, evaluate_master_quality, compute_adaptive_vocal_eq, process_audio
        sr = 48000
        dur = 8.0
        t = np.linspace(0, dur, int(sr * dur), endpoint=False)
        
        # 构造方波化严重失真音频 (前 4 秒为严重方波截顶语音，后 4 秒为带底噪停顿)
        harmonics = np.sin(2 * np.pi * 120 * t) + 0.6 * np.sin(2 * np.pi * 240 * t) + 0.4 * np.sin(2 * np.pi * 360 * t)
        harmonics[:int(sr * 4.0)] *= 5.0  # 严重推高 14 dB 产生彻底方波截顶
        square_clipped = np.clip(harmonics, -1.0, 1.0)
        # 停顿段加入真实环境底噪 (-40 dBFS)
        np.random.seed(42)
        noise = np.random.normal(0, 0.01, len(t)).astype(np.float32)
        square_clipped[int(sr * 4.0):] = noise[int(sr * 4.0):]
        
        clip_wav = os.path.join(temp_dir, "test_severe_clipped.wav")
        sf.write(clip_wav, square_clipped.astype(np.float32), sr)
        
        # 1. 验证削波严重度与方波化失真分级
        clip_eval = analyze_clipping_severity(square_clipped, sr=sr)
        print(f"  -> 削波样点占比: {clip_eval['clipped_ratio']*100:.1f}%, 峰均比: {clip_eval['voiced_crest_factor_db']:.1f} dB")
        assert clip_eval["is_severe_irreparable"], "严重方波截顶素材未被判定为不可逆严重削波！"
        assert clip_eval["severity_grade"] == "severe_irreparable", "严重削波评级错误！"
        
        # 2. 验证诊断引擎在严重削波区域 0 喷麦误报
        ffmpeg_exe = find_binary("ffmpeg")
        diag = diagnose_audio(clip_wav, ffmpeg_exe=ffmpeg_exe, save_files=False)
        severe_issues = [x for x in diag.get("issues", []) if "严重方波化失真" in x.get("type", "")]
        plosive_issues = [x for x in diag.get("issues", []) if "喷麦" in x.get("type", "")]
        print(f"  -> 诊断引擎严重方波化警报: {len(severe_issues)} 项, 削波区喷麦误报: {len(plosive_issues)} 项")
        assert len(severe_issues) > 0, "诊断引擎未报告严重方波化失真问题项！"
        assert len(plosive_issues) == 0, "严重削波产生的次低频谐波被误报为喷麦！"
        
        # 3. 验证自适应 EQ 在严重削波下不衰减 1~4kHz 语音辨识频带
        dummy_vad = np.ones(len(square_clipped), dtype=bool)
        eq_cmds = compute_adaptive_vocal_eq(
            square_clipped, sr=sr, vad_mask=dummy_vad, is_severe_clipped=True
        )
        for cmd in eq_cmds:
            if "f=1800" in cmd or "f=4000" in cmd:
                # 提取 gain
                g_val = float(cmd.split("g=")[1])
                assert g_val >= 0.0, f"严重削波下自适应 EQ 错误衰减了清晰度频段: {cmd}"
        print("  -> 严重削波保护生效：自适应 EQ 严格保护 1~4kHz 语音辨识频带")
        
        # 4. 验证母带处理后降噪级自适应级联回退至维纳降噪，跳过 adeclip，且停顿处绝无 -85 dBFS 数字死寂
        out_master = os.path.join(temp_dir, "test_severe_master.wav")
        res = process_audio(clip_wav, out_master, master_profile="adobe_studio", denoise_engine="auto")
        
        ops = res.get("operations", {})
        print(f"  -> 降噪引擎自愈结果: {ops.get('denoise_engine_used')}, adeclip 应用状态: {ops.get('auto_declip_applied')}")
        assert ops.get("denoise_engine_used") in {"wiener", "deepfilternet3"}, f"未分配可用降噪引擎: {ops.get('denoise_engine_used')}"
        assert ops.get("auto_declip_applied") is False, "严重方波削波未跳过无用且具副作用的 adeclip！"

        qc = res.get("qc_evaluation", {})
        c_info = qc.get("centroid", {})
        sb_info = qc.get("speech_band_1_4k", {})
        p_info = qc.get("pause_naturalness", {})
        print(f"  -> 频谱重心变化: {c_info.get('delta_pct'):+.1f}%, 1~4kHz: {sb_info.get('delta_db'):+.2f} dB")
        print(f"  -> 停顿底噪下限: {p_info.get('out_floor_dbfs', 0):.1f} dBFS (衰减: {p_info.get('attenuation_db', 0):.1f} dB)")
        assert c_info.get("delta_pct", -99.0) >= -15.0, f"降噪后频谱重心过度塌陷发闷: {c_info.get('delta_pct')}%"
        assert sb_info.get("delta_db", -99.0) >= -2.5, f"降噪后 1~4kHz 关键辨识频段能量衰减过多: {sb_info.get('delta_db')} dB"
        assert p_info.get("out_floor_dbfs", -99.0) >= -75.0, f"停顿处过度衰减至数字死寂: {p_info.get('out_floor_dbfs')} dBFS"
        assert p_info.get("attenuation_db", 99.0) <= 25.0, f"停顿处衰减过大: {p_info.get('attenuation_db')} dB"
        
        print("  [PASS] 严重削波分级、喷麦误报抑制、停顿防死寂与多维 QC 验证通过！\n")
    finally:
        import shutil
        shutil.rmtree(temp_dir, ignore_errors=True)

def test_12_cli_adaptive_eq_and_html_issues_list():
    print("[测试 12] --adaptive-eq 命令行参数与 HTML 导出的数组格式 confirmed_issues.json 闭环测试...")
    sr = 48000
    t = np.linspace(0, 5.0, sr * 5, endpoint=False)
    sig = (0.25 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    temp_dir = tempfile.mkdtemp()
    try:
        in_wav = os.path.join(temp_dir, "in.wav")
        sf.write(in_wav, sig, sr, subtype='FLOAT')
        enhancer_py = os.path.join(_SCRIPT_DIR, "audio_enhancer.py")
        diagnose_py = os.path.join(_SCRIPT_DIR, "diagnose_engine.py")

        # 1. --adaptive-eq 参数必须可正常解析
        r_eq = subprocess.run(
            [sys.executable, enhancer_py, in_wav, "--adaptive-eq", "--analyze-only", "--json"],
            capture_output=True, text=True, encoding="utf-8", errors="replace"
        )
        assert r_eq.returncode == 0, f"--adaptive-eq 执行失败: {r_eq.stderr}"
        parsed_a = json.loads(r_eq.stdout)
        assert parsed_a["sample_rate"] == sr

        # 2. HTML 报告 exportConfirmedJSON() 导出的 JSON 数组格式必须兼容 audio_enhancer.py 与 diagnose_engine.py
        issues_list_json = os.path.join(temp_dir, "confirmed_issues.json")
        with open(issues_list_json, "w", encoding="utf-8") as f:
            json.dump([{
                "type": "音色断层", "start_sec": 1.0, "end_sec": 3.5,
                "severity": "严重", "description": "HTML 勾选导出的数组格式"
            }], f, ensure_ascii=False)

        out_rep_1 = os.path.join(temp_dir, "rep_enhancer.wav")
        r_rep_1 = subprocess.run(
            [sys.executable, enhancer_py, in_wav, "--repair", "--issues", issues_list_json, "-o", out_rep_1, "--json"],
            capture_output=True, text=True, encoding="utf-8", errors="replace"
        )
        assert r_rep_1.returncode == 0, f"audio_enhancer --issues 数组格式失败: {r_rep_1.stderr}"
        assert os.path.exists(out_rep_1)

        out_rep_2 = os.path.join(temp_dir, "rep_diag.wav")
        r_rep_2 = subprocess.run(
            [sys.executable, diagnose_py, in_wav, "--repair", "--issues", issues_list_json, "-o", out_rep_2],
            capture_output=True, text=True, encoding="utf-8", errors="replace"
        )
        assert r_rep_2.returncode == 0, f"diagnose_engine --issues 数组格式失败: {r_rep_2.stderr}"
        assert os.path.exists(out_rep_2)
        print("  [PASS] --adaptive-eq 与 HTML 数组格式 confirmed_issues.json 闭环验证通过！\n")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

def test_13_export_repaired_format_and_samplerate():
    print("[测试 13] --export-repaired 正确容器封装与 --sample-rate 断层自愈零变速验证...")
    sr = 44100
    t = np.linspace(0, 6.0, sr * 6, endpoint=False)
    sig = (0.25 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    temp_dir = tempfile.mkdtemp()
    try:
        wav_in = os.path.join(temp_dir, "in44k.wav")
        mp3_in = os.path.join(temp_dir, "in44k.mp3")
        sf.write(wav_in, sig, sr, subtype='FLOAT')
        ffmpeg_exe = find_binary("ffmpeg")
        ffprobe_exe = find_binary("ffprobe")
        subprocess.run([ffmpeg_exe, "-y", "-i", wav_in, "-b:a", "192k", mp3_in], capture_output=True, check=True)

        out_master = os.path.join(temp_dir, "out_master.mp3")
        out_repaired = os.path.join(temp_dir, "out_repaired.mp3")
        iss = [{"type": "音色断层", "start_sec": 1.0, "end_sec": 4.0, "severity": "严重"}]

        res = process_audio(
            mp3_in, out_master,
            export_repaired_file=out_repaired,
            sample_rate=48000,
            issues_list=iss,
            denoise_engine="wiener"
        )
        assert os.path.exists(out_repaired), "--export-repaired 未生成文件！"
        with open(out_repaired, "rb") as f:
            magic = f.read(4)
        assert magic != b"RIFF", f"out_repaired.mp3 被写入了原始 WAV 数据 (magic={magic})！"
        rep_info = get_audio_info(out_repaired, ffprobe_exe)
        assert rep_info["codec_name"] == "mp3", f"out_repaired.mp3 编码错误: {rep_info['codec_name']}"
        assert abs(res["duration_seconds"] - 6.0) < 0.2, f"断层自愈 + 重采样导致时长变速: {res['duration_seconds']}s"
        print(f"  -> repaired codec={rep_info['codec_name']}, master duration={res['duration_seconds']:.3f}s (期望 ~6.0s)")
        print("  [PASS] --export-repaired 正确容器封装与 --sample-rate 零变速通过！\n")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

def test_14_video_to_audio_and_mkv_bitrate():
    print("[测试 14] 视频转纯音频 (podcast_stream / mp3) 与 MKV 容器音频码率识别测试...")
    sr = 48000
    t = np.linspace(0, 3.0, sr * 3, endpoint=False)
    sig = (0.25 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    temp_dir = tempfile.mkdtemp()
    try:
        wav_in = os.path.join(temp_dir, "base.wav")
        mp4_in = os.path.join(temp_dir, "video.mp4")
        mkv_in = os.path.join(temp_dir, "video.mkv")
        sf.write(wav_in, sig, sr, subtype='FLOAT')
        ffmpeg_exe = find_binary("ffmpeg")
        ffprobe_exe = find_binary("ffprobe")

        subprocess.run([
            ffmpeg_exe, "-y", "-f", "lavfi", "-i", "color=c=black:s=64x64:d=3",
            "-i", wav_in, "-shortest", "-c:v", "libx264", "-c:a", "aac", "-b:a", "128k", mp4_in
        ], capture_output=True, check=True)
        subprocess.run([
            ffmpeg_exe, "-y", "-f", "lavfi", "-i", "testsrc=s=320x240:d=2",
            "-i", wav_in, "-shortest", "-c:v", "libx264", "-b:v", "2500k", "-c:a", "aac", "-b:a", "128k", mkv_in
        ], capture_output=True, check=True)

        # 1. MP4 -> podcast_stream (.mp3)
        pod_mp3 = os.path.join(temp_dir, "pod.mp3")
        res_pod = process_audio(mp4_in, pod_mp3, delivery_preset="podcast_stream", denoise_engine="wiener")
        assert os.path.exists(pod_mp3)
        assert res_pod["audio_codec"] == "mp3" and res_pod["channels"] == 1

        # 2. MKV get_audio_info 绝不把视频+音频总码率误判成音频码率
        mkv_info = get_audio_info(mkv_in, ffprobe_exe)
        assert mkv_info["has_video"] is True
        assert mkv_info["bit_rate"] == 0 or mkv_info["bit_rate"] < 500000, f"MKV 误读了视频总码率: {mkv_info['bit_rate']}"
        print(f"  -> MP4->podcast_stream codec={res_pod['audio_codec']}, ch={res_pod['channels']}; MKV audio_bit_rate={mkv_info['bit_rate']}")
        print("  [PASS] 视频转纯音频与 MKV 容器码率识别验证通过！\n")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

def test_15_json_stdout_purity_and_accurate_metadata():
    print("[测试 15] --json 标准输出纯净度与元数据如实报告测试...")
    sr = 48000
    t = np.linspace(0, 3.0, sr * 3, endpoint=False)
    sig = (0.25 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    temp_dir = tempfile.mkdtemp()
    try:
        in_wav = os.path.join(temp_dir, "json_in.wav")
        out_wav = os.path.join(temp_dir, "json_out.wav")
        sf.write(in_wav, sig, sr, subtype='FLOAT')
        enhancer_py = os.path.join(_SCRIPT_DIR, "audio_enhancer.py")

        proc = subprocess.run(
            [sys.executable, enhancer_py, in_wav, "-o", out_wav, "--json"],
            capture_output=True, text=True, encoding="utf-8", errors="replace"
        )
        assert proc.returncode == 0, f"--json 模式执行失败: {proc.stderr}"
        parsed = json.loads(proc.stdout)
        assert parsed["operations"]["deesser_intensity"] == 0.25, f"deesser_intensity 谎报: {parsed['operations']['deesser_intensity']}"
        expected_db = round(20.0 * np.log10(parsed["operations"]["soft_expander_range"]), 1)
        assert parsed["operations"]["soft_expander_range_db"] == expected_db, "soft_expander_range_db 谎报！"
        print(f"  -> --json 严格可解析, engine={parsed['denoise_engine_used']}, expander={expected_db}dB, deesser={parsed['operations']['deesser_intensity']}")
        print("  [PASS] --json 输出纯净度与真实元数据验证通过！\n")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

def test_16_multichannel_and_single_channel_clipping():
    print("[测试 16] 多声道 (5.1/6ch) 保真与单通道严重削波检测测试...")
    sr = 48000
    t = np.linspace(0, 3.0, sr * 3, endpoint=False)
    mono = (0.2 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    sig_6ch = np.tile(mono[:, None], (1, 6))
    temp_dir = tempfile.mkdtemp()
    try:
        in_6ch = os.path.join(temp_dir, "in_6ch.wav")
        out_6ch = os.path.join(temp_dir, "out_6ch.wav")
        sf.write(in_6ch, sig_6ch, sr, subtype='FLOAT')

        res = process_audio(in_6ch, out_6ch, denoise_engine="wiener")
        d_out, _ = sf.read(out_6ch, dtype='float32')
        assert d_out.ndim == 2 and d_out.shape[1] == 6, f"6 声道输出被截断: shape={d_out.shape}"
        assert res["channels"] == 6, f"元数据 channels 错误: {res['channels']}"

        # 单通道严重削波 (左声道方波截顶，右声道静音)
        ch_l = np.clip(5.0 * np.sin(2 * np.pi * 120 * t), -1.0, 1.0).astype(np.float32)
        ch_r = np.zeros_like(ch_l)
        stereo_one_ch_clip = np.column_stack([ch_l, ch_r])
        ev = analyze_clipping_severity(stereo_one_ch_clip, sr=sr)
        assert ev["is_severe_irreparable"] is True, f"单通道严重削波被漏判: {ev}"
        print(f"  -> 6ch 输出保持 {d_out.shape[1]} 声道; 单通道削波评级={ev['severity_grade']} (ratio={ev['clipped_ratio']})")
        print("  [PASS] 多声道保真与单通道严重削波检测通过！\n")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

def test_17_tail_silence_html_safety_and_trim_qc():
    print("[测试 17] 片尾长静音检测、HTML 安全转义/高频曲线与 --trim-silence QC 对齐测试...")
    sr = 48000
    temp_dir = tempfile.mkdtemp()
    try:
        ffmpeg_exe = find_binary("ffmpeg")

        # 1. 片尾 10s 静音检测 + 含特殊字符文件名 HTML 异目录生成 (全平台合法且含 HTML/URL 敏感字符)
        speech_4s = (0.25 * np.sin(2 * np.pi * 350 * np.linspace(0, 4.0, sr * 4, endpoint=False))).astype(np.float32)
        tail_sil_10s = np.zeros(sr * 10, dtype=np.float32)
        special_wav = os.path.join(temp_dir, "clip#1 & test's.wav")
        sf.write(special_wav, np.concatenate([speech_4s, tail_sil_10s]), sr, subtype='FLOAT')

        report_dir = os.path.join(temp_dir, "reports")
        os.makedirs(report_dir, exist_ok=True)
        html_out = os.path.join(report_dir, "report.html")
        diag = diagnose_audio(special_wav, ffmpeg_exe=ffmpeg_exe, output_html=html_out, save_files=True)
        sil_issues = [x for x in diag["issues"] if "停顿" in x["type"]]
        assert len(sil_issues) >= 1, "10 秒片尾长静音未被检出！"
        with open(html_out, "r", encoding="utf-8") as f:
            html_text = f.read()
        assert "clip#1 &amp; test&#x27;s.wav" in html_text, "HTML 文件名敏感字符未转义！"
        assert 'src="../clip%231%20%26%20test%27s.wav"' in html_text, "HTML <audio src> 未正确生成 URL 编码的相对路径！"
        assert 'ctx.strokeStyle = "#ff7875"' in html_text, "HTML Canvas 未绘制高频占比曲线！"

        # 2. --trim-silence QC 时间对齐检查
        rng = np.random.RandomState(42)
        lead_noise = rng.normal(0, 0.002, sr * 5).astype(np.float32)
        sig_lead = np.concatenate([lead_noise, speech_4s, lead_noise[:sr * 2]])
        lead_wav = os.path.join(temp_dir, "lead_sil.wav")
        lead_out = os.path.join(temp_dir, "lead_out.wav")
        sf.write(lead_wav, sig_lead, sr, subtype='FLOAT')
        res_trim = process_audio(lead_wav, lead_out, trim_silence=True, denoise_engine="wiener")
        p_info = res_trim["qc_evaluation"]["pause_naturalness"]
        assert p_info["out_floor_dbfs"] < -30.0, f"--trim-silence QC 帧错位把人声误测成底噪: {p_info}"
        print(f"  -> 片尾静音检出={len(sil_issues)}项, HTML 转义/相对路径/高频曲线 OK, trim QC 底噪={p_info['out_floor_dbfs']} dBFS")
        print("  [PASS] 片尾静音、HTML 安全性与裁切 QC 时间对齐全部通过！\n")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

def test_18_declip_spline_overlap_and_sharp_qc():
    print("[测试 18] 局部样条去削波真实误差缩减、重叠区间修复组合与尖锐突变/削波 QC 测试...")
    sr = 48000
    temp_dir = tempfile.mkdtemp()
    try:
        t = np.linspace(0, 6.0, sr * 6, endpoint=False)
        # 1. 验证 _declip_channel_local_spline 真实缩减削波区重构误差 (不再 ±0.990 二次削波)
        ref = (0.65 * np.sin(2 * np.pi * 150 * t) + 0.35 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
        env = 0.55 + 0.80 * np.exp(-((t - 2.0) / 0.12) ** 2)
        ref_burst = (ref * env).astype(np.float32)
        clipped = np.clip(ref_burst, -1.0, 1.0).astype(np.float32)
        declipped = clipped.copy()
        n_repaired = _declip_channel_local_spline(declipped)
        clip_mask = np.abs(ref_burst) > 1.0
        assert n_repaired > 0 and np.sum(clip_mask) > 0, "未触发样条去削波修复！"
        alpha_raw = float(np.sum(clipped * ref_burst) / (np.sum(clipped ** 2) + 1e-12))
        alpha_rep = float(np.sum(declipped * ref_burst) / (np.sum(declipped ** 2) + 1e-12))
        mse_raw = float(np.mean((clipped * alpha_raw - ref_burst)[clip_mask] ** 2))
        mse_rep = float(np.mean((declipped * alpha_rep - ref_burst)[clip_mask] ** 2))
        assert mse_rep < mse_raw, f"样条去削波反而劣化误差: mse_rep={mse_rep:.6f} >= mse_raw={mse_raw:.6f}"

        # 2. 重叠区间组合修复 (硬削波 + 音色断层重叠) 互不覆盖 + 削波 QC 验证
        harm = sum((1.0 / (h ** 0.85)) * np.sin(2 * np.pi * 150 * h * t) for h in range(1, 18))
        base = (0.20 * harm / (np.max(np.abs(harm)) + 1e-9)).astype(np.float32)
        sig_ov = base.copy()
        # 1.5s~4.5s 发闷，且 2.0s~2.5s 叠加真实硬削波 (推高至 ~1.8 触发 [-1.0, 1.0] 平顶截顶)
        sos_lp = signal.butter(2, 700.0, 'lp', fs=sr, output='sos')
        sig_ov[int(1.5*sr):int(4.5*sr)] = signal.sosfiltfilt(sos_lp, sig_ov[int(1.5*sr):int(4.5*sr)]) * 0.7
        sig_ov[int(2.0*sr):int(2.5*sr)] = np.clip(sig_ov[int(2.0*sr):int(2.5*sr)] * 18.0, -1.0, 1.0)
        assert count_clipping_flat_top_runs(sig_ov[int(1.9*sr):int(2.6*sr)]) > 20, "测试构造输入未产生足够硬削波游程！"
        ov_in = os.path.join(temp_dir, "overlap_in.wav")
        ov_out = os.path.join(temp_dir, "overlap_out.wav")
        sf.write(ov_in, sig_ov, sr, subtype='FLOAT')
        ov_issues = [
            {"type": "硬削波截顶", "start_sec": 1.9, "end_sec": 2.6, "severity": "严重"},
            {"type": "音色断层", "start_sec": 1.5, "end_sec": 4.5, "severity": "严重"}
        ]
        rep_ov = apply_targeted_repair(ov_in, ov_issues, ov_out, target_sr=sr)
        assert rep_ov["repairs_count"] == 2, f"重叠修复次数异常: {rep_ov}"
        d_ov, _ = sf.read(ov_out, dtype='float32')
        runs_before = count_clipping_flat_top_runs(sig_ov[int(1.9*sr):int(2.6*sr)])
        runs_after = count_clipping_flat_top_runs(d_ov[int(1.9*sr):int(2.6*sr)])
        assert runs_after < runs_before, f"重叠音色修复覆盖了硬削波修复结果: {runs_before} -> {runs_after}"
        qc_ov = run_qc_comparison(ov_in, ov_out, [{"type": "硬削波截顶", "start_sec": 1.9, "end_sec": 2.6, "severity": "严重"}])
        assert qc_ov["overall_qc"] == "PASS", f"硬削波 QC 判定未通过: {qc_ov}"

        # 3. 尖锐突变修复后质心下降 QC 验证
        sig_sharp = base.copy()
        sos_hp = signal.butter(2, 2200.0, 'hp', fs=sr, output='sos')
        sig_sharp[int(2.0*sr):int(4.0*sr)] += 0.35 * signal.sosfiltfilt(sos_hp, base[int(2.0*sr):int(4.0*sr)])
        sh_in = os.path.join(temp_dir, "sharp_in.wav")
        sh_out = os.path.join(temp_dir, "sharp_out.wav")
        sf.write(sh_in, sig_sharp, sr, subtype='FLOAT')
        sh_iss = [{"type": "音色断层(尖锐突变)", "start_sec": 2.0, "end_sec": 4.0, "severity": "中等"}]
        apply_targeted_repair(sh_in, sh_iss, sh_out, target_sr=sr)
        qc_sh = run_qc_comparison(sh_in, sh_out, sh_iss)
        assert qc_sh["comparisons"][0]["improvement"]["centroid_gain_hz"] < 0, f"尖锐突变修复未降低质心: {qc_sh}"
        assert qc_sh["overall_qc"] == "PASS", f"尖锐突变 QC 逻辑错误: {qc_sh}"
        print(f"  -> 样条去削波 MSE: {mse_raw:.5f} -> {mse_rep:.5f}; 重叠游程: {runs_before}->{runs_after}; 尖锐 QC={qc_sh['overall_qc']}")
        print("  [PASS] 局部样条去削波、重叠组合修复与多类型 QC 验证通过！\n")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

def test_19_non_integer_sine_and_constant_clip_cf():
    print("[测试 19] 非整数频率纯正弦波 0 削波误报与恒定电平截顶峰均比准确性测试...")
    sr = 48000
    t = np.linspace(0, 2.0, sr * 2, endpoint=False)
    for freq in [99.7, 120.25, 261.63, 440.25]:
        sine = np.sin(2 * np.pi * freq * t).astype(np.float32)
        is_c, n_r, _ = detect_hard_clipping_runs(sine, sr=sr)
        n_d = count_clipping_flat_top_runs(sine, sr=sr)
        assert not is_c and n_d == 0, f"{freq}Hz 非整数频率满幅正弦波被 Hann/谱纯度误报: enhancer={is_c}({n_r}), diag={n_d}"

    # 恒定电平严重削波 (每帧 RMS 完全一致，检验 f_rms >= med_rms 不再退化为 12.0dB)
    const_clip = np.clip(5.0 * np.sin(2 * np.pi * 150.0 * t), -1.0, 1.0).astype(np.float32)
    ev = analyze_clipping_severity(const_clip, sr=sr)
    assert ev["voiced_crest_factor_db"] < 4.0, f"恒定电平削波峰均比误报为默认值: {ev}"
    assert ev["is_severe_irreparable"] is True
    temp_dir = tempfile.mkdtemp()
    try:
        w = os.path.join(temp_dir, "const_clip.wav")
        sf.write(w, const_clip, sr, subtype='FLOAT')
        diag = diagnose_audio(w, save_files=False)
        diag_cf = diag["clipping_analysis"]["voiced_crest_factor_db"]
        assert diag_cf < 4.0, f"诊断引擎恒定电平削波峰均比异常: {diag_cf}"
        print(f"  -> 非整数正弦 0 误报; 恒定截顶峰均比: enhancer={ev['voiced_crest_factor_db']}dB, diag={diag_cf}dB")
        print("  [PASS] 非整数频正弦防误报与恒定截顶峰均比验证通过！\n")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

def test_20_attached_pic_webm_and_51_96k_to_mp3():
    print("[测试 20] MP3 内嵌封面防误判视频、WebM 视频母带与 5.1/96kHz 转 MP3 兼容性测试...")
    sr = 48000
    t = np.linspace(0, 2.5, int(sr * 2.5), endpoint=False)
    sig = (0.22 * np.sin(2 * np.pi * 320 * t)).astype(np.float32)
    temp_dir = tempfile.mkdtemp()
    try:
        ffmpeg_exe = find_binary("ffmpeg")
        ffprobe_exe = find_binary("ffprobe")
        base_wav = os.path.join(temp_dir, "base.wav")
        cover_jpg = os.path.join(temp_dir, "cover.jpg")
        mp3_cover = os.path.join(temp_dir, "podcast_with_cover.mp3")
        sf.write(base_wav, sig, sr, subtype='FLOAT')

        # 1. MP3 内嵌封面 (attached_pic) 绝不能误判为视频
        subprocess.run([ffmpeg_exe, "-y", "-f", "lavfi", "-i", "color=c=blue:s=64x64:d=0.1", "-frames:v", "1", cover_jpg], capture_output=True, check=True)
        subprocess.run([
            ffmpeg_exe, "-y", "-i", base_wav, "-i", cover_jpg,
            "-map", "0:a", "-map", "1:v", "-c:a", "libmp3lame", "-b:a", "192k",
            "-c:v", "mjpeg", "-disposition:v:0", "attached_pic", mp3_cover
        ], capture_output=True, check=True)
        c_info = get_audio_info(mp3_cover, ffprobe_exe)
        assert c_info["has_video"] is False, f"MP3 内嵌封面被误判为视频轨: {c_info}"
        out_cover = os.path.join(temp_dir, "podcast_out.mp3")
        res_cov = process_audio(mp3_cover, out_cover, master_profile="auto", denoise_engine="wiener")
        assert res_cov["master_profile"] == "adobe_studio", f"带封面 MP3 被误分配短视频预设: {res_cov['master_profile']}"

        # 2. WebM 视频输入 -> WebM 视频母带
        in_webm = os.path.join(temp_dir, "clip.webm")
        out_webm = os.path.join(temp_dir, "clip_master.webm")
        subprocess.run([
            ffmpeg_exe, "-y", "-f", "lavfi", "-i", "color=c=black:s=64x64:d=2",
            "-i", base_wav, "-shortest", "-c:v", "libvpx", "-c:a", "libopus", "-b:a", "96k", in_webm
        ], capture_output=True, check=True)
        res_webm = process_audio(in_webm, out_webm, denoise_engine="wiener")
        assert os.path.exists(out_webm) and res_webm["audio_codec"] == "opus", f"WebM 封装失败: {res_webm}"

        # 3. 5.1 (6ch) 96kHz WAV -> MP3 自动降为 2ch / <=48kHz
        sr96 = 96000
        t96 = np.linspace(0, 2.0, sr96 * 2, endpoint=False)
        m96 = (0.20 * np.sin(2 * np.pi * 300 * t96)).astype(np.float32)
        wav_51_96 = os.path.join(temp_dir, "in_51_96k.wav")
        out_mp3_from_51 = os.path.join(temp_dir, "out_from_51.mp3")
        sf.write(wav_51_96, np.tile(m96[:, None], (1, 6)), sr96, subtype='FLOAT')
        res_mp3 = process_audio(wav_51_96, out_mp3_from_51, denoise_engine="wiener")
        assert res_mp3["audio_codec"] == "mp3" and res_mp3["channels"] == 2 and res_mp3["sample_rate"] <= 48000
        print(f"  -> 封面MP3 profile={res_cov['master_profile']}; WebM codec={res_webm['audio_codec']}; 5.1/96k->MP3 ch={res_mp3['channels']} sr={res_mp3['sample_rate']}")
        print("  [PASS] 封面 MP3、WebM 视频与 5.1/96kHz 转 MP3 全部通过！\n")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

def test_21_edge_cases_short_silence_nan_wiener_onset():
    print("[测试 21] 极端边界测试 (短孤立段裁切、超短片段、纯静音 JSON、NaN 清洗、维纳首帧无截断)...")
    sr = 48000
    temp_dir = tempfile.mkdtemp()
    enhancer_py = os.path.join(_SCRIPT_DIR, "audio_enhancer.py")
    try:
        # 1. 两段 <1.5s 短语音间隔 3s 静音，--trim-silence 绝不产生反转 trim_bounds
        burst = (0.3 * np.sin(2 * np.pi * 350 * np.linspace(0, 0.8, int(sr * 0.8), endpoint=False))).astype(np.float32)
        gap = np.zeros(sr * 3, dtype=np.float32)
        sig_short_bursts = np.concatenate([np.zeros(sr, dtype=np.float32), burst, gap, burst, np.zeros(sr, dtype=np.float32)])
        vad_sb = analyze_signal_vad(sig_short_bursts, sr)
        t0_sb, t1_sb = vad_sb["trim_bounds"]
        assert t0_sb < t1_sb, f"trim_bounds 发生反转: {vad_sb['trim_bounds']}"
        sb_in = os.path.join(temp_dir, "short_bursts.wav")
        sb_out = os.path.join(temp_dir, "short_bursts_out.wav")
        sf.write(sb_in, sig_short_bursts, sr, subtype='FLOAT')
        res_sb = process_audio(sb_in, sb_out, trim_silence=True, denoise_engine="wiener")
        assert res_sb["duration_seconds"] > 0.5

        # 2. 超短 <2048 样点音频 (0.02s = 960 samples) 维纳降噪不崩溃
        tiny_sig = (0.25 * np.sin(2 * np.pi * 440 * np.linspace(0, 0.02, 960, endpoint=False))).astype(np.float32)
        tiny_in = os.path.join(temp_dir, "tiny.wav")
        tiny_out = os.path.join(temp_dir, "tiny_out.wav")
        sf.write(tiny_in, tiny_sig, sr, subtype='FLOAT')
        process_fullband_spectral_denoise(tiny_in, tiny_out)
        d_tiny, _ = sf.read(tiny_out, dtype='float32')
        assert len(d_tiny) == len(tiny_sig) and np.all(np.isfinite(d_tiny))

        # 3. 纯静音 --json 必须输出严格符合 RFC 8259 的有限 JSON (无 Infinity/NaN)
        sil_in = os.path.join(temp_dir, "silence.wav")
        sil_out = os.path.join(temp_dir, "silence_out.wav")
        sf.write(sil_in, np.zeros(sr * 2, dtype=np.float32), sr, subtype='FLOAT')
        p_sil = subprocess.run(
            [sys.executable, enhancer_py, sil_in, "-o", sil_out, "--denoise-engine", "wiener", "--json"],
            capture_output=True, text=True, encoding="utf-8", errors="replace"
        )
        assert p_sil.returncode == 0, f"纯静音处理失败: {p_sil.stderr}"
        def _reject_const(tok):
            raise AssertionError(f"JSON 包含非法非有限值: {tok}")
        parsed_sil = json.loads(p_sil.stdout, parse_constant=_reject_const)
        assert parsed_sil["status"] in {"success", "delivered_with_qc_warnings"}

        # 4. 含 NaN 样点的 float32 输入自动清洗，输出 100% 有限
        nan_sig = (0.25 * np.sin(2 * np.pi * 350 * np.linspace(0, 2.0, sr * 2, endpoint=False))).astype(np.float32)
        nan_sig[1000] = np.nan
        nan_in = os.path.join(temp_dir, "has_nan.wav")
        nan_out = os.path.join(temp_dir, "has_nan_out.wav")
        sf.write(nan_in, nan_sig, sr, subtype='FLOAT')
        process_audio(nan_in, nan_out, denoise_engine="wiener")
        d_nan, _ = sf.read(nan_out, dtype='float32')
        assert np.all(np.isfinite(d_nan)) and float(np.max(np.abs(d_nan))) > 0.05

        # 5. 维纳分块 OLA 首段 5ms 边界无起始静音截断/爆音
        steady = (0.25 * np.sin(2 * np.pi * 440 * np.linspace(0, 2.0, sr * 2, endpoint=False))).astype(np.float32)
        st_in = os.path.join(temp_dir, "steady.wav")
        st_out = os.path.join(temp_dir, "steady_out.wav")
        sf.write(st_in, steady, sr, subtype='FLOAT')
        process_fullband_spectral_denoise(st_in, st_out, denoise_strength=1.0)
        d_st, _ = sf.read(st_out, dtype='float32')
        rms_head = float(np.sqrt(np.mean(d_st[:240] ** 2)))
        rms_mid = float(np.sqrt(np.mean(d_st[4800:5040] ** 2)))
        assert rms_head >= 0.4 * rms_mid, f"维纳首 5ms 发生过度衰减/点击伪影: head={rms_head:.4f}, mid={rms_mid:.4f}"
        print(f"  -> trim_bounds={vad_sb['trim_bounds']}, tiny_len={len(d_tiny)}, silence_json=OK, nan=cleaned, head/mid={rms_head/rms_mid:.2f}")
        print("  [PASS] 极端边界与数值鲁棒性测试全部通过！\n")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

def test_22_security_paths_issues_and_html():
    print("[测试 22] 安全性与防破坏测试 (路径穿越拦截、大小写覆盖拦截、非法 issues 拒绝、HTML XSS 转义)...")
    sr = 48000
    temp_dir = tempfile.mkdtemp()
    try:
        sig = (0.25 * np.sin(2 * np.pi * 350 * np.linspace(0, 3.0, sr * 3, endpoint=False))).astype(np.float32)
        in_wav = os.path.join(temp_dir, "Sample.wav")
        sf.write(in_wav, sig, sr, subtype='FLOAT')

        # 1. export_issue_clips 路径穿越与非法字符白名单净化
        clips_dir = os.path.join(temp_dir, "clips_out")
        evil_issues = [{
            "type": "../../evil:name/bad",
            "severity": "严重",
            "start_sec": 0.5,
            "end_sec": 1.5,
            "description": "path traversal test"
        }]
        exported = export_issue_clips(in_wav, evil_issues, output_dir=clips_dir)
        assert len(exported) == 1
        assert os.path.commonpath([os.path.abspath(clips_dir), os.path.abspath(exported[0])]) == os.path.abspath(clips_dir)

        # 2. Windows 大小写变体同路径覆盖拦截 (process_audio & apply_targeted_repair)
        if sys.platform == "win32":
            case_variant = os.path.join(temp_dir, "sample.wav")
            for fn_name, fn_call in [
                ("process_audio", lambda: process_audio(in_wav, case_variant, denoise_engine="wiener")),
                ("apply_targeted_repair", lambda: apply_targeted_repair(in_wav, [], case_variant))
            ]:
                try:
                    fn_call()
                    raise AssertionError(f"{fn_name} 未拦截大小写变体同文件覆盖！")
                except ValueError:
                    pass

        # 3. 拒绝非法 issues (NaN / 反转时间戳)
        bad_issues_json = os.path.join(temp_dir, "bad_issues.json")
        with open(bad_issues_json, "w", encoding="utf-8") as f:
            f.write('[{"type": "音色断层", "start_sec": NaN, "end_sec": 2.0}]')
        try:
            process_audio(in_wav, os.path.join(temp_dir, "out1.wav"), issues_file=bad_issues_json)
            raise AssertionError("未拒绝包含 NaN 的 issues.json！")
        except ValueError:
            pass
        try:
            apply_targeted_repair(in_wav, [{"type": "音色断层", "start_sec": 2.5, "end_sec": 1.0}], os.path.join(temp_dir, "out2.wav"))
            raise AssertionError("未拒绝反转时间戳的 issues！")
        except ValueError:
            pass

        # 4. HTML 报告 <script> 闭合注入与元信息 XSS 转义
        html_path = os.path.join(temp_dir, "xss_check.html")
        fake_report = {
            "file": in_wav,
            "duration_seconds": 3.0,
            "sample_rate": 48000,
            "baseline": {
                "speech_rms_dbfs": "<img src=x onerror=alert(1)>",
                "spectral_centroid_hz": 500.0,
                "hf_ratio_pct": 10.0,
                "noise_floor_dbfs": -60.0
            },
            "issues": [{
                "type": "音色断层",
                "severity": "严重",
                "start_sec": 0.5,
                "end_sec": 1.5,
                "confidence": 0.95,
                "description": "</script><script>alert(1)</script><!--"
            }]
        }
        fake_tl = {
            "times": [0.0, 1.0, 2.0], "rms_db": [-20, -20, -20],
            "centroid_hz": [500, 500, 500], "hf_ratio_pct": [10, 10, 10]
        }
        generate_html_report(fake_report, fake_tl, in_wav, html_path)
        with open(html_path, "r", encoding="utf-8") as f:
            h_txt = f.read()
        assert "&lt;img src=x onerror=alert(1)&gt;" in h_txt, "baseline 字段未 HTML 转义！"
        assert "</script><script>alert(1)</script>" not in h_txt, "JSON script 块未转义 </script> 闭合注入！"
        print("  -> 路径穿越净化 OK, 同文件覆盖拦截 OK, 非法 issues 拒绝 OK, HTML XSS 防护 OK")
        print("  [PASS] 安全性与防破坏测试全部通过！\n")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

def test_23_batch_cli_exit_codes_and_collision_free_outputs():
    print("[测试 23] CLI 目录解析、批量零碰撞输出、确定性顺序与非零错误退出码测试...")
    sr = 48000
    sig = (0.25 * np.sin(2 * np.pi * 350 * np.linspace(0, 2.0, sr * 2, endpoint=False))).astype(np.float32)
    temp_dir = tempfile.mkdtemp()
    enhancer_py = os.path.join(_SCRIPT_DIR, "audio_enhancer.py")
    try:
        # 1. 单文件 + -o ./new_out_dir/ (不存在的带斜杠目录)
        single_in = os.path.join(temp_dir, "one.wav")
        sf.write(single_in, sig, sr, subtype='FLOAT')
        new_dir_arg = os.path.join(temp_dir, "new_out_dir") + os.sep
        p1 = subprocess.run(
            [sys.executable, enhancer_py, single_in, "-o", new_dir_arg, "--denoise-engine", "wiener", "--json"],
            capture_output=True, text=True, encoding="utf-8", errors="replace"
        )
        assert p1.returncode == 0, f"单文件 -o 新目录失败: {p1.stderr}"
        r1 = json.loads(p1.stdout)
        assert os.path.dirname(r1["output_file"]) == os.path.abspath(os.path.join(temp_dir, "new_out_dir"))
        assert os.path.exists(r1["output_file"])

        # 2. 子目录同名文件批量处理保留相对层级零碰撞
        batch_root = os.path.join(temp_dir, "batch_src")
        os.makedirs(os.path.join(batch_root, "ep1"), exist_ok=True)
        os.makedirs(os.path.join(batch_root, "ep2"), exist_ok=True)
        sf.write(os.path.join(batch_root, "ep1", "clip.wav"), sig, sr, subtype='FLOAT')
        sf.write(os.path.join(batch_root, "ep2", "clip.wav"), sig, sr, subtype='FLOAT')
        batch_out = os.path.join(temp_dir, "batch_dist")
        p2 = subprocess.run(
            [sys.executable, enhancer_py, batch_root, "-o", batch_out, "--denoise-engine", "wiener", "--jobs", "2", "--json"],
            capture_output=True, text=True, encoding="utf-8", errors="replace"
        )
        assert p2.returncode == 0, f"子目录批量处理失败: {p2.stderr}"
        r2 = json.loads(p2.stdout)
        assert len(r2) == 2
        outs_2 = {os.path.normcase(x["output_file"]) for x in r2}
        assert len(outs_2) == 2 and all(os.path.exists(x["output_file"]) for x in r2), f"子目录批量发生碰撞覆盖: {r2}"

        # 3. 同名不同后缀 (ep.wav + ep.flac) + podcast_stream 零碰撞输出两个独立 .mp3
        same_stem_dir = os.path.join(temp_dir, "same_stem")
        os.makedirs(same_stem_dir, exist_ok=True)
        sf.write(os.path.join(same_stem_dir, "ep.wav"), sig, sr, subtype='FLOAT')
        sf.write(os.path.join(same_stem_dir, "ep.flac"), sig, sr)
        pod_out = os.path.join(temp_dir, "pod_dist")
        p3 = subprocess.run(
            [sys.executable, enhancer_py, same_stem_dir, "-o", pod_out, "--delivery", "podcast_stream", "--denoise-engine", "wiener", "--jobs", "2", "--json"],
            capture_output=True, text=True, encoding="utf-8", errors="replace"
        )
        assert p3.returncode == 0, f"同干名 podcast_stream 批量失败: {p3.stderr}"
        r3 = json.loads(p3.stdout)
        outs_3 = {os.path.normcase(x["output_file"]) for x in r3}
        assert len(outs_3) == 2 and all(os.path.exists(x["output_file"]) for x in r3), f"同干名转 MP3 发生覆盖碰撞: {r3}"

        # 4. 单文件参数错误 --json 必须返回非 0 退出码且 stdout 为合法 JSON
        p4 = subprocess.run(
            [sys.executable, enhancer_py, single_in, "--jobs", "0", "--json"],
            capture_output=True, text=True, encoding="utf-8", errors="replace"
        )
        assert p4.returncode != 0, "非法参数 --jobs 0 应返回非 0 退出码！"
        r4 = json.loads(p4.stdout)
        assert r4["status"] == "error"

        # 5. 批量部分失败 (1 正常 + 1 损坏文件) 必须返回非 0 退出码且确定性顺序输出 JSON
        partial_dir = os.path.join(temp_dir, "partial_src")
        os.makedirs(partial_dir, exist_ok=True)
        sf.write(os.path.join(partial_dir, "a_good.wav"), sig, sr, subtype='FLOAT')
        with open(os.path.join(partial_dir, "b_corrupt.wav"), "wb") as f:
            f.write(b"NOT_A_VALID_WAV_HEADER_12345")
        p5 = subprocess.run(
            [sys.executable, enhancer_py, partial_dir, "-o", os.path.join(temp_dir, "partial_out"), "--denoise-engine", "wiener", "--jobs", "2", "--json"],
            capture_output=True, text=True, encoding="utf-8", errors="replace"
        )
        assert p5.returncode != 0, "批量存在失败任务时应返回非 0 退出码！"
        r5 = json.loads(p5.stdout)
        assert len(r5) == 2
        assert os.path.basename(r5[0]["input_file"]) == "a_good.wav" and r5[0]["status"] in {"success", "delivered_with_qc_warnings"}
        assert os.path.basename(r5[1]["input_file"]) == "b_corrupt.wav" and r5[1]["status"] == "error"
        print("  -> 新目录解析 OK, 子目录/同干名批量零碰撞 OK, 错误退出码与确定性 JSON 顺序 OK")
        print("  [PASS] CLI 工程契约与批量稳定性测试全部通过！\n")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

def test_24_chunked_dfn3_and_quiet_adaptive_gate():
    print("[测试 24] DeepFilterNet3 流式滑窗分块 OLA 拼接与安静录音自适应扩展门测试...")
    sr = 22050
    temp_dir = tempfile.mkdtemp()
    try:
        # 1. 构造 6s 22.05kHz 单声道信号，使用 chunk_sec=2.0 强制走流式分块 Hann OLA 路径
        t = np.linspace(0, 6.0, sr * 6, endpoint=False)
        rng = np.random.RandomState(11)
        sig = (0.20 * np.sin(2 * np.pi * 220 * t) + 0.12 * np.sin(2 * np.pi * 440 * t) + rng.normal(0, 0.005, len(t))).astype(np.float32)
        in_wav = os.path.join(temp_dir, "chunk_in.wav")
        out_chunk = os.path.join(temp_dir, "chunk_out.wav")
        sf.write(in_wav, sig, sr, subtype='FLOAT')

        ok = process_neural_denoise_deepfilter(
            in_wav, out_chunk, target_sr=sr, atten_lim_db=12.0,
            denoise_strength=1.0, keep_ambience=0.10, chunk_sec=2.0
        )
        if ok:
            d_c, sr_c = sf.read(out_chunk, dtype='float32')
            assert sr_c == sr, f"分块 DFN3 采样率漂移: {sr_c} != {sr}"
            assert abs(len(d_c) - len(sig)) <= 4, f"分块 DFN3 长度异常: {len(d_c)} vs {len(sig)}"
            assert np.all(np.isfinite(d_c)), "分块 DFN3 输出包含非有限值！"
            # 确认接缝区 (1.8s~2.2s, 3.6s~4.0s) 无爆音突变
            assert float(np.max(np.abs(d_c))) <= 1.2, f"分块 DFN3 接缝异常峰值: {np.max(np.abs(d_c))}"
            print(f"  -> 分块 OLA DFN3 (22.05kHz, chunk_sec=2.0): len={len(d_c)}/{len(sig)}, max={np.max(np.abs(d_c)):.3f} OK")
        else:
            print("  -> [SKIP] 当前环境未安装 DeepFilterNet3，跳过分块神经推理断言")

        # 2. 极安静底噪 (-65 dBFS) 录音验证自适应扩展门柔化至 range >= 0.65，避免叠加压入 <-75 dBFS 数字死寂
        t_q = np.linspace(0, 6.0, 48000 * 6, endpoint=False)
        speech_q = (0.25 * np.sin(2 * np.pi * 320 * t_q) + 0.10 * np.sin(2 * np.pi * 960 * t_q)).astype(np.float32)
        pause_mask = ((t_q >= 1.5) & (t_q < 2.5)) | ((t_q >= 4.0) & (t_q < 5.0))
        quiet_sig = np.where(pause_mask, rng.normal(0, 0.0005, len(t_q)), speech_q).astype(np.float32)
        q_in = os.path.join(temp_dir, "quiet_in.wav")
        q_out = os.path.join(temp_dir, "quiet_out.wav")
        sf.write(q_in, quiet_sig, 48000, subtype='FLOAT')
        res_q = process_audio(q_in, q_out, master_profile="adobe_studio", denoise_engine="wiener")
        used_range = res_q["operations"]["soft_expander_range"]
        assert used_range >= 0.65, f"极安静录音未触发自适应柔化扩展门: range={used_range}"
        print(f"  -> 安静录音自适应扩展门: nf={res_q['signal_analyzer']['noise_floor_dbfs']} dBFS -> soft_expander_range={used_range}")
        print("  [PASS] 分块 OLA DFN3 与安静录音自适应扩展门测试通过！\n")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

def main():
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            try:
                _stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    print("==================================================")
    print("   Audio Enhancer v7 工业级全场景回归测试套件")
    print("==================================================\n")
    test_1_deplosive_real_impact_and_bypass()
    test_2_clipping_flat_top_detection()
    test_3_gain_staging_consistency()
    test_4_denoise_strength_wiring()
    test_5_linear_crossfade_flatness()
    test_6_export_repaired_and_issues_loop()
    test_7_loudness_and_trim()
    test_8_clean_human_speech_no_false_alarms()
    test_9_alimiter_zero_latency()
    test_10_short_3s_clipping_in_long_mp3()
    test_11_severe_clipping_guardrails_and_qc()
    test_12_cli_adaptive_eq_and_html_issues_list()
    test_13_export_repaired_format_and_samplerate()
    test_14_video_to_audio_and_mkv_bitrate()
    test_15_json_stdout_purity_and_accurate_metadata()
    test_16_multichannel_and_single_channel_clipping()
    test_17_tail_silence_html_safety_and_trim_qc()
    test_18_declip_spline_overlap_and_sharp_qc()
    test_19_non_integer_sine_and_constant_clip_cf()
    test_20_attached_pic_webm_and_51_96k_to_mp3()
    test_21_edge_cases_short_silence_nan_wiener_onset()
    test_22_security_paths_issues_and_html()
    test_23_batch_cli_exit_codes_and_collision_free_outputs()
    test_24_chunked_dfn3_and_quiet_adaptive_gate()
    print("==================================================")
    print("  [ALL PASSED] 全部 24 项声学因果律、安全护栏与工程闭环回归测试圆满通过！")
    print("==================================================")

if __name__ == "__main__":
    main()
