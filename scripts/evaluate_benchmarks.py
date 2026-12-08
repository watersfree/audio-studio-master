#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Audio Studio Master 客观声学评测与基准套件 (Benchmark & Evaluation Suite v7)

通过人为制造已知声学劣化 (加噪、局部发闷断层、喷麦冲击、方波截顶、宽动态)，
全自动运行 Pre vs Post 对比，测算：
1. 包络互相关 (STOI 代理保真度)
2. 信噪比改善量 (Delta SNR in dB)
3. 局部发闷质心恢复度 (Centroid Recovery in Hz)
4. 喷麦瞬态衰减量 (Plosive Attenuation in dB)
5. 平顶硬削波游程清零率 (Clipping Run Cleared %)
6. BS.1770-4 响度绝对偏差 (LUFS Deviation in LU) 与 True Peak 安全性
7. 代理 DNSMOS 质量评分 (Speech SIG, Background BAK, Overall OVRL)
"""

import os
import sys
import json
import shutil
import argparse
import tempfile
import numpy as np
import scipy.signal as signal
import soundfile as sf
import subprocess
from typing import Dict, Any, List, Tuple, Optional

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from audio_enhancer import (
    process_audio,
    find_binary,
    measure_loudness,
    detect_hard_clipping_runs
)
from diagnose_engine import extract_feature_timeline

def generate_synthetic_clean_speech(duration: float = 6.0, sr: int = 48000, f0: float = 125.0) -> np.ndarray:
    """合成高保真类语音基准信号 (丰富基频谐波 + 声门共振峰包络 + 节奏动态)"""
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    
    # 丰富人声全频谐波结构 (覆盖至 3.5kHz 语音共振峰，施加 Schroeder 相位色散模拟真实声门与声道波形，防止同相冲击虚高峰均比)
    harmonics = np.zeros_like(t)
    N_harm = 28
    for h in range(1, N_harm):
        phase = -np.pi * h * (h - 1) / N_harm
        weight = (1.0 / (h ** 0.85)) * (1.0 + 0.3 * np.sin(2 * np.pi * 0.15 * h))
        harmonics += weight * np.sin(2 * np.pi * f0 * h * t + phase)
        
    # 添加轻微摩擦清辅音 (带通粉噪调制 2~7.5kHz)
    noise = np.random.normal(0, 0.08, len(t))
    sos_fricative = signal.butter(2, [2000.0, 7500.0], 'bandpass', fs=sr, output='sos')
    fricative = signal.sosfiltfilt(sos_fricative, noise)
    
    # 模拟真实句式停顿节奏
    speech_env = 0.5 * (1.0 + np.sin(2 * np.pi * 0.7 * t))
    pause_mask = (np.sin(2 * np.pi * 0.3 * t) > -0.4).astype(float)
    smooth_env = signal.medfilt(speech_env * pause_mask, kernel_size=max(3, int(sr * 0.04) // 2 * 2 + 1))
    
    clean = (0.28 * harmonics + 0.08 * fricative) * smooth_env
    return clean.astype(np.float32)

def calculate_snr_improvement(clean: np.ndarray, noisy: np.ndarray, enhanced: np.ndarray, sr: int = 48000) -> Tuple[float, float, float]:
    """
    分段语音-停顿信噪比改善度 (Segmental Speech-to-Pause SNR Improvement in dB):
    在母带包含动态压缩、EQ 与增益重构的场景下，消除全局增益对残差减法的干扰，
    精准测算有效语音段 vs 停顿底噪段的动态信噪比提升幅度。
    """
    frame_len = int(sr * 0.02) # 20ms 分帧
    n_frames = min(len(clean), len(noisy), len(enhanced)) // frame_len
    if n_frames <= 2:
        return 0.0, 0.0, 0.0

    c_f = clean[:n_frames * frame_len].reshape(-1, frame_len)
    n_f = noisy[:n_frames * frame_len].reshape(-1, frame_len)
    e_f = enhanced[:n_frames * frame_len].reshape(-1, frame_len)

    e_clean = np.mean(c_f ** 2, axis=1)
    is_speech = e_clean > 0.005
    is_pause = e_clean < 1e-4

    if np.sum(is_speech) == 0 or np.sum(is_pause) == 0:
        return 0.0, 0.0, 0.0

    p_sp_in = np.mean(n_f[is_speech] ** 2)
    p_pa_in = float(np.median(np.mean(n_f[is_pause] ** 2, axis=1))) + 1e-12
    snr_before = 10.0 * np.log10(p_sp_in / p_pa_in)

    p_sp_out = np.mean(e_f[is_speech] ** 2)
    p_pa_out = float(np.median(np.mean(e_f[is_pause] ** 2, axis=1))) + 1e-12
    snr_after = 10.0 * np.log10(p_sp_out / p_pa_out)

    delta_snr = snr_after - snr_before
    return round(float(snr_before), 2), round(float(snr_after), 2), round(float(delta_snr), 2)

def calculate_envelope_correlation(clean: np.ndarray, enhanced: np.ndarray, sr: int = 48000) -> float:
    """计算语音包络互相关系数 (STOI 代理指标，范围 0~1.0)"""
    win = int(sr * 0.03) # 30ms 窗
    hop = int(sr * 0.015)
    n_frames = min((len(clean) - win) // hop, (len(enhanced) - win) // hop)
    if n_frames <= 0: return 1.0
    
    c_env = []
    e_env = []
    for i in range(n_frames):
        c_chunk = clean[i*hop : i*hop + win]
        e_chunk = enhanced[i*hop : i*hop + win]
        c_env.append(np.sqrt(np.mean(c_chunk**2) + 1e-12))
        e_env.append(np.sqrt(np.mean(e_chunk**2) + 1e-12))
        
    c_env = np.array(c_env)
    e_env = np.array(e_env)
    
    c_norm = c_env - np.mean(c_env)
    e_norm = e_env - np.mean(e_env)
    corr = np.sum(c_norm * e_norm) / (np.sqrt(np.sum(c_norm**2) * np.sum(e_norm**2)) + 1e-12)
    return round(float(np.clip(corr, 0.0, 1.0)), 4)

def estimate_proxy_dnsmos(clean_audio: np.ndarray, sr: int = 48000) -> Dict[str, float]:
    """
    轻量级代理 DNSMOS 估计模型：
    结合谱平坦度、信噪结构比与高频质心分布，输出类似 DNSMOS 的 1.0 ~ 5.0 MOS 评分：
    - SIG (Speech Intelligibility & Quality, 人声清晰度)
    - BAK (Background Noise Suppression, 背景噪声抑制)
    - OVRL (Overall Acoustic Quality, 综合听感)
    """
    fft = np.abs(np.fft.rfft(clean_audio))
    freqs = np.fft.rfftfreq(len(clean_audio), 1/sr)
    p_spec = fft ** 2 + 1e-12
    
    # 谐波中频能量 vs 高频杂噪能量
    vocal_e = np.sum(p_spec[(freqs >= 200) & (freqs < 3500)])
    high_e = np.sum(p_spec[freqs >= 6000])
    sub_e = np.sum(p_spec[freqs < 75])
    
    ratio_clean = vocal_e / (high_e + sub_e * 2.0 + 1e-6)
    
    # 平滑映射至 MOS 1.0 ~ 4.8 范围
    sig_score = float(np.clip(2.5 + 0.8 * np.log10(max(1.0, ratio_clean)), 1.5, 4.65))
    bak_score = float(np.clip(2.0 + 0.9 * np.log10(max(1.0, vocal_e / (sub_e + 1e-6))), 1.5, 4.75))
    ovrl_score = float(round(0.55 * sig_score + 0.45 * bak_score, 2))
    
    return {
        "MOS_SIG": round(sig_score, 2),
        "MOS_BAK": round(bak_score, 2),
        "MOS_OVRL": ovrl_score
    }

def run_benchmark_suite(
    output_dir: Optional[str] = None,
    keep_temp: bool = False,
    speech_fixture: Optional[str] = None
) -> Dict[str, Any]:
    """运行全量 6 大已知声学劣化场景评测基准"""
    np.random.seed(42) # 固定随机种子，确保评测指标 100% 稳定可复现
    sr = 48000
    dur = 6.0
    auto_temp = output_dir is None
    temp_dir = output_dir or tempfile.mkdtemp(prefix="audio_benchmark_")
    os.makedirs(temp_dir, exist_ok=True)
    
    print("================================================================================")
    print("      Audio Studio Master v7 生产级声学客观评测基准套件 (Benchmark Suite)      ")
    print("================================================================================\n")
    
    results = {}
    try:
        # 1. 基准素材：干净人声
        clean_audio = generate_synthetic_clean_speech(duration=dur, sr=sr, f0=120.0)
        clean_wav = os.path.join(temp_dir, "01_clean_reference.wav")
        sf.write(clean_wav, clean_audio, sr, subtype='FLOAT')
        
        # ---------------------------------------------------------
        # 场景 1: 纯净信号保真度测试 (Clean Baseline - Wiener/DSP)
        # ---------------------------------------------------------
        print("[评测场景 1] 纯净语音无损通透度与保真度测试 (Clean Baseline)...")
        out_1 = os.path.join(temp_dir, "01_clean_enhanced_master.wav")
        res_1 = process_audio(clean_wav, out_1, master_profile="adobe_studio", target_lufs=-16.0, denoise_engine="wiener")
        d_out_1, _ = sf.read(out_1, dtype='float32')
        corr_1 = calculate_envelope_correlation(clean_audio, d_out_1, sr)
        mos_1 = estimate_proxy_dnsmos(d_out_1, sr)
        dev_1 = res_1["metrics"]["after"]["deviation_from_target_lu"]
        tp_1 = res_1["metrics"]["after"]["true_peak_dbtp"]
        
        results["scene_clean"] = {
            "name": "纯净基准人声",
            "envelope_correlation_stoi": corr_1,
            "loudness_deviation_lu": dev_1,
            "true_peak_dbtp": tp_1,
            "proxy_dnsmos": mos_1,
            "status": "PASS" if (corr_1 >= 0.95 and dev_1 <= 0.35 and tp_1 <= -1.4) else "WARN"
        }
        print(f"  -> 包络保真度 (STOI-like): {corr_1} (标准: >=0.95)")
        print(f"  -> 目标响度偏差:      {dev_1} LU, TP: {tp_1} dBTP")
        print(f"  -> 频谱纯净度代理评分: OVRL={mos_1['MOS_OVRL']}, SIG={mos_1['MOS_SIG']}, BAK={mos_1['MOS_BAK']}\n")

        # ---------------------------------------------------------
        # 场景 2: 严重加噪劣化测试 (Additive Pink/Street Noise)
        # ---------------------------------------------------------
        print("[评测场景 2] 非平稳加噪抑制与信噪比改善测试 (Noise Suppression)...")
        t = np.linspace(0, dur, len(clean_audio), endpoint=False)
        noise_pink = np.random.normal(0, 0.06, len(clean_audio)).astype(np.float32)
        # 叠加短时非平稳突发杂音 (模拟敲击声)
        clutter = 0.4 * np.sin(2 * np.pi * 800 * t) * np.exp(-((t - 2.5) / 0.03)**2)
        noisy_audio = clean_audio + noise_pink + clutter.astype(np.float32)
        noisy_wav = os.path.join(temp_dir, "02_noisy_input.wav")
        out_2 = os.path.join(temp_dir, "02_noisy_enhanced_master.wav")
        sf.write(noisy_wav, noisy_audio, sr, subtype='FLOAT')
        
        res_2 = process_audio(noisy_wav, out_2, master_profile="adobe_studio", target_lufs=-16.0, denoise_strength=1.2, denoise_engine="wiener")
        d_out_2, _ = sf.read(out_2, dtype='float32')
        snr_b, snr_a, delta_snr = calculate_snr_improvement(clean_audio, noisy_audio, d_out_2, sr=sr)
        mos_2 = estimate_proxy_dnsmos(d_out_2, sr)
        
        results["scene_noisy"] = {
            "name": "严重加噪劣化",
            "snr_before_db": snr_b,
            "snr_after_db": snr_a,
            "delta_snr_db": delta_snr,
            "proxy_dnsmos": mos_2,
            "status": "PASS" if delta_snr >= 18.0 else "WARN"
        }
        print(f"  -> 信噪比改善量 (Delta SNR): {delta_snr:+.2f} dB (从 {snr_b}dB -> {snr_a}dB)")
        print(f"  -> 降噪后频谱纯净度:         OVRL={mos_2['MOS_OVRL']} (BAK 背景抑制: {mos_2['MOS_BAK']})\n")

        # ---------------------------------------------------------
        # 场景 3: 局部发闷与音色断层自愈测试 (Muffled Splicing Dropout)
        # ---------------------------------------------------------
        print("[评测场景 3] 局部拼接发闷与音色断层自愈测试 (Dropout Healing)...")
        clean_15 = generate_synthetic_clean_speech(duration=15.0, sr=sr)
        muffled_audio = np.copy(clean_15)
        idx_muff = slice(int(sr * 4.0), int(sr * 10.0)) # 4s~10s 持续 6 秒发闷拼接断层 (>=5s)
        sos_muff = signal.butter(2, 600.0, 'lp', fs=sr, output='sos')
        muffled_audio[idx_muff] = signal.sosfiltfilt(sos_muff, muffled_audio[idx_muff]) * 0.65 # 既发闷又掉电平
        
        muff_wav = os.path.join(temp_dir, "03_muffled_input.wav")
        out_3 = os.path.join(temp_dir, "03_muffled_enhanced_master.wav")
        sf.write(muff_wav, muffled_audio, sr, subtype='FLOAT')
        
        res_3 = process_audio(muff_wav, out_3, master_profile="adobe_studio", auto_repair_dropouts=True, denoise_engine="wiener")
        d_out_3, _ = sf.read(out_3, dtype='float32')
        
        # 测算 4s~10s 处的质心恢复情况
        fft_b = np.abs(np.fft.rfft(muffled_audio[idx_muff]))
        fft_a = np.abs(np.fft.rfft(d_out_3[idx_muff]))
        fr = np.fft.rfftfreq(len(muffled_audio[idx_muff]), 1/sr)
        c_b = float(np.sum(fr * fft_b**2) / (np.sum(fft_b**2) + 1e-12))
        c_a = float(np.sum(fr * fft_a**2) / (np.sum(fft_a**2) + 1e-12))
        delta_c = round(c_a - c_b, 1)
        
        results["scene_muffled"] = {
            "name": "局部拼接发闷断层",
            "centroid_before_hz": round(c_b, 1),
            "centroid_after_hz": round(c_a, 1),
            "centroid_recovery_gain_hz": delta_c,
            "auto_repair_status": res_3["signal_analyzer"].get("auto_timbre_repair_status", "unknown"),
            "status": "PASS" if (delta_c >= 50.0 and "repaired" in str(res_3["signal_analyzer"].get("auto_timbre_repair_status", ""))) else "WARN"
        }
        print(f"  -> 发闷区间谱质心恢复: {delta_c:+.1f} Hz (从 {c_b:.1f}Hz -> {c_a:.1f}Hz)")
        print(f"  -> 断层自愈链路判定:   {results['scene_muffled']['auto_repair_status']}\n")

        # ---------------------------------------------------------
        # 场景 4: 突发严重喷麦风压测试 (Severe 120Hz & 180Hz Plosive Burst)
        # ---------------------------------------------------------
        print("[评测场景 4] 突发 120Hz/180Hz 气流喷麦压制 A/B 净衰减测试 (Severe Plosive)...")
        plosive_audio = np.copy(clean_audio)
        burst120 = 1.2 * np.sin(2 * np.pi * 120 * t) * np.exp(-((t - 1.2) / 0.025)**2)
        burst180 = 1.0 * np.sin(2 * np.pi * 180 * t) * np.exp(-((t - 4.5) / 0.025)**2)
        plosive_audio += (burst120 + burst180).astype(np.float32)
        
        plo_wav = os.path.join(temp_dir, "04_plosive_input.wav")
        sf.write(plo_wav, plosive_audio, sr, subtype='FLOAT')
        
        # 运行开启去喷麦
        out_4 = os.path.join(temp_dir, "04_plosive_enhanced_master.wav")
        res_4 = process_audio(plo_wav, out_4, master_profile="adobe_studio", auto_deplosive=True, denoise_engine="wiener")
        d_out_4, _ = sf.read(out_4, dtype='float32')
        
        # 运行关闭去喷麦对照组 (严格度量 A/B 净衰减，扣除母带限幅增益贡献)
        out_4_nodeplo = os.path.join(temp_dir, "04_plosive_nodeplo.wav")
        res_4_nodeplo = process_audio(plo_wav, out_4_nodeplo, master_profile="adobe_studio", auto_deplosive=False, denoise_engine="wiener")
        d_out_4_nodeplo, _ = sf.read(out_4_nodeplo, dtype='float32')
        
        idx_p120 = slice(int(sr * 1.15), int(sr * 1.25))
        drop_nodeplo_120 = 20 * np.log10(np.max(np.abs(plosive_audio[idx_p120])) / (np.max(np.abs(d_out_4_nodeplo[idx_p120])) + 1e-12))
        drop_deplo_120 = 20 * np.log10(np.max(np.abs(plosive_audio[idx_p120])) / (np.max(np.abs(d_out_4[idx_p120])) + 1e-12))
        net_atten_120 = round(float(drop_deplo_120 - drop_nodeplo_120), 2)

        # 180Hz 叠加在强元音高潮处，用 155~205Hz 窄带 RMS 测算真实 A/B 净压制量（避免被元音基波与砖墙天花板掩盖）
        sos_180 = signal.butter(2, [155.0, 205.0], 'bandpass', fs=sr, output='sos')
        b180_on = signal.sosfiltfilt(sos_180, d_out_4)
        b180_off = signal.sosfiltfilt(sos_180, d_out_4_nodeplo)
        idx_p180 = slice(int(sr * 4.45), int(sr * 4.55))
        net_atten_180 = round(float(20 * np.log10(
            (np.sqrt(np.mean(b180_off[idx_p180]**2)) + 1e-12) / (np.sqrt(np.mean(b180_on[idx_p180]**2)) + 1e-12)
        )), 2)
        
        # 实测未受喷麦影响的人声段辅音损伤
        idx_vocal = slice(int(sr * 2.5), int(sr * 3.5))
        scale_factor = np.sqrt(np.mean(d_out_4**2)) / (np.sqrt(np.mean(plosive_audio**2)) + 1e-12)
        rms_vocal_clean = np.sqrt(np.mean(clean_audio[idx_vocal]**2) + 1e-12)
        rms_vocal_out = np.sqrt(np.mean(d_out_4[idx_vocal]**2) + 1e-12)
        consonant_damage_db = round(abs(float(20 * np.log10(rms_vocal_out / (rms_vocal_clean * scale_factor + 1e-12)))), 2)
        
        results["scene_plosive"] = {
            "name": "120Hz/180Hz 气流喷麦",
            "burst_attenuation_db": round(float(drop_deplo_120), 2),
            "net_deplosive_atten_db": net_atten_120,
            "net_deplosive_atten_180hz_db": net_atten_180,
            "consonant_damage_db": consonant_damage_db,
            "status": "PASS" if (net_atten_120 >= 4.0 and net_atten_180 >= 2.0) else "WARN"
        }
        print(f"  -> 120Hz 喷麦脉冲净衰减 (A/B):      {net_atten_120:.2f} dB (标准: >= 4.0 dB)")
        print(f"  -> 180Hz 窄带脉冲净衰减 (A/B):      {net_atten_180:.2f} dB (标准: >= 2.0 dB)")
        print(f"  -> 实测人声辅音损伤:                {consonant_damage_db:.2f} dB\n")

        # ---------------------------------------------------------
        # 场景 5: 可修复中度硬件硬削波测试 (Repairable ADC Hard Clipping)
        # ---------------------------------------------------------
        print("[评测场景 5] 硬件硬削波自动检测、adeclip 修复与重构误差缩减测试 (Hard Clipping)...")
        t_clip = np.linspace(0, 4.0, int(sr * 4.0), endpoint=False)
        h_clip = np.zeros_like(t_clip)
        for h in range(1, 12):
            h_clip += (1.0 / (h ** 0.8)) * np.sin(2 * np.pi * 150 * h * t_clip)
        # 构造局部波峰轻中度截顶 (削波样点占比 < 5%，属于可修复硬削波，真实触发主链路 adeclip)
        burst_env = 0.55 + 0.90 * np.exp(-((t_clip - 1.0) / 0.18)**2) + 0.90 * np.exp(-((t_clip - 2.8) / 0.18)**2)
        ref_audio = ((h_clip / np.max(np.abs(h_clip))) * burst_env).astype(np.float32)
        clipped_audio = np.clip(ref_audio, -0.999, 0.999)
        clip_wav = os.path.join(temp_dir, "05_clipped_input.wav")
        sf.write(clip_wav, clipped_audio, sr, subtype='FLOAT')
        
        is_c_in, runs_in, _ = detect_hard_clipping_runs(clipped_audio, sr=sr)
        
        # 开启去削波母带，确认主链路真实启用了 adeclip
        out_5 = os.path.join(temp_dir, "05_clipped_enhanced_master.wav")
        res_5 = process_audio(clip_wav, out_5, master_profile="adobe_studio", auto_declip=True, denoise_engine="wiener")
        d_out_5, _ = sf.read(out_5, dtype='float32')
        is_c_out, runs_out, _ = detect_hard_clipping_runs(d_out_5, sr=sr)
        adeclip_triggered = bool(res_5["operations"].get("auto_declip_applied", False))
        
        # 测算 Pre-DSP 去削波阶段的波形重构误差缩减率
        ffmpeg_bin = find_binary("ffmpeg")
        ow_filter_dec = os.path.join(temp_dir, "05_filter_adeclip.wav")
        subprocess.run([ffmpeg_bin, "-y", "-i", clip_wav, "-af", "adeclip=w=55:o=75:a=8:t=10,volume=-3dB", ow_filter_dec], capture_output=True, check=True)
        d_fdec, _ = sf.read(ow_filter_dec, dtype='float32')
        
        ow_filter_nodec = os.path.join(temp_dir, "05_filter_nodeclip.wav")
        subprocess.run([ffmpeg_bin, "-y", "-i", clip_wav, "-af", "volume=-3dB", ow_filter_nodec], capture_output=True, check=True)
        d_fnodec, _ = sf.read(ow_filter_nodec, dtype='float32')
        
        clip_mask = np.abs(ref_audio) >= 0.999
        alpha_dec = np.sum(d_fdec * ref_audio) / np.sum(d_fdec**2)
        alpha_nodec = np.sum(d_fnodec * ref_audio) / np.sum(d_fnodec**2)
        
        mse_dec = float(np.mean((d_fdec * alpha_dec - ref_audio)[clip_mask]**2))
        mse_nodec = float(np.mean((d_fnodec * alpha_nodec - ref_audio)[clip_mask]**2))
        mse_reduction_pct = round(float(max(0.0, (1.0 - mse_dec / (mse_nodec + 1e-12)) * 100.0)), 1)
        
        results["scene_clipping"] = {
            "name": "硬件方波硬削波",
            "clipping_runs_before": runs_in,
            "clipping_runs_after": runs_out,
            "auto_declip_applied": adeclip_triggered,
            "mse_reduction_pct": mse_reduction_pct,
            "cleared_pct": 100.0 if runs_out == 0 else round((1 - runs_out / max(1, runs_in)) * 100, 1),
            "status": "PASS" if (adeclip_triggered and runs_out == 0 and mse_reduction_pct >= 20.0) else "WARN"
        }
        print(f"  -> 处理前截顶游程: {runs_in} 个, 主链路 adeclip 触发: {adeclip_triggered}")
        print(f"  -> 处理后残余削波游程: {runs_out} 个 (清零率: {results['scene_clipping']['cleared_pct']}%)")
        print(f"  -> 削波区波形重构误差缩减: {mse_reduction_pct}%\n")

        # ---------------------------------------------------------
        # 场景 6: DeepFilterNet3 神经网络深度降噪基准 (Neural Speech)
        # ---------------------------------------------------------
        fixture_candidates = []
        if speech_fixture:
            if not os.path.isfile(speech_fixture):
                raise FileNotFoundError(f"指定的真实人声夹具文件不存在: {speech_fixture}")
            fixture_candidates.append(speech_fixture)
        fixture_candidates.extend([
            os.path.join(_SCRIPT_DIR, "tests", "fixtures", "clean_speech_sample.flac"),
            os.path.join(_SCRIPT_DIR, "..", "tests", "fixtures", "clean_speech_sample.flac"),
            os.path.join(os.getcwd(), "tests", "fixtures", "clean_speech_sample.flac"),
            os.path.join(_SCRIPT_DIR, "..", "tests", "fixtures", "clean_speech_sample.wav"),
            os.path.join(os.getcwd(), "tests", "fixtures", "clean_speech_sample.wav")
        ])
        real_speech_path = next((p for p in fixture_candidates if p and os.path.exists(p)), None)
        print("[评测场景 6] DeepFilterNet3 神经网络深度降噪基准 (Neural Speech)...")
        if not real_speech_path:
            results["scene_neural_speech"] = {
                "name": "DeepFilterNet3 神经降噪",
                "fixture_source": None,
                "engine_used": "skipped",
                "status": "SKIP",
                "reason": "未提供真实人声样本 (请通过 --speech-fixture 指定真实人声 WAV/FLAC)"
            }
            print("  -> [SKIP] 未检测到真实人声测试样本（合成周期谐波会被 DFN3 判为非人声噪声）；如需验收神经降噪请传入 --speech-fixture <path>\n")
        else:
            real_clean, real_sr = sf.read(real_speech_path, dtype='float32')
            fixture_source = os.path.basename(real_speech_path)

            # 混入模拟环境底噪 (约 15dB SNR 的带噪录音，兼容单声道与立体声夹具)
            rng = np.random.RandomState(42)
            noise_bg = rng.normal(0, 0.035, size=real_clean.shape).astype(np.float32)
            noisy_real = real_clean + noise_bg
            noisy_wav = os.path.join(temp_dir, "06_real_speech_noisy_input.wav")
            out_6 = os.path.join(temp_dir, "06_real_speech_df3_master.wav")
            sf.write(noisy_wav, noisy_real, real_sr, subtype='FLOAT')

            import time
            t0 = time.time()
            try:
                res_6 = process_audio(
                    noisy_wav, out_6,
                    master_profile="adobe_studio",
                    target_lufs=-16.0,
                    denoise_engine="deepfilternet"
                )
                cost_s = time.time() - t0
                engine_used = res_6.get("denoise_engine_used") or res_6.get("operations", {}).get("denoise_engine_used", "unknown")
            except RuntimeError as e:
                res_6 = None
                cost_s = 0.0
                engine_used = f"unavailable ({e})"

            if res_6 is None or engine_used != "deepfilternet3":
                results["scene_neural_speech"] = {
                    "name": "DeepFilterNet3 神经降噪",
                    "fixture_source": fixture_source,
                    "engine_used": engine_used,
                    "status": "SKIP",
                    "reason": f"DeepFilterNet3 未就绪 ({engine_used})"
                }
                print("  -> [SKIP] DeepFilterNet3 未就绪，跳过神经网络基准判定\n")
            else:
                d_out_6, _ = sf.read(out_6, dtype='float32')
                rc_mono = np.mean(real_clean, axis=1) if real_clean.ndim > 1 else real_clean
                nr_mono = np.mean(noisy_real, axis=1) if noisy_real.ndim > 1 else noisy_real
                out6_mono = np.mean(d_out_6, axis=1) if d_out_6.ndim > 1 else d_out_6
                corr_before = calculate_envelope_correlation(rc_mono, nr_mono, real_sr)
                corr_after = calculate_envelope_correlation(rc_mono, out6_mono, real_sr)
                snr_b, snr_a, delta_snr = calculate_snr_improvement(rc_mono, nr_mono, out6_mono, sr=real_sr)
                dev_6 = res_6["metrics"]["after"]["deviation_from_target_lu"]
                tp_6 = res_6["metrics"]["after"]["true_peak_dbtp"]
                dur_6 = len(rc_mono) / real_sr
                rtf = round(cost_s / max(1e-6, dur_6), 3)
                mos_6 = estimate_proxy_dnsmos(out6_mono, real_sr)

                # 注意：由于防死寂保护护栏 (df_atten_lim=16dB + keep_ambience=0.05 + agate range=0.45)
                # 刻意保留自然环境底噪杜绝 -85dBFS 纯数字死寂，净 Delta SNR 门限设为 >= 15.0 dB
                is_pass = (corr_after >= 0.92 and delta_snr >= 15.0 and dev_6 <= 0.35 and tp_6 <= -1.4)
                results["scene_neural_speech"] = {
                    "name": "DeepFilterNet3 神经降噪",
                    "fixture_source": fixture_source,
                    "engine_used": engine_used,
                    "snr_before_db": snr_b,
                    "snr_after_db": snr_a,
                    "delta_snr_db": delta_snr,
                    "stoi_before": corr_before,
                    "envelope_correlation_stoi": corr_after,
                    "loudness_deviation_lu": dev_6,
                    "true_peak_dbtp": tp_6,
                    "real_time_factor_rtf": rtf,
                    "proxy_dnsmos": mos_6,
                    "status": "PASS" if is_pass else "WARN"
                }
                print(f"  -> 测试样本来源:       {fixture_source}")
                print(f"  -> 降噪引擎确认:       {engine_used}")
                print(f"  -> 信噪比改善量:       {delta_snr:+.2f} dB (从 {snr_b}dB -> {snr_a}dB, 护栏门限: >= 15.0 dB)")
                print(f"  -> 人声保真度 (STOI):  {corr_before} -> {corr_after} (标准: >=0.92)")
                print(f"  -> 目标响度偏差:       {dev_6} LU, TP: {tp_6} dBTP")
                print(f"  -> 神经推理实时比:     {rtf}x (耗时 {cost_s:.2f}s 处理 {dur_6:.1f}s 音频)")
                print(f"  -> 降噪后频谱纯净度:   OVRL={mos_6['MOS_OVRL']}\n")

        # ---------------------------------------------------------
        # 总结与报告输出
        # ---------------------------------------------------------
        summary_json = os.path.join(temp_dir, "benchmark_summary.json")
        if not auto_temp or keep_temp:
            with open(summary_json, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
        else:
            summary_json = None
            
        all_pass = all(v.get("status") == "PASS" for v in results.values())
        has_skip = any(v.get("status") == "SKIP" for v in results.values())
        
        print("================================================================================")
        print("                      声学评测综合汇总报告 (Summary Table)                      ")
        print("================================================================================")
        print(f"{'评测场景':<16} | {'核心声学指标改善':<34} | {'质量/安全':<24} | {'裁定'}")
        print("-" * 88)
        print(f"{'01 纯净基准人声':<16} | STOI 保真度: {results['scene_clean']['envelope_correlation_stoi']}                | 响度偏差: {results['scene_clean']['loudness_deviation_lu']} LU          | [{results['scene_clean']['status']}]")
        print(f"{'02 严重加噪劣化':<16} | Delta SNR: {results['scene_noisy']['delta_snr_db']:+.2f} dB                      | 代理 DNSMOS: {results['scene_noisy']['proxy_dnsmos']['MOS_OVRL']}         | [{results['scene_noisy']['status']}]")
        print(f"{'03 局部发闷断层':<16} | 质心提升: {results['scene_muffled']['centroid_recovery_gain_hz']:+.1f} Hz                   | 自愈判定: {results['scene_muffled']['auto_repair_status'][:14]} | [{results['scene_muffled']['status']}]")
        print(f"{'04 气流喷麦冲击':<16} | 120Hz:{results['scene_plosive']['net_deplosive_atten_db']}dB / 180Hz:{results['scene_plosive']['net_deplosive_atten_180hz_db']}dB         | 辅音损伤: {results['scene_plosive']['consonant_damage_db']} dB          | [{results['scene_plosive']['status']}]")
        print(f"{'05 方波硬削波':<16}   | 游程: {results['scene_clipping']['clipping_runs_before']} -> {results['scene_clipping']['clipping_runs_after']} (declip={results['scene_clipping']['auto_declip_applied']})    | 误差缩减: {results['scene_clipping']['mse_reduction_pct']}%          | [{results['scene_clipping']['status']}]")
        if "scene_neural_speech" in results:
            r_ns = results["scene_neural_speech"]
            if r_ns.get("status") == "SKIP":
                skip_note = "需 --speech-fixture 真实人声" if r_ns.get("fixture_source") is None else "DeepFilterNet3 未就绪"
                print(f"{'06 神经网络降噪':<16} | {skip_note:<34} | 跳过深度推理             | [{r_ns['status']}]")
            else:
                print(f"{'06 神经网络降噪':<16} | Delta SNR: {r_ns['delta_snr_db']:+.2f}dB / STOI: {r_ns['envelope_correlation_stoi']} | RTF: {r_ns['real_time_factor_rtf']}x, TP: {r_ns['true_peak_dbtp']}dB | [{r_ns['status']}]")
        print("================================================================================")
        if all_pass:
            print("  综合基准判定: [ALL PASS - 生产级卓越]")
        elif has_skip and all(v.get("status") == "PASS" for v in results.values() if v.get("status") != "SKIP"):
            print("  综合基准判定: [PASS (含未就绪跳过项)]")
        else:
            print("  综合基准判定: [WARN - 需关注]")
        if summary_json:
            print(f"  评测数据已保存至: {summary_json}\n")
        else:
            print("  临时测试文件已自动清理 (如需保留请加 --keep-temp 或 --output-dir)。\n")
        
        return {
            "status": "success" if (all_pass or (has_skip and all(v.get("status") == "PASS" for v in results.values() if v.get("status") != "SKIP"))) else "warning",
            "benchmark_dir": temp_dir if (not auto_temp or keep_temp) else None,
            "summary_file": summary_json,
            "results": results
        }
    finally:
        if auto_temp and not keep_temp and os.path.exists(temp_dir):
            shutil.rmtree(temp_dir, ignore_errors=True)

if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            try:
                _stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    parser = argparse.ArgumentParser(description="Audio Studio Master v7 客观声学评测基准套件")
    parser.add_argument("-o", "--output-dir", default=None, help="保存基准音频与 benchmark_summary.json 的目录")
    parser.add_argument("--keep-temp", action="store_true", help="保留自动创建的临时目录及试听文件")
    parser.add_argument("--speech-fixture", default=None, help="指定真实干净人声样本 (WAV/FLAC) 以启用场景 6 DeepFilterNet3 神经降噪评测")
    cli_args = parser.parse_args()
    out = run_benchmark_suite(output_dir=cli_args.output_dir, keep_temp=cli_args.keep_temp, speech_fixture=cli_args.speech_fixture)
    sys.exit(0 if out["status"] == "success" else 1)
