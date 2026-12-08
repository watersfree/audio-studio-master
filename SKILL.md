---
name: audio-studio-master
description: "生产级语音、播客与短视频音频全自动声学诊断、母带处理与定向修复工作流。涵盖全音频秒级变点诊断、音色断层与沉闷段定位、自适应参考段抽取、交互式 HTML 报告生成、增益结构归一化、两遍渲染 BS.1770-4 响度闭环、互补零相位去喷麦 (覆盖 120~180Hz 气流)、平顶游程硬削波修复与等增益无感交叉淡化。当用户需要处理播客母带、人声增强、去喷麦杂音、声音发闷断层修复、音量平衡或音频声学质量诊断时使用。"
---

# 生产级语音与播客母带处理工作流 (Audio Studio Master v7)

本 Skill 收敛了 iZotope RX 8、Waves Clarity VX、Adobe Podcast Enhance 与剪映核心音频引擎（`audioeffect.dll` / `SAMICore`）的工业级工程经验，提供覆盖 **全自动声学特征时间线扫描 → 变点检测与双向音色断层定位 → 交互式 HTML 报告生成 (点播/波形/热力条) → 听审确认闭环 (--issues) → 自适应零相位频谱匹配修复 / 前级增益结构归一化 + 全局两遍响度母带闭环** 的端到端管线。

---

## 一、 核心工作流：诊断先行、增益结构与闭环母带

遇到任何音频处理任务，**严禁未经诊断直接盲目全轨施加破坏性滤镜**。遵循科学声学因果律：

```
                      [输入音频 / 视频素材]
                                │
               ┌────────────────┴────────────────┐
               ▼                                 ▼
   [全自动声学诊断 (--diagnose)]         [快速指标探测 (--analyze-only)]
   - 2s 窗/50ms 瞬态特征时间线抽取       - 快速查看 LUFS、True Peak、F0
   - 变点检测 (find_splices)
   - 稳健统计识别音色断层/长停顿/平顶削波
               │
   ┌───────────┴────────────────────────┐
   ▼                                    ▼
[核心产物输出]                      [试听切片导出 (--export-clips)]
- 交互式 HTML 报告 (内嵌波形/点播)  - 截取前后各 5s 独立切片
- 结构化 issues.json                - 便于逐条盲听确认
               │
               ▼
     [人工听审确认 / 闭环回路 (--issues confirmed_issues.json)]
               │
               ▼
   [全局母带增强 (Standard Flow，唯一默认输出)]
   - Pre-DSP: 210Hz 互补去喷麦 (覆盖 120~180Hz 气流) + 60Hz 1 阶高通低频保真 + 严重削波安全旁路 adeclip + 断层自愈
   - 核心降噪: DFN3 神经降噪与时变维纳降噪双引擎 (严重削波直通维纳降噪防发闷与算力浪费，内置声学保真级联回退)
   - 增益结构 (Gain Staging): 动态链前线性归一化到 -23 LUFS 广播参考电平
   - Post-DSP: 柔性扩展门 (range=0.45 约 -6.9dB，严重削波 0.60 约 -4.4dB 留足停顿余量) + 四重护栏自适应 EQ + 稳态压缩器 + 温和去齿音 (i=0.25) + 16.5kHz 1 阶低通
   - 两遍渲染 BS.1770-4 响度闭环与零延迟真峰值限制 (常态偏差 <= 0.35 LU，无损通常 <= 0.15 LU，极限峰均比如实报告)
   - 唯一默认交付产物：[basename]_enhanced_master.[ext]
               │
               ▼ (仅在用户显式要求时输出)
   [定向修复版中间件 (--export-repaired / --repair)]
   - 仅修复局部断层与削波 (自适应参考段抽取 + 零相位 EQ + 150ms 等增益交叉淡化)
   - 交付产物：[basename]_repaired.[ext] (适配 wav/mp3/m4a/flac 及视频无损直通)
```

---

## 二、 命令行操作指南

核心脚本位于本 Skill 的 `scripts/` 目录（以下命令默认在 Skill 根目录执行）：
- 核心母带处理流水线：[audio_enhancer.py](scripts/audio_enhancer.py)
- 诊断与定向修复引擎：[diagnose_engine.py](scripts/diagnose_engine.py)
- 回归测试与客观基准：[test_regression.py](scripts/test_regression.py) / [evaluate_benchmarks.py](scripts/evaluate_benchmarks.py)

运行前置依赖：Python 3.9+、FFmpeg/FFprobe（在 `PATH` 中）、`numpy` / `scipy` / `soundfile`（可选安装 `deepfilternet` 开启神经降噪）。

### 1. 全自动声学诊断与切片导出 (`--diagnose` / `--export-clips`)
在处理前全量扫描音频，定位所有声学瑕疵与拼接断层：
```bash
# 仅执行全量诊断（自动生成自包含交互式 HTML 报告与 issues.json，默认绝不生成冗余 DAW 标记文件）
python scripts/audio_enhancer.py input.mp3 --diagnose

# 诊断的同时，自动切出所有严重/中等问题点前后 5s 的独立试听音频片段（存放于 ./input_clips/）
python scripts/audio_enhancer.py input.mp3 --diagnose --export-clips

# 若调音师确需在外部工作站精剪，可显式指定导出 Audacity/Reaper 标记：
python scripts/audio_enhancer.py input.mp3 --diagnose --export-daw-markers
```

### 2. 全局母带自适应增强 (唯一默认交付规格)
系统处理音频/视频时，**默认只输出广播母带版 (`_enhanced_master`)**。
若素材中检出局部拼接发闷等音色断层或削波，母带链路 Pre-DSP 阶段会自动完成自适应频谱匹配与样条平滑，且内部运行走内存诊断模式，绝不在输入目录写多余中间文件：
```bash
# 默认自适应短视频/播客标准，原画 -c:v copy 瞬间封装，绝对音画同步
python scripts/audio_enhancer.py input.mp4

# 指定电台大振膜广播母带规格 (-16 LUFS, TP -1.5dBTP)
python scripts/audio_enhancer.py input.mp3 --profile adobe_studio       # 播客电台大振膜标准 (-16 LUFS, TP -1.5dBTP)
python scripts/audio_enhancer.py input.mp4 --profile jianyin_standard   # 短视频高冲击力标准 (-12 LUFS, TP -1.0dBTP)
python scripts/audio_enhancer.py input.mp3 --delivery podcast_stream    # 播客极速分发规格 (64k 单声道 MP3，亦支持视频直转)

# 开启箱体浑浊感陷波
python scripts/audio_enhancer.py input.mp4 --notch-380
```

### 3. 定向局部修复与听审回路 (`--repair` / `--issues`)
定向修复版 (`_repaired`) **仅在用户显式提出要求**（如“仅修补局部发闷段，不改变其余音轨”）时输出：
```bash
# 仅执行局部修复并导出 _repaired 文件
python scripts/audio_enhancer.py input.mp3 --repair --qc -o input_repaired.mp3

# 听审回路：基于 HTML 报告导出或人工确认后的 confirmed_issues.json (兼容数组与对象格式) 进行精准靶向修复
python scripts/audio_enhancer.py input.mp3 --repair --issues confirmed_issues.json -o input_repaired.mp3

# 或在执行全局母带增强的同时，额外保留并导出定向修复版：
python scripts/audio_enhancer.py input.mp3 --export-repaired
```

### 4. 双降噪引擎调度与自适应语音 EQ (`--denoise-engine` / `--adaptive-eq`)
系统内置 DeepFilterNet3 神经降噪与原生时变维纳滤波双引擎体系：
```bash
# 自动探测降噪引擎 (优先使用 DeepFilterNet3，未安装时平滑回退至时变维纳滤波)
python scripts/audio_enhancer.py input.mp3 --denoise-engine auto

# 显式使用原生维纳滤波降噪 (零第三方重依赖，低算力开销)
python scripts/audio_enhancer.py input.mp3 --denoise-engine wiener --denoise-strength 1.2

# 开启/关闭自适应语音 EQ (基于 LTAS 长时平均谱对比大振膜电台曲线，默认开启)
python scripts/audio_enhancer.py input.mp3 --adaptive-eq
python scripts/audio_enhancer.py input.mp3 --no-adaptive-eq
```

### 5. 回归验证与客观声学基准套件 (`test_regression.py` / `evaluate_benchmarks.py`)
验证修改或环境部署是否完整通过全部声学约束与 6 大场景客观基准：
```bash
# 运行 17 项回归验收测试
python scripts/test_regression.py

# 运行 6 大场景客观声学基准套件 (默认自动清理临时文件；如需保留结果加 --keep-temp 或 -o ./bench_out)
python scripts/evaluate_benchmarks.py
```
- **评测场景 1**：纯净语音无损通透度与保真度（STOI 包络保真度 $\ge 0.95$、响度偏差 $\le 0.35\text{ LU}$）
- **评测场景 2**：非平稳加噪抑制与动态信噪比提升（$\Delta\text{SNR} \ge 18.0\text{ dB}$）
- **评测场景 3**：局部拼接发闷与音色断层自愈（谱质心提升 $\ge 50.0\text{ Hz}$、断层成功自愈）
- **评测场景 4**：突发 120Hz/180Hz 严重气流喷麦 A/B 净压制（120Hz $\ge 4.0\text{ dB}$、180Hz 窄带 $\ge 2.0\text{ dB}$、辅音低损伤）
- **评测场景 5**：可修复硬件硬削波主链路 `adeclip` 触发与清零（平顶截顶游程 100% 清零、波形重构 MSE 缩减 $\ge 20\%$）
- **评测场景 6**：DeepFilterNet3 神经网络降噪（护栏约束下 $\Delta\text{SNR} \ge 15.0\text{ dB}$、STOI $\ge 0.92$、响度偏差 $\le 0.35\text{ LU}$；开源包不含第三方人声夹具，需通过 `--speech-fixture <path>` 提供真实人声样本，未提供或未安装依赖时自动跳过）

### 6. 智能首尾静音裁切 (`--trim-silence`)
- **默认状态**：音频与视频均**不裁切**，时长完全保持原素材一致，视频原画采用 `-c:v copy` 无损秒级直通；
- **用户显式指定 `--trim-silence`**：
  - 音频：基于高精度 VAD 边界截断首尾空白，保留 **150ms 头呼吸垫与 250ms 尾呼吸垫**，自动过滤开头/结尾 <1.5s 孤立杂音；
  - 视频：双流同步精确裁剪（输入端施加同源 `-ss/-to`），采用 `-c:v libx264 -crf 18 -preset veryfast` 确保音画同帧毫秒级严密对齐。

### 7. 多核多进程并发批处理 (`--jobs`)
```bash
python scripts/audio_enhancer.py "./audios/*.wav" -o "./output/" --jobs 4
```

---

## 三、 九大底层 DSP 约束与避坑准则

在修改代码或调整处理参数时，必须严格遵守以下声学因果律（详见 [DSP 因果律与架构参考](references/dsp-architecture.md)）：

1. **210Hz 互补零相位分频去喷麦与瞬态气流风压检测 (Complementary De-plosive & Transient Puff)**：
   - 严禁用两组独立 2 阶巴特沃斯 LP 与 HP 交叉分频，其相位差 180° 会在交叉频点对消（产生陷波失真）；
   - 必须采用互补结构：`low = sosfiltfilt(sos_lp, ch)`, `high = ch - low`，旁路时偏差 $\le 10^{-6}\text{ dB}$ 严格零损耗；
   - 分频点与动态检测带覆盖至 **210Hz**；诊断引擎严格要求 **次低频气流扰动带 (20~80Hz，隔离男声 85~160Hz 基频)、短时电平 $\ge -28\text{ dBFS}$ 与 50ms 短时子帧瞬态突变（相对中位数 $\ge 3.5$ 倍）**，彻底杜绝男声干净人声被整轨误判为严重喷麦。
2. **连续满幅平顶硬削波游程检测与原生单声道/立体声流式扫描 (Flat-Top & Sliding Lossy Run Detection)**：
   - 严禁把单点满幅 $\ge 0.999$ 判定为削波（会将 50Hz/80Hz/120Hz/200Hz 归一化纯正弦波严重误判）；
   - 采用 1 LSB 级平顶差值判据（$|\text{diff}| < 3.5\times 10^{-5}$，最小游程 $\text{run} \ge 4$），双声道分别检查；
   - 探查音频原生采样率与单/双声道解码，杜绝 FFmpeg 将单声道上混立体声施加 -3dB pan-law 衰减导致单声道 MP3/FLAC 削波漏检；
   - 针对 MP3/AAC 有损编码破坏平顶后的振铃现象，采用 **2s 局部滑窗近峰堆积判据**，确保长音频中局部 3 秒严重削波 100% 捕获，不被整片平均稀释；特征提取保持 22.05kHz 单声道低内存流转，削波检测采用原生流式分块扫描（Peak RAM < 15MB）。
3. **前级增益结构归一化 (Gain Staging to -23 LUFS)**：
   - 严禁将未经电平归一化的音频直接送入带有固定绝对阈值（门限 -38dB、压缩器 -20dB）的动态链（会导致弱输入压缩器不动作、强输入过度被压扁）；
   - 必须在降噪后、进入动态链前，先将音频线性归一化到 **-23.0 LUFS 广播参考电平**，使后续压缩器稳态触发 2~4dB 压缩量。
4. **两遍渲染响度闭环与零延迟砖墙限制 (Two-Pass Mastering with Zero-Latency Alimiter)**：
   - 严禁在 Post-DSP 之前测量响度并直接追加增益；
   - 第一遍将 Post-DSP 渲染为 32-bit float 音频；在成型音轨上实测 BS.1770-4 真实 LUFS，计算精准线性增益并配合 `alimiter=level=disabled:limit=ceiling:latency=1` 砖墙限制，补偿前瞻延迟，输出端 **严格 0 样点延迟（杜绝 5ms 音画跑偏）**；
   - 后验复测与真峰值回拉保护**一律从 32-bit float 无损 `post_dsp_wav` 源重新渲染**，迭代停止门限收紧至 0.15 LU，常态语音响度偏差严格控制在 $\le \pm 0.35\text{ LU}$ 以内（无损格式通常 $< \pm 0.15\text{ LU}$）；超大峰均比素材受限于真峰值保护如实报告，绝不虚标。
5. **等增益升余弦 Hann 交叉淡化 (w_in + w_out == 1)**：
   - 修复片段与原音频属于高度同源相关信号，严禁用等功率 $\sin/\cos$ 淡化（会在中点产生 **+3.01dB 音量鼓包**）；
   - 必须使用升余弦等增益 Hann 淡化：$w_{in}(t) = 0.5(1 - \cos(\pi t / L)), w_{out}(t) = 1 - w_{in}(t)$，全区间增益恒等于 1.0 (0 dB)。
6. **零相位 Peaking EQ 局部修复、0.25s 边界细化与分层自愈门禁**：
   - 定向修复区段采用 Python 内置 `signal.sosfiltfilt` 双向零相位滤波（单遍增益设为 $G/2$），彻底消除外部 FFmpeg IIR 滤波器的相位偏移与交叉淡化区的梳状滤波；
   - 变点时间采用窗口起点并配合 0.25s 局部频谱跳变细化（`refine_splice_boundary`），彻底消除 2s 分析窗带来的 1s 滞后；
   - 音色断层诊断采用**双层门禁**：诊断报告层采用宽松门限（包容中度发闷如 3.5k/5k 低通）供人工听审排查，母带自动自愈层严格限制在置信度 $\ge 0.90$ 的严重断层，杜绝正常语音自然音色起伏误施加 EQ。
7. **自适应健康段参考抽取 (Adaptive Reference Envelope)**：
   - 严禁写死 `1200~1500s` 参考段；
   - 必须自动扫描并排除所有已标记问题区间，在健康稳态有声段中提取中位 6 频段能量比与基准 RMS 作为靠拢目标。
8. **严重方波化削波分级判定与削波区喷麦抑制 (Severe Square-Wave Clipping & Plosive Suppression)**：
   - 当样点削波比例 $\ge 5\%$ 或有声段峰均比 (Crest Factor) $< 4.0\text{ dB}$（正常人声 9~15 dB，纯方波 0 dB）时，明确判定为“严重不可逆方波化失真”；波形顶部物理信息丢失，传统样条插值/adeclip 无法恢复原声，必须明确告警并建议回源重导或使用生成式 AI 补全 (VoiceFixer / Adobe Podcast Enhance)；
   - 诊断前先将电平归一化到 -23.0 LUFS 广播基准；在削波覆盖区域内严格抑制喷麦判定，彻底杜绝方波谐波失真误报为喷麦。
9. **停顿处衰减上限保护与语音 EQ 防线 (Pause Naturalness & Centroid Guardrail)**：
   - 降噪（DeepFilterNet 衰减上限限制在 16~20 dB，并混叠 `keep_ambience=0.05` 真实环境底噪）与向下扩展门（`range=0.45` 约 -6.9dB）联动，停顿处总衰减严格受限于 $\le 20\text{ dB}$，停顿底噪下限 $\ge -75\text{ dBFS}$，彻底杜绝 -85 dBFS 纯数字死寂与人声抽吸硬切；
   - 自适应 EQ 实施四重防线：1~4kHz 咬字清晰度衰减严禁超过 1.5 dB（严重削波下严禁负向衰减）；200~500Hz 温暖度提升受限且箱体频段只切不增；预期频谱重心下降严格受限于 $\le 12.0\%$，低通滤波器采用 1 阶柔和滚降（16.5kHz），保持 10kHz 以上自然通透与空气感。

---

## 四、 交付验收 QC 标准清单

处理交付的文件必须满足下列全部标准：

- [ ] **响度精度**：最终文件实际 Integrated LUFS 与目标响度（-12.0 或 -16.0）在常态语音下偏差 $\le \pm 0.35\text{ LU}$（无损格式通常 $< \pm 0.15\text{ LU}$；受限于有损编码 1.0 dB 余量与真峰值天花板的素材如实记录真实 LUFS 与饱和状态，绝不虚标）。
- [ ] **真峰值安全**：True Peak 严格受限于 `-1.0 dBTP`（短视频）或 `-1.5 dBTP`（播客），绝无正真峰爆音。
- [ ] **削波清零**：硬削波平顶游程数完全清零，波形截顶毛刺完全平滑。
- [ ] **去喷麦实效**：120Hz 与 180Hz 气流冲击有效压制 $\ge 3.0\text{ dB}$，主频段辅音零损伤。
- [ ] **频谱重心防发闷**：处理后频谱重心变化率 $\Delta\text{Centroid} \ge -15.0\%$，严防音色严重发沉发闷。
- [ ] **咬字清晰度保护**：1~4kHz 语音辨识频带能量变化 $\ge -2.5\text{ dB}$，辅音与齿音辨识度完整。
- [ ] **停顿自然度与底噪下限**：相对停顿衰减量 $\le 23.5\text{ dB}$，停顿处电平 $\ge -75\text{ dBFS}$，彻底消除数字死寂。
- [ ] **音轨编码码率保持**：视频 AAC 音轨码率保持 $\ge 320\text{ kbps}$（或不低于原片码率），避免二次有损音质劣化。
- [ ] **音画同步（视频）**：默认保持原始时间戳与全部字幕/元数据轨；裁切模式下音画同源裁剪，毫秒级绝对同帧。
- [ ] **无抽吸与无鼓包**：停顿处保持自然平滑噪底，局部修复段无缝过渡，无 +3dB 鼓包，无点击音。
- [ ] **交付单一纯净**：默认只交付 **广播母带版 (`_enhanced_master`)**，局部音色断层自愈已融入母带前置信号流；定向修复版 (`_repaired`) 仅在用户显式要求时输出，杜绝生成冗余中间文件造成目录混乱。
