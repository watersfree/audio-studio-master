# Audio Studio Master

生产级语音、播客与短视频音频全自动声学诊断、母带处理与定向修复工具，同时提供标准的 **Agent Skill**（兼容 Claude Code、Antigravity、Codex、CC Switch 等）与独立命令行 CLI。

## 核心特性

- **诊断先行 + 交互式 HTML 听审闭环 (`--diagnose` / `--export-clips` / `--issues`)**
  - 2s 窗 / 50ms 瞬态特征扫描与滑动欧氏距离变点检测（含 0.25s 停顿吸附与频谱通量边界细化）。
  - 自动定位**音色断层（沉闷发暗 / 尖锐突变）**、**长停顿断层（含片尾静音）**、**硬削波截顶 / 不可逆方波化失真**、**突发气流喷麦**与**底噪/音乐阶跃**。
  - 生成自包含交互式 HTML 报告（分钟热力条、RMS/频谱质心/高频占比三曲线 Canvas、点播试听、勾选导出 `confirmed_issues.json`），直接回传 `--issues` 完成人工听审闭环。
- **双降噪引擎 + 声学防发闷自愈 (`--denoise-engine auto | deepfilternet | wiener`)**
  - 默认优先调用 **DeepFilterNet3** 神经网络降噪，未安装或触发发闷护栏时自动级联回退至原生 **时变非对称最小跟踪维纳滤波**（分声道独立底噪跟踪 + 多声道增益联动防声像漂移）。
  - 强制保留自然环境底噪（`keep_ambience=0.05`）与柔性扩展门（`range=0.45`，严重削波 `0.60`），彻底杜绝 `-85 dBFS` 数字死寂与人声抽吸。
- **严谨底层 DSP 因果律**
  - **210Hz 互补零相位分频去喷麦**（`low + high == ch`，旁路严格零陷波），有效压制 120Hz/180Hz 气流冲击且不伤人声辅音。
  - **1 LSB 级平顶游程 + 2s 有损滑窗峰值堆积削波检测**，干净低频正弦波 0 误报，严重不可逆方波自动分级告警并安全旁路 `adeclip`。
  - **前级增益结构归一化 (-23 LUFS)** + **四重护栏 LTAS 自适应语音 EQ** + **两遍渲染 BS.1770-4 响度闭环与零延迟砖墙限幅 (`alimiter latency=1`)**。
  - **局部零相位 Peaking EQ + 等增益升余弦 Hann 交叉淡化 (`w_in + w_out == 1`)**，消除拼接中点 `+3.01 dB` 鼓包与 IIR 梳状滤波。
- **全格式与视频友好**
  - 支持任意声道数（单声道 / 立体声 / 5.1 环绕声）与 `wav / mp3 / flac / m4a / aac / mp4 / mkv / mov / webm` 等格式。
  - 视频默认 `-c:v copy` 无损原画封装、保留字幕与元数据；支持 `--trim-silence` 同源音画同步裁剪，也支持视频直转纯音频或播客分发格式（`--delivery podcast_stream`）。
  - 内置多进程并发批处理（`--jobs`）与严格纯净的 `--json` 机器输出模式。

---

## 目录结构

```text
audio-studio-master/
├── SKILL.md                      # Agent Skill 指令定义与操作手册
├── references/
│   └── dsp-architecture.md       # 底层 DSP 数学推导与工程护栏参考
├── scripts/
│   ├── audio_enhancer.py         # 核心母带处理与 CLI 主入口
│   ├── diagnose_engine.py        # 声学诊断、HTML 报告与定向修复引擎
│   ├── test_regression.py        # 24 项自动化回归与安全边界测试套件
│   └── evaluate_benchmarks.py    # 6 大场景客观声学评测基准套件
├── requirements.txt              # 核心运行依赖（零重依赖，含原生维纳降噪）
├── requirements-neural.txt       # 可选 DeepFilterNet3 神经降噪依赖
└── LICENSE                       # MIT License
```

---

## 安装与环境依赖

### 1. 系统依赖

需安装 **Python 3.9+** 以及 **FFmpeg / FFprobe**（确保在系统 `PATH` 中）：

```bash
# macOS (Homebrew)
brew install ffmpeg

# Ubuntu / Debian
sudo apt-get install ffmpeg

# Windows (winget)
winget install Gyan.FFmpeg
```

### 2. Python 依赖

```bash
# 基础安装（包含原生时变维纳降噪与全部诊断/母带功能，轻量快速）
pip install -r requirements.txt

# 可选：启用 DeepFilterNet3 神经网络降噪
pip install -r requirements-neural.txt
```

### 3. 作为 Agent Skill 安装

将本仓库克隆或软链接到对应工具的 `skills/audio-studio-master` 目录即可：

```bash
# Antigravity (全局)
git clone https://github.com/watersfree/audio-studio-master.git ~/.gemini/config/skills/audio-studio-master

# Claude Code (全局)
git clone https://github.com/watersfree/audio-studio-master.git ~/.claude/skills/audio-studio-master

# 或放置于项目级 .agents/skills/audio-studio-master
```

---

## 快速上手 (CLI)

### 1. 声学诊断与听审切片

```bash
# 全量扫描并生成交互式 HTML 报告与 issues.json
python scripts/audio_enhancer.py input.mp3 --diagnose

# 同时导出严重/中等问题前后 5s 独立试听切片
python scripts/audio_enhancer.py input.mp3 --diagnose --export-clips

# 需要导入 Audacity / Reaper 精剪时，额外导出 DAW 标记文件
python scripts/audio_enhancer.py input.mp3 --diagnose --export-daw-markers
```

### 2. 一键广播母带处理（默认输出 `*_enhanced_master.<ext>`）

```bash
# 自适应预设（视频默认 -12 LUFS 原画直通；纯音频默认 -16 LUFS 电台质感）
python scripts/audio_enhancer.py input.mp4

# 指定播客电台预设 (-16 LUFS, TP -1.5 dBTP) 或短视频标准 (-12 LUFS, TP -1.0 dBTP)
python scripts/audio_enhancer.py input.mp3 --profile adobe_studio
python scripts/audio_enhancer.py input.mp4 --profile jianyin_standard

# 播客极速分发（64k 单声道 MP3，亦支持直接从视频提取输出）
python scripts/audio_enhancer.py input.mp4 --delivery podcast_stream

# 显式开启首尾智能静音裁切（保留 150ms 头 / 250ms 尾呼吸垫）或 380Hz 浑浊陷波
python scripts/audio_enhancer.py input.mp3 --trim-silence --notch-380

# 仅使用原生维纳滤波降噪 / 输出标准 JSON 供自动化流水线消费
python scripts/audio_enhancer.py input.mp3 --denoise-engine wiener --denoise-strength 1.2 --json
```

### 3. 人工听审闭环与定向局部修复

在 HTML 报告中勾选确认问题并点击「导出已确认问题 JSON」得到 `confirmed_issues.json` 后：

```bash
# 仅定向修复确认的问题区间，不改动其余正常片段，并输出前后 QC 对比
python scripts/audio_enhancer.py input.mp3 --repair --issues confirmed_issues.json --qc -o input_repaired.mp3

# 全局母带处理的同时额外导出一份定向修复中间件
python scripts/audio_enhancer.py input.mp3 --export-repaired
```

### 4. 多进程批量处理

```bash
python scripts/audio_enhancer.py "./podcasts/" -o "./dist/" --jobs 4
```

---

## 验证与客观评测基准

```bash
# 运行 24 项自动化回归测试（涵盖去喷麦、削波、Gain Staging、Hann 淡化、分块 OLA、多声道、HTML/路径安全、批量零碰撞与 JSON 纯净度等）
python scripts/test_regression.py

# 运行 6 大声学场景客观基准评测（未传真实人声夹具时场景 6 自动跳过；传 --speech-fixture <wav/flac> 可启用 DFN3 神经降噪基准）
python scripts/evaluate_benchmarks.py
```

更详细的 DSP 数学原理与工程护栏请参阅 [SKILL.md](SKILL.md) 与 [references/dsp-architecture.md](references/dsp-architecture.md)。

## License

[MIT](LICENSE) © 2026 watersfree
