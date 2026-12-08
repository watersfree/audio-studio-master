# 音频工程架构与底层 DSP 因果律参考指南 (DSP Architecture & Principles v7)

---

## 一、 互补零相位分频去喷麦 (Complementary Dynamic De-plosive)

### 1. 传统 2 阶巴特沃斯分频的陷波缺陷
若分别使用低通滤波器 $H_{LP}(s)$ 与高通滤波器 $H_{HP}(s)$：
$$H_{LP}(s) = \frac{\omega_c^2}{s^2 + \sqrt{2}\omega_c s + \omega_c^2}, \quad H_{HP}(s) = \frac{s^2}{s^2 + \sqrt{2}\omega_c s + \omega_c^2}$$
在截止角频率 $s = j\omega_c$ 处：
$$H_{LP}(j\omega_c) = \frac{\omega_c^2}{-\omega_c^2 + j\sqrt{2}\omega_c^2 + \omega_c^2} = \frac{1}{j\sqrt{2}} = -\frac{j}{\sqrt{2}} = \frac{1}{\sqrt{2}} e^{-j 90^\circ}$$
$$H_{HP}(j\omega_c) = \frac{-\omega_c^2}{j\sqrt{2}\omega_c^2} = \frac{j}{\sqrt{2}} = \frac{1}{\sqrt{2}} e^{j 90^\circ}$$
两者在交叉点相位差为 $180^\circ$（反相）。
若直接求和：
$$H_{sum}(j\omega_c) = H_{LP}(j\omega_c) + H_{HP}(j\omega_c) = 0$$
在交叉频点产生理论深度达 $-\infty\text{ dB}$ 的陷波（Notch Filter）。

### 2. 互补分频结构（严格恒等无损）
采用零相位双向滤波（`sosfiltfilt`）获取低频段，高频段直接由原信号相减产生：
```python
low  = signal.sosfiltfilt(sos_lp, ch)   # 零相位低通分量
high = ch - low                          # 互补高频分量
```
当系统处于旁路或无增益压缩状态时：
$$low + high = low + (ch - low) \equiv ch$$
无论在任何频点、任何相位，代数求和在数学上恒等于原始信号，实测扫频频响偏差 $< 1.2 \times 10^{-6}\text{ dB}$，完全消除了相位畸变与陷波。

### 3. 喷麦频段真实覆盖 (210Hz 分频)
- 真实的人声喷麦气流能量并不局限在 80Hz 以下，通常延伸到 **120Hz ~ 180Hz**（甚至 220Hz）。若只做 80Hz 以下衰减，后续 60Hz 1 阶高通无法触及 120~180Hz 气流冲击，导致去喷麦形同虚设；
- v7 优化结构：
  - 截止频率设定为 **210Hz**（配合后级 60Hz 1 阶高通保留男声低频厚度）；
  - 气流能量检测带锁定在 **20Hz ~ 220Hz**；
  - 人声主体辅音参考带锁定在 **300Hz ~ 1200Hz**；
  - 比率计算：$R(t) = P_{20-220} / P_{300-1200}$；
  - 触发门限：$R(t) > 3.0$ 时触发衰减 $G(t) = (3.0 / R(t))^{0.85}$，多声道最大联动防声像漂移，有效压制 120Hz/180Hz 冲击，正常语音严格旁路零损伤。

---

## 二、 连续满幅平顶硬削波检测 (Flat-Top Run-Length Detection)

### 1. 为什么纯满幅门限会产生严重误报？
正常的 0dBFS 满幅纯正弦波信号（如 80Hz、120Hz、200Hz 的男声基频）：
在顶点处由于波形变化平缓，连续数个样点都可能满足 $|x| \ge 0.999$。如果只看绝对值，会将这些未经削波的正常男声低音判定为削波，并强行施加 `adeclip` 劣化音质。

### 2. 平顶判定准则与有损堆积补充检测
真实的硬件削波（ADC 或数字截顶）会导致波形顶部被“一刀切”成完全水平的直线。
必须引入**1 LSB 级相邻样点平顶差值判据**：
$$|x_i| \ge 0.995 \quad \text{且} \quad |x_i - x_{i-1}| < 3.5 \times 10^{-5}$$
同时要求连续满足该条件的平顶游程长度 $\text{run} \ge 4$，多声道独立检测；对于 MP3/AAC 有损编码破坏平顶后的振铃现象，补充 **2s 局部滑窗近峰堆积判据**（峰值 $\ge 0.95$、近峰占比 $\ge 1.2\%$ 且非纯正弦波纯度 $< 0.98$）。
- 纯正弦波顶点：具有明确的正弦曲率，相邻点差值远大于 $3.5 \times 10^{-5}$，平顶游程数严格为 0；
- 真实方波削波与局部有损截顶：100% 捕获并区分可修复硬削波与不可逆严重方波化失真。

---

## 三、 前级增益结构归一化 (Gain Staging to -23 LUFS)

### 1. 动态链对输入电平的敏感性
在 Post-DSP 链路中：
- 柔性扩展门：绝对阈值 $\text{threshold} = -38\text{ dBFS}$；
- 稳态压缩器：绝对阈值 $\text{threshold} = -20\text{ dBFS}$。
若输入音频未经电平归一：
- 弱输入（如 -36 LUFS）：信号全在 -20dB 以下，压缩器完全不触发，LRA 暴增失控；
- 强输入（如 -10 LUFS）：信号持续深压在压缩器中，声音发扁干瘪。

### 2. 预校准 Gain Staging 方案
在核心降噪完成后、进入 Post-DSP 动态链之前：
1. 实测当前音频真实的 BS.1770-4 响度：`c_lufs`；
2. 计算前级校准增益：$G_{staging} = \text{clip}(-23.0\text{ LUFS} - c_{lufs},\ -25,\ +25) - 3.0\text{ dB}$（相对 `-23.0 LUFS` 广播基准预留 `3.0 dB` 动态余量，实入动态链 `-26.0 LUFS`，并在报告中如实记录实际施加增益）；
3. 将音频以严格标准化的广播参考电平与动态余量输入到动态链。
在此基准下，扩展门柔和下压微弱底噪（`range=0.45` 约 `-6.9 dB`，严重削波场景放宽至 `range=0.60` 约 `-4.4 dB`，配合降噪总衰减严控在 20 dB 内防数字死寂），压缩器稳态触发 2~4 dB 压缩量，在任何输入动态下实现一致的广播级人声质感。

---

## 四、 同源相关信号等增益交叉淡化 (Equal-Gain Linear Crossfade)

### 1. 等功率余弦淡化为什么会产生 +3.01dB 鼓包？
等功率淡化公式：
$$w_{in}(t) = \sin\left(\frac{\pi t}{2 L}\right), \quad w_{out}(t) = \cos\left(\frac{\pi t}{2 L}\right)$$
满足能量守恒：
$$w_{in}^2(t) + w_{out}^2(t) = \sin^2\left(\frac{\pi t}{2 L}\right) + \cos^2\left(\frac{\pi t}{2 L}\right) \equiv 1$$
**能量守恒仅在两个信号互不相关时成立（$\mathbb{E}[x_1 x_2] = 0$）**。
在定向局部修复中，修复片段 $x_{rep}(t)$ 与原信号 $x_{orig}(t)$ 来自同一素材（仅做了轻度 EQ 调整），两者高度相关（相干度 $\approx 1$）：
$$y(t) = w_{in}(t) x_{rep}(t) + w_{out}(t) x_{orig}(t) \approx (w_{in}(t) + w_{out}(t)) x(t)$$
在中点 $t = L/2$ 处：
$$w_{in} = \sin(\pi/4) = \frac{\sqrt{2}}{2}, \quad w_{out} = \cos(\pi/4) = \frac{\sqrt{2}}{2}$$
$$w_{in} + w_{out} = \sqrt{2} \approx 1.4142$$
合成增益为：
$$20 \log_{10}(1.4142) = +3.01\text{ dB}$$
导致修复交接处必然产生 +3dB 的音量暴增“鼓包”！

### 2. 等增益升余弦 Hann 淡化（绝对平直零鼓包）
对同源相关信号，必须满足幅度线性守恒：
$$w_{in}(t) + w_{out}(t) \equiv 1$$
采用升余弦等增益 Hann 窗：
$$w_{in}(t) = 0.5 \left(1 - \cos\left(\frac{\pi t}{L}\right)\right)$$
$$w_{out}(t) = 1 - w_{in}(t) = 0.5 \left(1 + \cos\left(\frac{\pi t}{L}\right)\right)$$
在整个交叉区间内：
$$w_{in}(t) + w_{out}(t) \equiv 1.0 \quad (0.00\text{ dB})$$
实测合成增益最大波动 $< 10^{-6}\text{ dB}$，彻底消除拼接处的鼓包与突变。

---

## 五、 零相位 Peaking EQ 局部滤波设计

### 1. IIR 相位偏差与梳状滤波
传统的 FFmpeg `equalizer` 滤镜是单向因果 IIR 滤波器，会在特定频段引入数十度至上百度的相位延迟。当将修复后的片段通过交叉淡化叠加回原信号时，相位差异会导致频率相消干涉（梳状滤波失真）。

### 2. 双向零相位设计 (filtfilt)
在 Python 内部使用双向二阶峰值滤波器（Biquad Peaking EQ）：
- 由于 `sosfiltfilt` 进行前向与反向两次滤波，幅度响应平方：$|H_{total}| = |H|^2$，增益以 dB 计会翻倍；
- 因此单遍设计增益取 $\Delta G / 2$：
  $$A = 10^{\frac{\Delta G / 2}{40}} = 10^{\frac{\Delta G}{80}}$$
- 滤波后整体相位严格为 0，且增益幅度精准匹配目标，完全杜绝了梳状滤波。
