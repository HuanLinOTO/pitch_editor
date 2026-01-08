# Stage 2: Audio Processing Pipeline

## 完成内容

本阶段完成了核心音频处理流水线的实现和验证。

### 实现的功能

1. **音频加载** (`src/core/audio_processor.py`)
   - 使用 soundfile 优先加载 WAV 文件（绕过 ffmpeg 依赖）
   - 支持自动重采样到目标采样率（44100 Hz）
   - 支持立体声转单声道

2. **梅尔频谱提取** (`src/core/audio_processor.py`)
   - 使用 librosa 提取 128 通道梅尔频谱
   - 参数匹配 PC-NSF-HiFiGAN 配置：
     - 采样率: 44100 Hz
     - FFT/窗口大小: 2048
     - 跳跃步长: 512
     - 梅尔频带: 128
     - 频率范围: 40-16000 Hz

3. **F0 音高提取** (`src/core/pitch_detector.py`)
   - 使用 parselmouth (Praat) 提取基频
   - F0 范围: 40-1600 Hz
   - 支持 voiced/unvoiced 掩码
   - 中值平滑去噪

4. **音符分割** (`src/core/pitch_detector.py`)
   - 基于 F0 连续性和稳定性分割音符
   - 过滤过短音符（<50ms）
   - 输出 MIDI 音高和时间范围

5. **Vocoder 合成** (`src/core/vocoder.py`)
   - 完整的 PC-NSF-HiFiGAN 实现
   - 支持音高偏移（半音为单位）
   - GPU 加速（自动检测）

### 测试结果

使用 `vocoders/wavs/gt_01.wav` 测试：

```
Audio loaded: 720991 samples, 44100 Hz, 16.35s
Mel spectrogram: (1409, 128)
F0 extraction: 1409 frames, 65.1% voiced, mean F0 = 787.5 Hz
Note segmentation: 66 notes detected
Vocoder synthesis: 721408 samples (16.36s)
```

### 输出文件

测试生成的音频文件位于 `.agent/tests/Stage2/outputs/`:
- `reconstructed.wav` - 原始重建
- `shifted_+4.wav` - 上移 4 半音
- `shifted_-4.wav` - 下移 4 半音

## 下一步计划 (Stage 3)

1. **实时音频播放**
   - 集成 sounddevice 或 PyAudio
   - 实现播放控制（播放/暂停/停止）
   - 支持位置跳转

2. **UI 功能完善**
   - 音符拖拽编辑
   - 实时 F0 曲线编辑
   - 选区操作

3. **项目保存/加载**
   - 定义项目文件格式
   - 保存编辑状态
   - 导出处理后的音频
