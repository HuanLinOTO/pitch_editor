# Pitch Editor - 修音软件

基于 PC-NSF-HiFiGAN 声码器的类似麦乐迪（Melodyne）的音高编辑软件。

## 功能特性

- 🎵 导入音频文件（WAV, MP3, FLAC）
- 🎹 Piano Roll 风格的音高可视化
- ✏️ 拖拽编辑音高
- 🔊 PC-NSF-HiFiGAN 声码器实时合成
- 📊 波形和频谱显示
- 🎛️ 参数调整（音高、共振峰、音量、声相）

## 安装

```bash
uv sync
```

## 运行

```bash
uv run python -m src.main
```

## 模型配置

将 PC-NSF-HiFiGAN 模型文件放置在 `models/` 目录下：
- `models/config.json`
- `models/model.ckpt`

## 技术栈

- PyQt6 - GUI 框架
- PyTorch - 深度学习
- librosa - 音频处理
- parselmouth - 基频提取
- PC-NSF-HiFiGAN - 声码器

## 许可证

模型权重遵循 CC BY-NC-SA 4.0 许可证，由 OpenVPI 社区提供。
