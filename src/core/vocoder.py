"""PC-NSF-HiFiGAN Vocoder wrapper."""

import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from typing import Tuple, Optional
from torch.nn import Conv1d, ConvTranspose1d
from torch.nn.utils import weight_norm, remove_weight_norm

from ..utils.constants import SAMPLE_RATE, HOP_SIZE, NUM_MELS


# Vocoder model components
LRELU_SLOPE = 0.1


def init_weights(m, mean=0.0, std=0.01):
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        m.weight.data.normal_(mean, std)


def get_padding(kernel_size, dilation=1):
    return int((kernel_size * dilation - dilation) / 2)


class AttrDict(dict):
    def __init__(self, *args, **kwargs):
        super(AttrDict, self).__init__(*args, **kwargs)
        self.__dict__ = self


class ResBlock1(torch.nn.Module):
    def __init__(self, h, channels, kernel_size=3, dilation=(1, 3, 5)):
        super(ResBlock1, self).__init__()
        self.h = h
        self.convs1 = nn.ModuleList([
            weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=dilation[0],
                               padding=get_padding(kernel_size, dilation[0]))),
            weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=dilation[1],
                               padding=get_padding(kernel_size, dilation[1]))),
            weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=dilation[2],
                               padding=get_padding(kernel_size, dilation[2])))
        ])
        self.convs1.apply(init_weights)

        self.convs2 = nn.ModuleList([
            weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=1,
                               padding=get_padding(kernel_size, 1))),
            weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=1,
                               padding=get_padding(kernel_size, 1))),
            weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=1,
                               padding=get_padding(kernel_size, 1)))
        ])
        self.convs2.apply(init_weights)

    def forward(self, x):
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = F.leaky_relu(x, LRELU_SLOPE)
            xt = c1(xt)
            xt = F.leaky_relu(xt, LRELU_SLOPE)
            xt = c2(xt)
            x = xt + x
        return x

    def remove_weight_norm(self):
        for l in self.convs1:
            remove_weight_norm(l)
        for l in self.convs2:
            remove_weight_norm(l)


class ResBlock2(torch.nn.Module):
    def __init__(self, h, channels, kernel_size=3, dilation=(1, 3)):
        super(ResBlock2, self).__init__()
        self.h = h
        self.convs = nn.ModuleList([
            weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=dilation[0],
                               padding=get_padding(kernel_size, dilation[0]))),
            weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=dilation[1],
                               padding=get_padding(kernel_size, dilation[1])))
        ])
        self.convs.apply(init_weights)

    def forward(self, x):
        for c in self.convs:
            xt = F.leaky_relu(x, LRELU_SLOPE)
            xt = c(xt)
            x = xt + x
        return x

    def remove_weight_norm(self):
        for l in self.convs:
            remove_weight_norm(l)


class SineGen(torch.nn.Module):
    def __init__(self, samp_rate, harmonic_num=0, sine_amp=0.1, noise_std=0.003, voiced_threshold=0):
        super(SineGen, self).__init__()
        self.sine_amp = sine_amp
        self.noise_std = noise_std
        self.harmonic_num = harmonic_num
        self.dim = self.harmonic_num + 1
        self.sampling_rate = samp_rate
        self.voiced_threshold = voiced_threshold

    def _f02uv(self, f0):
        uv = torch.ones_like(f0)
        uv = uv * (f0 > self.voiced_threshold)
        return uv

    def _f02sine(self, f0, upp):
        rad = f0 / self.sampling_rate * torch.arange(1, upp + 1, device=f0.device)
        rad2 = torch.fmod(rad[..., -1:].float() + 0.5, 1.0) - 0.5
        rad_acc = rad2.cumsum(dim=1).fmod(1.0).to(f0)
        rad += F.pad(rad_acc[:, :-1, :], (0, 0, 1, 0))
        rad = rad.reshape(f0.shape[0], -1, 1)
        rad = torch.multiply(rad, torch.arange(1, self.dim + 1, device=f0.device).reshape(1, 1, -1))
        rand_ini = torch.rand(1, 1, self.dim, device=f0.device)
        rand_ini[..., 0] = 0
        rad += rand_ini
        sines = torch.sin(2 * np.pi * rad)
        return sines

    @torch.no_grad()
    def forward(self, f0, upp):
        f0 = f0.unsqueeze(-1)
        sine_waves = self._f02sine(f0, upp) * self.sine_amp
        uv = (f0 > self.voiced_threshold).float()
        uv = F.interpolate(uv.transpose(2, 1), scale_factor=upp, mode='nearest').transpose(2, 1)
        noise_amp = uv * self.noise_std + (1 - uv) * self.sine_amp / 3
        noise = noise_amp * torch.randn_like(sine_waves)
        sine_waves = sine_waves * uv + noise
        return sine_waves


class SourceModuleHnNSF(torch.nn.Module):
    def __init__(self, sampling_rate, harmonic_num=0, sine_amp=0.1, add_noise_std=0.003, voiced_threshold=0):
        super(SourceModuleHnNSF, self).__init__()
        self.sine_amp = sine_amp
        self.noise_std = add_noise_std
        self.l_sin_gen = SineGen(sampling_rate, harmonic_num, sine_amp, add_noise_std, voiced_threshold)
        self.l_linear = torch.nn.Linear(harmonic_num + 1, 1)
        self.l_tanh = torch.nn.Tanh()

    def forward(self, x, upp):
        sine_wavs = self.l_sin_gen(x, upp)
        sine_merge = self.l_tanh(self.l_linear(sine_wavs))
        return sine_merge


class Generator(torch.nn.Module):
    def __init__(self, h):
        super(Generator, self).__init__()
        self.h = h
        self.num_kernels = len(h.resblock_kernel_sizes)
        self.num_upsamples = len(h.upsample_rates)
        self.mini_nsf = h.mini_nsf
        self.noise_sigma = getattr(h, 'noise_sigma', None)

        if h.mini_nsf:
            self.source_sr = h.sampling_rate / int(np.prod(h.upsample_rates[2:]))
            self.upp = int(np.prod(h.upsample_rates[:2]))
        else:
            self.source_sr = h.sampling_rate
            self.upp = int(np.prod(h.upsample_rates))
            self.m_source = SourceModuleHnNSF(sampling_rate=h.sampling_rate, harmonic_num=8)
            self.noise_convs = nn.ModuleList()

        self.conv_pre = weight_norm(Conv1d(h.num_mels, h.upsample_initial_channel, 7, 1, padding=3))

        resblock = ResBlock1 if h.resblock == '1' else ResBlock2
        self.ups = nn.ModuleList()
        self.resblocks = nn.ModuleList()
        ch = h.upsample_initial_channel

        for i, (u, k) in enumerate(zip(h.upsample_rates, h.upsample_kernel_sizes)):
            ch //= 2
            self.ups.append(weight_norm(ConvTranspose1d(2 * ch, ch, k, u, padding=(k - u) // 2)))
            for j, (k2, d) in enumerate(zip(h.resblock_kernel_sizes, h.resblock_dilation_sizes)):
                self.resblocks.append(resblock(h, ch, k2, d))
            if not h.mini_nsf:
                if i + 1 < len(h.upsample_rates):
                    stride_f0 = int(np.prod(h.upsample_rates[i + 1:]))
                    self.noise_convs.append(
                        Conv1d(1, ch, kernel_size=stride_f0 * 2, stride=stride_f0, padding=stride_f0 // 2))
                else:
                    self.noise_convs.append(Conv1d(1, ch, kernel_size=1))
            elif i == 1:
                self.source_conv = Conv1d(1, ch, 1)
                self.source_conv.apply(init_weights)

        self.conv_post = weight_norm(Conv1d(ch, 1, 7, 1, padding=3))
        self.ups.apply(init_weights)
        self.conv_post.apply(init_weights)

    def fastsinegen(self, f0):
        n = torch.arange(1, self.upp + 1, device=f0.device)
        s0 = f0.unsqueeze(-1) / self.source_sr
        ds0 = F.pad(s0[:, 1:, :] - s0[:, :-1, :], (0, 0, 0, 1))
        rad = s0 * n + 0.5 * ds0 * n * (n - 1) / self.upp
        rad2 = torch.fmod(rad[..., -1:].float() + 0.5, 1.0) - 0.5
        rad_acc = rad2.cumsum(dim=1).fmod(1.0).to(f0)
        rad += F.pad(rad_acc[:, :-1, :], (0, 0, 1, 0))
        rad = rad.reshape(f0.shape[0], 1, -1)
        sines = torch.sin(2 * np.pi * rad)
        return sines

    def forward(self, x, f0):
        if self.mini_nsf:
            har_source = self.fastsinegen(f0)
        else:
            har_source = self.m_source(f0, self.upp).transpose(1, 2)
        
        x = self.conv_pre(x)
        if self.noise_sigma is not None and self.noise_sigma > 0:
            x += self.noise_sigma * torch.randn_like(x)
        
        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, LRELU_SLOPE)
            x = self.ups[i](x)
            if not self.mini_nsf:
                x_source = self.noise_convs[i](har_source)
                x = x + x_source
            elif i == 1:
                x_source = self.source_conv(har_source)
                x = x + x_source
            xs = None
            for j in range(self.num_kernels):
                if xs is None:
                    xs = self.resblocks[i * self.num_kernels + j](x)
                else:
                    xs += self.resblocks[i * self.num_kernels + j](x)
            x = xs / self.num_kernels
        x = F.leaky_relu(x)
        x = self.conv_post(x)
        x = torch.tanh(x)
        return x

    def remove_weight_norm(self):
        for l in self.ups:
            remove_weight_norm(l)
        for l in self.resblocks:
            l.remove_weight_norm()
        remove_weight_norm(self.conv_pre)
        remove_weight_norm(self.conv_post)


class PCNSFHifiGAN:
    """
    PC-NSF-HiFiGAN Vocoder wrapper.
    
    This vocoder converts mel spectrogram + F0 to waveform,
    with pitch control capability.
    """
    
    def __init__(
        self,
        model_path: str | Path,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        """
        Initialize the vocoder.
        
        Args:
            model_path: Path to model checkpoint
            device: Device to run on
        """
        self.device = torch.device(device)
        self.model_path = Path(model_path)
        
        # Load config
        config_path = self.model_path.parent / "config.json"
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        self.config = AttrDict(config)
        self.sample_rate = config['sampling_rate']
        self.hop_size = config['hop_size']
        self.num_mels = config['num_mels']
        
        # Check if pitch-controllable
        self.pitch_controllable = config.get('pc_aug', False)
        
        # Load model
        self.model = Generator(self.config)
        
        # Load checkpoint
        ckpt = torch.load(self.model_path, map_location='cpu', weights_only=True)
        if 'generator' in ckpt:
            self.model.load_state_dict(ckpt['generator'])
        else:
            self.model.load_state_dict(ckpt)
        
        self.model = self.model.to(self.device)
        self.model.eval()
        self.model.remove_weight_norm()
        
        print(f"Loaded PC-NSF-HiFiGAN from {model_path}")
        print(f"  Sample rate: {self.sample_rate}")
        print(f"  Hop size: {self.hop_size}")
        print(f"  Num mels: {self.num_mels}")
        print(f"  Pitch controllable: {self.pitch_controllable}")
    
    @torch.no_grad()
    def infer(
        self,
        mel: np.ndarray,
        f0: np.ndarray,
    ) -> np.ndarray:
        """
        Generate waveform from mel spectrogram and F0.
        
        Args:
            mel: Mel spectrogram [T, num_mels] in log scale (natural log)
            f0: F0 values [T] in Hz
        
        Returns:
            Waveform [samples]
        """
        # Smooth F0 to avoid clicks at note boundaries
        f0_smooth = self._smooth_f0(f0)
        
        # Convert to tensor
        mel_tensor = torch.from_numpy(mel).float().unsqueeze(0).to(self.device)  # [1, T, mels]
        mel_tensor = mel_tensor.transpose(1, 2)  # [1, mels, T]
        
        f0_tensor = torch.from_numpy(f0_smooth).float().unsqueeze(0).to(self.device)  # [1, T]
        
        # Generate
        wav = self.model(mel_tensor, f0_tensor)
        wav = wav.squeeze(0).squeeze(0).cpu().numpy()
        
        return wav
    
    def _smooth_f0(self, f0: np.ndarray, smooth_frames: int = 3) -> np.ndarray:
        """
        Smooth F0 to avoid abrupt changes that cause clicks.
        
        Args:
            f0: F0 values [T] in Hz
            smooth_frames: Number of frames to smooth over
        
        Returns:
            Smoothed F0 values
        """
        f0_smooth = f0.copy()
        
        # First, interpolate unvoiced regions to avoid sudden 0->value transitions
        voiced = f0 > 0
        if not np.any(voiced):
            return f0_smooth
        
        # Find voiced indices
        voiced_indices = np.where(voiced)[0]
        
        # Linear interpolation for unvoiced regions
        f0_interp = np.interp(
            np.arange(len(f0)),
            voiced_indices,
            f0[voiced_indices]
        )
        
        # Keep original values for voiced, use interpolated for boundaries
        # Apply a small smoothing window at transitions
        f0_smooth = f0.copy()
        
        # Find transition points (voiced to unvoiced or unvoiced to voiced)
        voiced_int = voiced.astype(int)
        transitions = np.where(np.diff(voiced_int) != 0)[0]
        
        # Smooth around each transition
        for t in transitions:
            start = max(0, t - smooth_frames)
            end = min(len(f0), t + smooth_frames + 2)
            
            # Use interpolated values in transition region
            # But blend with original where voiced
            for i in range(start, end):
                if i < len(f0):
                    if f0[i] == 0:
                        # Unvoiced: use interpolated value (helps with phase continuity)
                        f0_smooth[i] = f0_interp[i]
                    else:
                        # Voiced: keep original but apply small median smoothing
                        window_start = max(0, i - 1)
                        window_end = min(len(f0), i + 2)
                        window = f0[window_start:window_end]
                        window_voiced = window[window > 0]
                        if len(window_voiced) > 0:
                            f0_smooth[i] = np.median(window_voiced)
        
        return f0_smooth.astype(np.float32)
    
    @torch.no_grad()
    def infer_with_pitch_shift(
        self,
        mel: np.ndarray,
        f0: np.ndarray,
        pitch_shift: float = 0.0,  # semitones
    ) -> np.ndarray:
        """
        Generate waveform with pitch shifting.
        
        Args:
            mel: Mel spectrogram [T, num_mels]
            f0: Original F0 values [T]
            pitch_shift: Pitch shift in semitones
        
        Returns:
            Waveform [samples]
        """
        # Shift F0
        if pitch_shift != 0:
            ratio = 2 ** (pitch_shift / 12)
            f0_shifted = f0 * ratio
            # Keep unvoiced regions as 0
            f0_shifted = np.where(f0 > 0, f0_shifted, 0)
        else:
            f0_shifted = f0
        
        return self.infer(mel, f0_shifted)


def load_vocoder(model_dir: str | Path) -> PCNSFHifiGAN:
    """
    Load vocoder from directory.
    
    Args:
        model_dir: Directory containing config.json and model.ckpt
    
    Returns:
        PCNSFHifiGAN instance
    """
    model_dir = Path(model_dir)
    model_path = model_dir / "model.ckpt"
    
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}")
    
    return PCNSFHifiGAN(model_path)
