"""
AFW-Fourmer: Adaptive Frequency-Domain Feature Weighting for Image Restoration

Converted from the submitted training notebook.
This file contains the implemented PyTorch model architecture, losses,
metrics, and training/evaluation utilities.

Expected dataset format:
    data/
      hazy/
      clear/
      noisy/
      original/
      low/
      high/
      rainy/
      rain_gt/

For a GitHub repository, keep datasets out of the repository and provide
dataset download/preparation instructions in README.md.
"""

import os
import random
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader


def get_amplitude_phase(x_fft):
    real = x_fft.real
    imag = x_fft.imag

    amplitude = torch.sqrt(real**2 + imag**2 + 1e-8)
    phase = torch.atan2(imag, real)

    return amplitude, phase

class MDTA(nn.Module):
    def __init__(self, channels, num_heads=4, window_size=8):
        super().__init__()
        assert channels % num_heads == 0, "channels must be divisible by num_heads"

        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.window_size = window_size

        self.norm = nn.LayerNorm(channels, eps=1e-6)

        self.q_conv = nn.Sequential(
            nn.Conv2d(channels, channels, 1, padding=0),
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        )
        self.k_conv = nn.Sequential(
            nn.Conv2d(channels, channels, 1, padding=0),
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        )
        self.v_conv = nn.Sequential(
            nn.Conv2d(channels, channels, 1, padding=0),
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        )

        self.out_conv = nn.Conv2d(channels, channels, 1, padding=0)

    def forward(self, x):
        B, C, H, W = x.shape
        ws = self.window_size
        nh = self.num_heads
        hd = self.head_dim

        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        x = x.permute(0, 3, 1, 2)

        q = self.q_conv(x)
        k = self.k_conv(x)
        v = self.v_conv(x)

        # Split into windows
        def window_partition(tensor):
            tensor = tensor.view(B, C, H // ws, ws, W // ws, ws)
            tensor = tensor.permute(0, 2, 4, 3, 5, 1)
            tensor = tensor.reshape(-1, ws * ws, C)
            return tensor

        q_windows = window_partition(q)
        k_windows = window_partition(k)
        v_windows = window_partition(v)

        # Split heads
        def split_heads(tensor):
            tensor = tensor.reshape(-1, ws * ws, nh, hd)
            return tensor.permute(0, 2, 1, 3)

        q = split_heads(q_windows)
        k = split_heads(k_windows)
        v = split_heads(v_windows)

        # Attention inside each window
        attn = torch.matmul(q, k.transpose(-2, -1))
        attn = attn / (hd ** 0.5)
        attn = torch.softmax(attn, dim=-1)
        out = torch.matmul(attn, v)

        out = out.permute(0, 2, 1, 3)
        out = out.reshape(-1, ws * ws, C)

        # Merge windows
        def window_reverse(tensor):
            tensor = tensor.reshape(B, H // ws, W // ws, ws, ws, C)
            tensor = tensor.permute(0, 5, 1, 3, 2, 4)
            tensor = tensor.reshape(B, C, H, W)
            return tensor

        out = window_reverse(out)
        out = self.out_conv(out)
        return out + x

class GFU(nn.Module):
    def __init__(self, channels, expansion=2):
        super().__init__()
        hidden_dim = channels * expansion

        # Normalization
        self.norm = nn.LayerNorm(channels, eps=1e-6)

        # Branch 1
        self.conv1_a = nn.Conv2d(channels, hidden_dim, kernel_size=1, padding=0)
        self.dwconv_a = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim)

        # Branch 2 (gating branch)
        self.conv1_b = nn.Conv2d(channels, hidden_dim, kernel_size=1, padding=0)
        self.dwconv_b = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim)

        # Output projection
        self.conv_out = nn.Conv2d(hidden_dim, channels, kernel_size=1, padding=0)

        self.activation = torch.sigmoid

    def forward(self, x):
        shortcut = x

        # Normalize
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        x = x.permute(0, 3, 1, 2)

        # Branch A
        a = self.conv1_a(x)
        a = self.dwconv_a(a)

        # Branch B (gate)
        b = self.conv1_b(x)
        b = self.dwconv_b(b)
        b = self.activation(b)

        # Gating (element-wise multiply)
        x = a * b

        # Final projection
        x = self.conv_out(x)

        # Residual connection
        return x + shortcut

class FourierSpatialInteraction(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        self.dwconv_real = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.dwconv_imag = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = x.float()

        # Get spatial size
        H = x.shape[2]
        W = x.shape[3]

        # FFT over spatial dims only
        fft = torch.fft.rfft2(x, dim=(-2, -1))

        real = fft.real
        imag = fft.imag

        real = self.relu(self.dwconv_real(real))
        imag = self.relu(self.dwconv_imag(imag))

        fft = torch.complex(real, imag)

        # Inverse FFT
        x_out = torch.fft.irfft2(fft, s=(H, W), dim=(-2, -1))

        return x_out

def conv1x1(channels):
    return nn.Conv2d(channels, channels, kernel_size=1, padding=0)


def conv3x3(channels):
    return nn.Conv2d(channels, channels, kernel_size=3, padding=1)


class FrequencyWeightingLayer(nn.Module):
    def __init__(self, in_channels):
        super().__init__()

        self.in_channels = in_channels

        # local refinement after inverse FFT
        self.conv1 = conv1x1(in_channels)
        self.conv3 = conv3x3(in_channels)

        # generates frequency/channel weights
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(in_channels, in_channels)

    def forward(self, x):
        # x : [B, C, H, W]
        B, C, H, W = x.shape

        
        # Generate channel frequency weights
   
        pooled = self.gap(x).view(B, C)
        weights = torch.sigmoid(self.fc(pooled))
        weights = weights.view(B, C, 1, 1)

     
        # FFT over spatial dimensions

        spectrum = torch.fft.fft2(x.to(torch.complex64), dim=(-2, -1))

      
        # Scale frequency spectrum
  
        scaled_spectrum = spectrum * weights.to(torch.complex64)


        # Inverse FFT

        out = torch.fft.ifft2(scaled_spectrum, dim=(-2, -1)).real

      
        # Local refinement
    
        out = self.conv1(out)
        out = self.conv3(out)

        return out

class FPEBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.spatial = FourierSpatialInteraction(channels)

        # Frequency-adaptive refinement added after Fourier spatial interaction
        self.freq_weight = FrequencyWeightingLayer(channels)

        self.attn = MDTA(channels)
        self.gfu = GFU(channels)
        self.merge = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x):
        xs = self.spatial(x)
        xs = self.freq_weight(xs)
        xs = self.gfu(xs)
        out = self.merge(xs)
        return x + out

class SupervisedAttentionBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()

        self.conv_img = nn.Conv2d(channels, 3, 3, padding=1)

        self.conv_attn = nn.Conv2d(3, channels, 1, padding=0)
        self.conv_feat = nn.Conv2d(channels, channels, 1, padding=0)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x, inp_img):
        # Resize input image to match feature size
        inp_resized = F.interpolate(inp_img, size=x.shape[-2:], mode="bilinear", align_corners=False)

        # Predicted image
        I_pred = self.conv_img(x)
        I_pred = I_pred + inp_resized

        # Attention from FEATURES (not RGB)
        attn = self.conv_attn(I_pred)
        attn = self.sigmoid(attn)

        feat = self.conv_feat(x)

        out = feat * attn
        out = out + x

        return out

class Downsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels * 2, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.ConvTranspose2d(channels, channels // 2, 2, stride=2)

    def forward(self, x):
        return self.conv(x)

class Fourmer(nn.Module):
    def __init__(self, base_dim=32):
        super().__init__()

        self.embed = nn.Conv2d(3, base_dim, 3, padding=1)

        # -------- Encoder: downsampling + SAFE residual attention --------
        self.down1 = Downsample(base_dim)
        self.down2 = Downsample(base_dim * 2)
        self.down3 = Downsample(base_dim * 4)
        self.down4 = Downsample(base_dim * 8)

        # Use attention only at deeper encoder stages
        self.enc_attn3 = MDTA(base_dim * 4)
        self.enc_attn4 = MDTA(base_dim * 8)

        # -------- Bottleneck --------
        self.middle = FPEBlock(base_dim * 16)

        # -------- Decoder --------
        self.up4 = Upsample(base_dim * 16)
        self.dec4 = FPEBlock(base_dim * 8)
        self.sab4 = SupervisedAttentionBlock(base_dim * 8)

        self.up3 = Upsample(base_dim * 8)
        self.dec3 = FPEBlock(base_dim * 4)
        self.sab3 = SupervisedAttentionBlock(base_dim * 4)

        self.up2 = Upsample(base_dim * 4)
        self.dec2 = FPEBlock(base_dim * 2)
        self.sab2 = SupervisedAttentionBlock(base_dim * 2)

        self.up1 = Upsample(base_dim * 2)
        self.dec1 = FPEBlock(base_dim)
        self.sab1 = SupervisedAttentionBlock(base_dim)

        self.out = nn.Conv2d(base_dim, 3, 3, padding=1)

    def forward(self, x):
        inp = x

        # -------- Encoder --------
        x1 = self.embed(x)

        x2 = self.down1(x1)

        x3 = self.down2(x2)
        x3 = x3 + 0.1 * self.enc_attn3(x3)

        x4 = self.down3(x3)
        x4 = x4 + 0.1 * self.enc_attn4(x4)

        x = self.down4(x4)

        # -------- Bottleneck --------
        x = self.middle(x)

        # -------- Decoder --------
        x = self.up4(x)
        x = x + x4
        x = self.dec4(x)
        x = self.sab4(x, inp)

        x = self.up3(x)
        x = x + x3
        x = self.dec3(x)
        x = self.sab3(x, inp)

        x = self.up2(x)
        x = x + x2
        x = self.dec2(x)
        x = self.sab2(x, inp)

        x = self.up1(x)
        x = x + x1
        x = self.dec1(x)
        x = self.sab1(x, inp)

        out = self.out(x)
        out = out + inp

        return torch.clamp(out, 0.0, 1.0)


# LOSS + METRIC

def fourier_loss(pred, gt):
    l1 = torch.mean(torch.abs(pred - gt))

    pred_fft = torch.fft.rfft2(pred, dim=(-2, -1))
    gt_fft   = torch.fft.rfft2(gt, dim=(-2, -1))

    loss_amp = torch.mean(torch.abs(torch.abs(pred_fft) - torch.abs(gt_fft)))

    return l1 + 0.05 * loss_amp


def psnr_metric(y_true, y_pred):
    mse = torch.mean((y_true - y_pred) ** 2, dim=(1, 2, 3))
    psnr = 10.0 * torch.log10(1.0 / torch.clamp(mse, min=1e-10))
    return torch.mean(psnr)

def charbonnier_loss(y_true, y_pred, epsilon=1e-3):
    diff = y_pred - y_true
    loss = torch.sqrt(torch.square(diff) + epsilon**2)
    return torch.mean(loss)

def total_loss(y_true, y_pred, alpha=0.1):
    l_char = charbonnier_loss(y_true, y_pred)
    l_freq = frequency_loss(y_true, y_pred)

    return l_char + alpha * l_freq

def frequency_loss(y_true, y_pred, epsilon=1e-3):
    # Convert to complex for FFT
    y_true_c = y_true.to(torch.complex64)
    y_pred_c = y_pred.to(torch.complex64)

    # Apply FFT
    fft_true = torch.fft.fft2(y_true_c, dim=(-2, -1))
    fft_pred = torch.fft.fft2(y_pred_c, dim=(-2, -1))

    diff = fft_pred - fft_true

    loss = torch.sqrt(torch.square(torch.abs(diff)) + epsilon**2)
    return torch.mean(loss)


def build_dataloaders(X_train, y_train, X_test, y_test, batch_size=16):
    X_train_tensor = torch.from_numpy(X_train).permute(0, 3, 1, 2)
    y_train_tensor = torch.from_numpy(y_train).permute(0, 3, 1, 2)
    X_test_tensor = torch.from_numpy(X_test).permute(0, 3, 1, 2)
    y_test_tensor = torch.from_numpy(y_test).permute(0, 3, 1, 2)

    train_ds = DataLoader(
        TensorDataset(X_train_tensor, y_train_tensor),
        batch_size=batch_size,
        shuffle=True,
        pin_memory=torch.cuda.is_available(),
    )
    test_ds = DataLoader(
        TensorDataset(X_test_tensor, y_test_tensor),
        batch_size=batch_size,
        shuffle=False,
        pin_memory=torch.cuda.is_available(),
    )
    return train_ds, test_ds


def train_model(model, train_ds, device, epochs=100, lr=5e-5):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = {"loss": [], "psnr_metric": []}

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        running_psnr = 0.0

        for x, y in train_ds:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad()
            preds = model(x)
            loss = total_loss(y, preds)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += loss.item()
            running_psnr += psnr_metric(y, preds).item()

        epoch_loss = running_loss / len(train_ds)
        epoch_psnr = running_psnr / len(train_ds)
        history["loss"].append(epoch_loss)
        history["psnr_metric"].append(epoch_psnr)

        print(
            f"Epoch {epoch + 1}/{epochs} - "
            f"loss: {epoch_loss:.4f} - psnr_metric: {epoch_psnr:.4f}"
        )

    return history


@torch.no_grad()
def evaluate_model(model, test_ds, device):
    model.eval()
    test_loss = 0.0
    test_psnr = 0.0

    for x, y in test_ds:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        preds = model(x)
        test_loss += total_loss(y, preds).item()
        test_psnr += psnr_metric(y, preds).item()

    loss = test_loss / len(test_ds)
    psnr = test_psnr / len(test_ds)

    print(f"Test loss: {loss:.4f}")
    print(f"Test PSNR: {psnr:.4f}")
    return loss, psnr


def save_checkpoint(model, path="checkpoints/afw_fourmer.pth"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)
    print(f"Saved model weights to: {path}")


def load_checkpoint(model, path, device=None):
    state = torch.load(path, map_location=device or "cpu")
    model.load_state_dict(state)
    return model


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    print("Model source loaded successfully.")
    print("Prepare X_train/y_train/X_test/y_test using your dataset pipeline,")
    print("then call build_dataloaders(), train_model(), and evaluate_model().")
