#!/usr/bin/env python
# coding: utf-8

import os
import glob
import argparse
import numpy as np
import PIL.Image as Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(os.cpu_count())
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Parametry musí přesně odpovídat tréninku v unet25d_night.py
Z_START = 22
Z_DIM = 20
PATCH_SIZE = 96
DATA_ROOT = '/home/sachavac/Documents/Valencia/Admeav/data/train'
WEIGHTS_PATH = 'best_unet25d.pth'


# %% Architektura modelu (shodná s unet25d_night.py)
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.fc(x)


class ResBlock(nn.Module):
    def __init__(self, in_c, out_c, dropout=0.0):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.SiLU(inplace=True),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv2d(out_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            SEBlock(out_c)
        )
        self.skip = nn.Conv2d(in_c, out_c, 1, bias=False) if in_c != out_c else nn.Identity()
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.conv(x) + self.skip(x))


class ResUNet25D(nn.Module):
    def __init__(self, in_layers):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_layers, 32, kernel_size=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            SEBlock(32, reduction=4)
        )
        self.enc1 = ResBlock(32, 32)
        self.enc2 = ResBlock(32, 64)
        self.enc3 = ResBlock(64, 128)
        self.bottleneck = ResBlock(128, 192, dropout=0.2)

        self.dec3 = ResBlock(192 + 128, 128)
        self.dec2 = ResBlock(128 + 64, 64)
        self.dec1 = ResBlock(64 + 32, 32)
        self.head = nn.Conv2d(32, 1, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(self.stem(x))
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        b = self.bottleneck(F.max_pool2d(e3, 2))

        d3 = self.dec3(torch.cat([F.interpolate(b, scale_factor=2, mode='bilinear', align_corners=False), e3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, scale_factor=2, mode='bilinear', align_corners=False), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, scale_factor=2, mode='bilinear', align_corners=False), e1], dim=1))
        return self.head(d1)


# %% Funkce pro inferenci jednoho celého fragmentu
@torch.no_grad()
def run_inference(fragment_id, model, use_tta=False, threshold=0.50, batch_size=16):
    frag_dir = os.path.join(DATA_ROOT, str(fragment_id))
    out_dir = os.path.join("predictions", f"frag_{fragment_id}")
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Zpracovávám fragment {fragment_id} ({frag_dir}) | TTA: {use_tta}")
    print(f"{'='*60}")

    mask_np = np.array(Image.open(os.path.join(frag_dir, "mask.png")).convert('1'))
    H, W = mask_np.shape

    tif_files = sorted(glob.glob(os.path.join(frag_dir, 'surface_volume', '*.tif')))
    selected_files = tif_files[Z_START:Z_START + Z_DIM]

    # Úsporné načtení v float16 (poloviční nároky na RAM)
    image_stack = torch.empty((Z_DIM, H, W), dtype=torch.float16)
    for i, f in enumerate(tqdm(selected_files, desc="Načítám .tif vrstvy")):
        arr = np.array(Image.open(f), dtype=np.float32) / 65535.0
        image_stack[i] = torch.from_numpy(arr).half()

    sub = image_stack[:, ::8, ::8].float()
    mean, std = sub.mean().item(), sub.std().item()
    del sub

    for i in range(Z_DIM):
        layer = image_stack[i].float()
        layer.sub_(mean).div_(std)
        image_stack[i] = layer.half()

    print(f"Rozměr skenu: {H}x{W} | RAM tenzoru: {image_stack.nbytes / 1e9:.2f} GB")

    # Hladké váhování okrajů dlaždic (Hannovo okno)
    wy = torch.hann_window(PATCH_SIZE, periodic=False).clamp_min(0.05)
    wx = torch.hann_window(PATCH_SIZE, periodic=False).clamp_min(0.05)
    win = (wy[:, None] * wx[None, :]).to(DEVICE)

    stride = PATCH_SIZE // 2
    ys = list(range(0, H - PATCH_SIZE, stride)) + [H - PATCH_SIZE]
    xs = list(range(0, W - PATCH_SIZE, stride)) + [W - PATCH_SIZE]

    # Vyfiltrujeme pouze dlaždice, které obsahují papyrus (mask == True)
    valid_coords = [
        (yy, xx) for yy in ys for xx in xs
        if mask_np[yy:yy + PATCH_SIZE, xx:xx + PATCH_SIZE].any()
    ]
    print(f"Aktivní dlaždice s papyrem: {len(valid_coords)} z {len(ys) * len(xs)} celkem")

    prob_sum = torch.zeros((H, W), dtype=torch.float32)
    weight_sum = torch.zeros((H, W), dtype=torch.float32)

    tta_transforms = [
        (lambda t: t, lambda t: t),
        (lambda t: t.flip(2), lambda t: t.flip(2)),
        (lambda t: t.flip(3), lambda t: t.flip(3)),
        (lambda t: t.transpose(2, 3), lambda t: t.transpose(2, 3)),
    ] if use_tta else [(lambda t: t, lambda t: t)]

    model.eval()
    for i in tqdm(range(0, len(valid_coords), batch_size), desc="Predikce inkoustu"):
        batch_coords = valid_coords[i:i + batch_size]
        batch = torch.stack([
            image_stack[:, yy:yy + PATCH_SIZE, xx:xx + PATCH_SIZE]
            for yy, xx in batch_coords
        ]).float().to(DEVICE)

        batch_probs = torch.zeros((len(batch_coords), PATCH_SIZE, PATCH_SIZE), device=DEVICE)
        for fwd_tf, inv_tf in tta_transforms:
            logits = model(fwd_tf(batch))
            probs = inv_tf(torch.sigmoid(logits)).squeeze(1)
            batch_probs += probs / len(tta_transforms)

        batch_probs_cpu = batch_probs.cpu()
        win_cpu = win.cpu()
        for (yy, xx), bp in zip(batch_coords, batch_probs_cpu):
            prob_sum[yy:yy + PATCH_SIZE, xx:xx + PATCH_SIZE] += bp * win_cpu
            weight_sum[yy:yy + PATCH_SIZE, xx:xx + PATCH_SIZE] += win_cpu

    pred_map = (prob_sum / weight_sum.clamp_min(1e-6)).numpy()
    pred_map *= mask_np.astype(np.float32)

    # Uložení surových dat a obrázků v plném rozlišení
    np.save(os.path.join(out_dir, f"pred_frag{fragment_id}.npy"), pred_map.astype(np.float16))
    Image.fromarray((pred_map * 255).astype(np.uint8)).save(
        os.path.join(out_dir, f"pred_frag{fragment_id}_prob.png")
    )
    Image.fromarray(((pred_map > threshold) * 255).astype(np.uint8)).save(
        os.path.join(out_dir, f"pred_frag{fragment_id}_ink.png")
    )

    # Pokud existuje inklabels.png (trénovací sada), spočítáme Dice a uložíme náhled
    label_path = os.path.join(frag_dir, "inklabels.png")
    if os.path.exists(label_path):
        gt = (np.array(Image.open(label_path)) > 0) & mask_np
        pred_bin = (pred_map > threshold) & mask_np
        tp = (pred_bin & gt).sum()
        fp = (pred_bin & ~gt).sum()
        fn = (~pred_bin & gt).sum()
        dice = 2.0 * tp / max(2.0 * tp + fp + fn, 1.0)
        print(f"Celkový Dice na celém fragmentu {fragment_id} (práh {threshold}): {dice:.4f}")

        # Zmenšený náhled (4x) pro rychlé prohlížení
        fig, axes = plt.subplots(1, 2, figsize=(14, 8))
        axes[0].imshow(gt[::4, ::4], cmap='gray')
        axes[0].set_title(f"Fragment {fragment_id} – Skutečnost")
        axes[1].imshow(pred_map[::4, ::4], cmap='gray', vmin=0, vmax=1)
        axes[1].set_title(f"Fragment {fragment_id} – Predikce (Dice: {dice:.3f})")
        for ax in axes:
            ax.axis('off')
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"preview_frag{fragment_id}.png"), dpi=150)
        plt.close()

    del image_stack, prob_sum, weight_sum
    print(f"Hotovo! Výstupy uloženy ve složce: {out_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fragments", nargs="+", default=["1", "2", "3"], help="Seznam fragmentů, např. 1 2 3")
    parser.add_argument("--tta", action="store_true", help="Zapne 4x TTA (přesnější, ale 4x pomalejší)")
    parser.add_argument("--threshold", type=float, default=0.50, help="Rozhodovací práh pro binární obrázek")
    args = parser.parse_args()

    model = ResUNet25D(Z_DIM).to(DEVICE)
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=DEVICE))
    print(f"Váhy načteny z {WEIGHTS_PATH} | Zařízení: {DEVICE} ({torch.get_num_threads()} vláken)")

    for fid in args.fragments:
        run_inference(fid, model, use_tta=args.tta, threshold=args.threshold)