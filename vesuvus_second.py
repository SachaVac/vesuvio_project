# %% [markdown]
# # Vesuvius Challenge – Approach 2: 2.5D SE-ResUNet (GPU Optimized)
# This notebook trains a 2.5D Residual U-Net with Squeeze-and-Excitation (SE) channel attention for dense $96 \times 96$ patch segmentation using Automatic Mixed Precision (AMP).
# Outputs: `vesuvus_second.pth` (final weights), `vesuvus_second_best.pth` (best validation checkpoint), `vesuvus_second.log` (full training log), and `vysledek_unet.png`.

# %%
import os
import time
import glob
import logging
import numpy as np
import PIL.Image as Image
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.utils.data as data

# %% [markdown]
# ## 1. Logging & GPU Hyperparameter Configuration

# %%
LOG_PATH = "vesuvus_second.log"
FINAL_MODEL_PATH = "vesuvus_second.pth"
BEST_MODEL_PATH = "vesuvus_second_best.pth"

logger = logging.getLogger("vesuvus_second")
logger.setLevel(logging.INFO)
logger.handlers.clear()
formatter = logging.Formatter("%(asctime)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

fh = logging.FileHandler(LOG_PATH, mode="w", encoding="utf-8")
fh.setFormatter(formatter)
sh = logging.StreamHandler()
sh.setFormatter(formatter)
logger.addHandler(fh)
logger.addHandler(sh)

torch.backends.cudnn.benchmark = True
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"

PREFIX = '/home/sachavac/Documents/Valencia/Admeav/data/train/1'
PATCH_SIZE = 96
JITTER = 8
Z_START = 22
Z_DIM = 20
TRAINING_STEPS = 12000
BATCH_SIZE = 32
LEARNING_RATE = 2e-3
VAL_EVERY = 1000

logger.info("=== TRAINING START: APPROACH 2 (2.5D SE-RESUNET GPU) ===")
logger.info(f"Device: {DEVICE} | AMP: {USE_AMP} | Steps: {TRAINING_STEPS} | Batch: {BATCH_SIZE} | LR: {LEARNING_RATE}")
logger.info(f"Z_START: {Z_START} | Z_DIM: {Z_DIM} | PATCH_SIZE: {PATCH_SIZE} | JITTER: {JITTER}")

# %% [markdown]
# ## 2. Memory-Efficient Data Loading

# %%
mask_np = np.array(Image.open(os.path.join(PREFIX, "mask.png")).convert('1')).astype(np.float32)
label_np = (np.array(Image.open(os.path.join(PREFIX, "inklabels.png"))) > 0).astype(np.float32)

tif_files = sorted(glob.glob(os.path.join(PREFIX, 'surface_volume', '*.tif')))
selected_files = tif_files[Z_START:Z_START + Z_DIM]

first_img = np.array(Image.open(selected_files[0]))
H, W = first_img.shape
image_stack = torch.empty((Z_DIM, H, W), dtype=torch.float32)

for i, f in enumerate(selected_files):
    arr = np.array(Image.open(f), dtype=np.float32) / 65535.0
    image_stack[i] = torch.from_numpy(arr)

sub = image_stack[:, ::8, ::8]
mean, std = sub.mean().item(), sub.std().item()
image_stack.sub_(mean).div_(std)
del sub

mask_tensor = torch.from_numpy(mask_np)
label_tensor = torch.from_numpy(label_np)
logger.info(f"Loaded stack shape: {tuple(image_stack.shape)} | RAM: {image_stack.nbytes / 1e9:.2f} GB")

# %% [markdown]
# ## 3. Leak-Free Training Tile Extraction

# %%
rect = (1100, 3500, 700, 950)  # (x, y, width, height)

inside_rect = np.zeros((H, W), dtype=bool)
inside_rect[rect[1]:rect[1]+rect[3], rect[0]:rect[0]+rect[2]] = True

ink_tiles, bg_tiles = [], []
margin = JITTER
for y0 in range(margin, H - PATCH_SIZE - margin, 16):
    for x0 in range(margin, W - PATCH_SIZE - margin, 16):
        if inside_rect[y0 - margin : y0 + PATCH_SIZE + margin, x0 - margin : x0 + PATCH_SIZE + margin].any():
            continue
        m_crop = mask_np[y0 : y0 + PATCH_SIZE, x0 : x0 + PATCH_SIZE]
        if m_crop.mean() < 0.3:
            continue
        ink_sum = (label_np[y0 : y0 + PATCH_SIZE, x0 : x0 + PATCH_SIZE] * m_crop).sum()
        if ink_sum > 40:
            ink_tiles.append((y0, x0))
        else:
            bg_tiles.append((y0, x0))

ink_tiles = np.array(ink_tiles)
bg_tiles = np.array(bg_tiles)
logger.info(f"Prepared tiles: {len(ink_tiles)} ink-positive, {len(bg_tiles)} background")

# %% [markdown]
# ## 4. Segmentation Dataset & GPU DataLoader

# %%
class PatchSegmentationDataset(data.Dataset):
    def __init__(self, image_stack, label_tensor, mask_tensor, ink_tiles, bg_tiles):
        self.image_stack = image_stack
        self.label = label_tensor
        self.mask = mask_tensor
        self.ink_tiles = ink_tiles
        self.bg_tiles = bg_tiles

    def __len__(self):
        return TRAINING_STEPS * BATCH_SIZE

    def __getitem__(self, index):
        pool = self.ink_tiles if torch.rand(1).item() < 0.75 else self.bg_tiles
        y0, x0 = pool[torch.randint(len(pool), (1,)).item()]

        dy = torch.randint(-JITTER, JITTER + 1, (1,)).item()
        dx = torch.randint(-JITTER, JITTER + 1, (1,)).item()
        y, x = y0 + dy, x0 + dx

        patch = self.image_stack[:, y : y + PATCH_SIZE, x : x + PATCH_SIZE].clone()
        target = self.label[y : y + PATCH_SIZE, x : x + PATCH_SIZE].unsqueeze(0)
        m = self.mask[y : y + PATCH_SIZE, x : x + PATCH_SIZE].unsqueeze(0)

        # Geometric augmentations (D4 dihedral group)
        if torch.rand(1).item() < 0.5:
            patch = patch.flip(1); target = target.flip(1); m = m.flip(1)
        if torch.rand(1).item() < 0.5:
            patch = patch.flip(2); target = target.flip(2); m = m.flip(2)
        if torch.rand(1).item() < 0.5:
            patch = patch.transpose(1, 2); target = target.transpose(1, 2); m = m.transpose(1, 2)

        # Intensity & contrast jitter
        if torch.rand(1).item() < 0.5:
            scale = 0.85 + 0.3 * torch.rand(1).item()
            shift = -0.15 + 0.3 * torch.rand(1).item()
            patch = patch * scale + shift

        return patch, target, m

# num_workers=0 ensures safe execution inside Jupyter Notebook kernels
train_loader = data.DataLoader(
    PatchSegmentationDataset(image_stack, label_tensor, mask_tensor, ink_tiles, bg_tiles),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)

# %% [markdown]
# ## 5. 2.5D SE-ResUNet Architecture & Masked Loss

# %%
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

model = ResUNet25D(Z_DIM).to(DEVICE)

def masked_dice_bce_loss(logits, y, m, smooth=1.0):
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction='none')
    bce = (bce * m).sum() / m.sum().clamp_min(1.0)
    p = torch.sigmoid(logits) * m
    y_m = y * m
    inter = (p * y_m).sum()
    dice = (2.0 * inter + smooth) / (p.sum() + y_m.sum() + smooth)
    return bce + (1.0 - dice)

optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer, max_lr=LEARNING_RATE, total_steps=TRAINING_STEPS, pct_start=0.15
)
scaler = torch.amp.GradScaler('cuda', enabled=USE_AMP)

# %% [markdown]
# ## 6. Sliding-Window Validation Helper (with Hann Blending & Optional 4x TTA)

# %%
@torch.no_grad()
def predict_validation_rect(model, image_stack, rect, use_tta=False):
    model.eval()
    pad = 16
    y1, x1 = max(0, rect[1] - pad), max(0, rect[0] - pad)
    y2, x2 = min(H, rect[1] + rect[3] + pad), min(W, rect[0] + rect[2] + pad)
    crop = image_stack[:, y1:y2, x1:x2]
    cH, cW = crop.shape[1], crop.shape[2]

    wy = torch.hann_window(PATCH_SIZE, periodic=False).clamp_min(0.05)
    wx = torch.hann_window(PATCH_SIZE, periodic=False).clamp_min(0.05)
    win = (wy[:, None] * wx[None, :]).to(DEVICE)

    stride = PATCH_SIZE // 2
    ys = list(range(0, cH - PATCH_SIZE, stride)) + [cH - PATCH_SIZE]
    xs = list(range(0, cW - PATCH_SIZE, stride)) + [cW - PATCH_SIZE]
    coords = [(yy, xx) for yy in ys for xx in xs]

    prob_sum = torch.zeros((cH, cW), dtype=torch.float32, device=DEVICE)
    weight_sum = torch.zeros((cH, cW), dtype=torch.float32, device=DEVICE)

    tta_transforms = [
        (lambda t: t, lambda t: t),
        (lambda t: t.flip(2), lambda t: t.flip(2)),
        (lambda t: t.flip(3), lambda t: t.flip(3)),
        (lambda t: t.transpose(2, 3), lambda t: t.transpose(2, 3)),
    ] if use_tta else [(lambda t: t, lambda t: t)]

    for i in range(0, len(coords), 32):
        batch_coords = coords[i:i+32]
        batch = torch.stack([crop[:, yy:yy+PATCH_SIZE, xx:xx+PATCH_SIZE] for yy, xx in batch_coords]).to(DEVICE)

        batch_probs = torch.zeros((len(batch_coords), PATCH_SIZE, PATCH_SIZE), device=DEVICE)
        with torch.amp.autocast('cuda', enabled=USE_AMP):
            for fwd_tf, inv_tf in tta_transforms:
                logits = model(fwd_tf(batch))
                probs = inv_tf(torch.sigmoid(logits)).squeeze(1).float()
                batch_probs += probs / len(tta_transforms)

        for (yy, xx), bp in zip(batch_coords, batch_probs):
            prob_sum[yy:yy+PATCH_SIZE, xx:xx+PATCH_SIZE] += bp * win
            weight_sum[yy:yy+PATCH_SIZE, xx:xx+PATCH_SIZE] += win

    full_prob = (prob_sum / weight_sum).cpu().numpy()
    oy, ox = rect[1] - y1, rect[0] - x1
    pred_rect = full_prob[oy : oy + rect[3], ox : ox + rect[2]]
    pred_rect *= mask_np[rect[1]:rect[1]+rect[3], rect[0]:rect[0]+rect[2]]
    return pred_rect

# %% [markdown]
# ## 7. Training Loop & Model Saving

# %%
logger.info("Training started...")
start_time = time.time()
gt_crop = label_np[rect[1]:rect[1]+rect[3], rect[0]:rect[0]+rect[2]]
mask_crop = mask_np[rect[1]:rect[1]+rect[3], rect[0]:rect[0]+rect[2]] > 0.5

best_dice = 0.0
last_dice = 0.0
train_losses, val_dices = [], []
model.train()
running_loss = 0.0

for step, (x, y, m) in enumerate(tqdm(train_loader, total=TRAINING_STEPS)):
    if step >= TRAINING_STEPS:
        break

    x = x.to(DEVICE, non_blocking=True)
    y = y.to(DEVICE, non_blocking=True)
    m = m.to(DEVICE, non_blocking=True)

    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast('cuda', enabled=USE_AMP):
        loss = masked_dice_bce_loss(model(x), y, m)

    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    scheduler.step()
    running_loss += loss.item()

    if (step + 1) % VAL_EVERY == 0:
        train_loss = running_loss / VAL_EVERY
        running_loss = 0.0

        pred_rect = predict_validation_rect(model, image_stack, rect, use_tta=False)
        pred_bin = (pred_rect > 0.5) & mask_crop
        gt_bin = (gt_crop > 0.5) & mask_crop

        tp = (pred_bin & gt_bin).sum()
        fp = (pred_bin & ~gt_bin).sum()
        fn = (~pred_bin & gt_bin).sum()
        dice = 2.0 * tp / max(2.0 * tp + fp + fn, 1.0)
        last_dice = dice

        train_losses.append(train_loss)
        val_dices.append(dice)
        elapsed = time.time() - start_time
        msg = (
            f"Step {step+1:5d}/{TRAINING_STEPS} | Train Loss: {train_loss:.4f} | "
            f"Full Val Dice: {dice:.4f} | Elapsed: {elapsed:.1f}s"
        )
        if dice > best_dice:
            best_dice = dice
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            msg += f"  <-- NEW RECORD ({BEST_MODEL_PATH})"
        logger.info(msg)
        model.train()

torch.save(model.state_dict(), FINAL_MODEL_PATH)
total_time = time.time() - start_time

# %% [markdown]
# ## 8. Final 4x TTA Inference, Threshold Optimization & Visualization

# %%
model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=DEVICE))
pred_map = predict_validation_rect(model, image_stack, rect, use_tta=True)
np.save("pred_map_unet.npy", pred_map)

gt_bin = (gt_crop > 0.5) & mask_crop
best_thresh, best_tta_dice, dice_at_05 = 0.5, 0.0, 0.0

for th in np.arange(0.30, 0.71, 0.025):
    pred_bin = (pred_map > th) & mask_crop
    tp = (pred_bin & gt_bin).sum()
    fp = (pred_bin & ~gt_bin).sum()
    fn = (~pred_bin & gt_bin).sum()
    d = 2.0 * tp / max(2.0 * tp + fp + fn, 1.0)
    if abs(th - 0.5) < 1e-4:
        dice_at_05 = d
    if d > best_tta_dice:
        best_tta_dice = d
        best_thresh = th

logger.info("=== TRAINING SUMMARY (APPROACH 2) ===")
logger.info(f"Total training time: {total_time:.1f} s ({total_time/60:.2f} min)")
logger.info(f"Best Val Dice (no TTA): {best_dice:.4f}")
logger.info(f"Final Val Dice (step {TRAINING_STEPS}, no TTA): {last_dice:.4f}")
logger.info(f"Final TTA Val Dice (threshold 0.50): {dice_at_05:.4f}")
logger.info(f"Final TTA Val Dice (optimal threshold {best_thresh:.3f}): {best_tta_dice:.4f}")
logger.info(f"Final model saved to: {FINAL_MODEL_PATH}")
logger.info(f"Best checkpoint saved to: {BEST_MODEL_PATH}")
logger.info(f"Full training log saved to: {LOG_PATH}")

fig, axes = plt.subplots(1, 4, figsize=(20, 7))
axes[0].imshow(gt_crop, cmap='gray')
axes[0].set_title("Ground Truth (inklabels.png)")
axes[1].imshow(pred_map, cmap='gray', vmin=0, vmax=1)
axes[1].set_title("Prediction (4x TTA Probability)")
axes[2].imshow(pred_map > 0.5, cmap='gray')
axes[2].set_title(f"Threshold 0.50 (Dice: {dice_at_05:.3f})")
axes[3].imshow(pred_map > best_thresh, cmap='gray')
axes[3].set_title(f"Opt. Threshold {best_thresh:.2f} (Dice: {best_tta_dice:.3f})")
for ax in axes:
    ax.axis('off')
plt.tight_layout()
plt.savefig("vysledek_unet.png", dpi=200)
plt.show()