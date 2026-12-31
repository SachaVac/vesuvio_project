# %% [markdown]
# # Vesuvius Challenge – Approach 1: Baseline Pixel-wise 3D CNN
# This notebook trains a basic 3D Convolutional Neural Network on $61 \times 61 \times 10$ subvolumes to classify the center pixel as ink or background.
# Outputs: `vesuvus_first.pth` (final weights) and `vesuvus_first.log` (full training log).

# %%
import os
import time
import glob
import logging
import numpy as np
import PIL.Image as Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.utils.data as data

# %% [markdown]
# ## 1. Logging & Hyperparameter Configuration

# %%
LOG_PATH = "vesuvus_first.log"
MODEL_PATH = "vesuvus_first.pth"

logger = logging.getLogger("vesuvus_first")
logger.setLevel(logging.INFO)
logger.handlers.clear()
formatter = logging.Formatter("%(asctime)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

fh = logging.FileHandler(LOG_PATH, mode="w", encoding="utf-8")
fh.setFormatter(formatter)
sh = logging.StreamHandler()
sh.setFormatter(formatter)
logger.addHandler(fh)
logger.addHandler(sh)

PREFIX = '/home/sachavac/Documents/Valencia/Admeav/data/train/1'
BUFFER = 30
Z_START = 27
Z_DIM = 10
TRAINING_STEPS = 20000
LEARNING_RATE = 1e-3
BATCH_SIZE = 32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
VAL_EVERY = 1000

logger.info("=== TRAINING START: APPROACH 1 (BASELINE 3D CNN) ===")
logger.info(f"Device: {DEVICE} | Steps: {TRAINING_STEPS} | Batch: {BATCH_SIZE} | LR: {LEARNING_RATE}")
logger.info(f"Z_START: {Z_START} | Z_DIM: {Z_DIM} | BUFFER: {BUFFER}")

# %% [markdown]
# ## 2. Load & Normalize Surface Volume Data

# %%
mask = np.array(Image.open(os.path.join(PREFIX, "mask.png")).convert('1'))
label = np.array(Image.open(os.path.join(PREFIX, "inklabels.png")))
ir = np.array(Image.open(os.path.join(PREFIX, "ir.png")))

tif_files = sorted(glob.glob(os.path.join(PREFIX, 'surface_volume', '*.tif')))

images = [
    np.array(Image.open(f), dtype=np.float32) / 65535.0
    for f in tif_files[Z_START:Z_START + Z_DIM]
]

image_stack = torch.stack([torch.from_numpy(img) for img in images], dim=0)
sub = image_stack[:, ::8, ::8]
mean, std = sub.mean().item(), sub.std().item()
image_stack = ((image_stack - mean) / std).to(DEVICE)

label = torch.from_numpy(label).float()
logger.info(f"Loaded stack shape: {tuple(image_stack.shape)}")

# %% [markdown]
# ## 3. Exploratory Data Visualization & Validation Split

# %%
rect = (1100, 3500, 700, 950)  # (x, y, width, height)

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))
ax1.set_title("Fragment Mask (mask.png)")
ax1.imshow(mask, cmap='gray')
ax1.axis('off')

ax2.set_title("Ground Truth & Validation Rect")
ax2.imshow(label.cpu().numpy(), cmap='gray')
patch = patches.Rectangle(
    (rect[0], rect[1]), rect[2], rect[3],
    linewidth=2, edgecolor='r', facecolor='none'
)
ax2.add_patch(patch)
ax2.axis('off')

ax3.set_title("Infrared Reference (ir.png)")
ax3.imshow(ir, cmap='gray')
ax3.axis('off')
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 4. Dataset & DataLoaders

# %%
class SubvolumeDataset(data.Dataset):
    def __init__(self, image_stack, label, pixels):
        self.image_stack = image_stack
        self.label = label
        self.pixels = pixels

    def __len__(self):
        return len(self.pixels)

    def __getitem__(self, index):
        y, x = self.pixels[index]
        subvolume = self.image_stack[
            :, y - BUFFER : y + BUFFER + 1, x - BUFFER : x + BUFFER + 1
        ].view(1, Z_DIM, BUFFER * 2 + 1, BUFFER * 2 + 1)
        inklabel = self.label[y, x].float().view(1)
        return subvolume, inklabel

not_border = np.zeros(mask.shape, dtype=bool)
not_border[BUFFER:-BUFFER, BUFFER:-BUFFER] = True
valid_area = mask & not_border

inside_rect = np.zeros(mask.shape, dtype=bool)
inside_rect[rect[1]:rect[1]+rect[3], rect[0]:rect[0]+rect[2]] = True
inside_rect &= valid_area

outside_rect = valid_area & (~inside_rect)

pixels_train = np.argwhere(outside_rect)
pixels_val = np.argwhere(inside_rect)
logger.info(f"Train pixels: {len(pixels_train)} | Val pixels: {len(pixels_val)}")

train_loader = data.DataLoader(
    SubvolumeDataset(image_stack, label, pixels_train),
    batch_size=BATCH_SIZE, shuffle=True
)
val_loader = data.DataLoader(
    SubvolumeDataset(image_stack, label, pixels_val),
    batch_size=BATCH_SIZE, shuffle=False
)

# %% [markdown]
# ## 5. 3D CNN Model, Loss & Optimizer

# %%
model = nn.Sequential(
    nn.Conv3d(1, 16, 3, 1, 1), nn.MaxPool3d(2),
    nn.Conv3d(16, 32, 3, 1, 1), nn.MaxPool3d(2),
    nn.Conv3d(32, 64, 3, 1, 1), nn.MaxPool3d(2),
    nn.Flatten(1),
    nn.LazyLinear(128), nn.ReLU(),
    nn.LazyLinear(1)
).to(DEVICE)

def dice_bce_loss(logits, y, smooth=1.0):
    bce = F.binary_cross_entropy_with_logits(logits, y)
    p = torch.sigmoid(logits)
    inter = (p * y).sum()
    dice = (2 * inter + smooth) / (p.sum() + y.sum() + smooth)
    return bce + (1 - dice)

criterion = dice_bce_loss
optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer, max_lr=LEARNING_RATE, total_steps=TRAINING_STEPS
)

# %% [markdown]
# ## 6. Training Loop & Model Saving

# %%
logger.info("Training started...")
start_time = time.time()
best_dice = 0.0
last_dice = 0.0
train_losses, val_losses, val_dices = [], [], []

model.train()
running_loss = 0.0

for step, (x, y) in enumerate(tqdm(train_loader, total=TRAINING_STEPS)):
    if step >= TRAINING_STEPS:
        break

    x, y = x.to(DEVICE), y.to(DEVICE)

    if torch.rand(1).item() < 0.5: x = x.flip(3)
    if torch.rand(1).item() < 0.5: x = x.flip(4)

    optimizer.zero_grad()
    loss = criterion(model(x), y)
    loss.backward()
    optimizer.step()
    scheduler.step()
    running_loss += loss.item()

    if (step + 1) % VAL_EVERY == 0:
        train_loss = running_loss / VAL_EVERY
        running_loss = 0.0

        model.eval()
        val_loss, tp, fp, fn = 0.0, 0, 0, 0
        with torch.no_grad():
            for vx, vy in val_loader:
                vx, vy = vx.to(DEVICE), vy.to(DEVICE)
                logits = model(vx)
                val_loss += criterion(logits, vy).item()
                pred = torch.sigmoid(logits) > 0.5
                t = vy > 0.5
                tp += (pred & t).sum().item()
                fp += (pred & ~t).sum().item()
                fn += (~pred & t).sum().item()
        val_loss /= len(val_loader)
        dice = 2 * tp / max(2 * tp + fp + fn, 1)
        last_dice = dice
        if dice > best_dice:
            best_dice = dice

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_dices.append(dice)
        elapsed = time.time() - start_time
        logger.info(
            f"Step {step+1:5d}/{TRAINING_STEPS} | Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val Dice: {dice:.4f} | Elapsed: {elapsed:.1f}s"
        )
        model.train()

torch.save(model.state_dict(), MODEL_PATH)
total_time = time.time() - start_time

logger.info("=== TRAINING SUMMARY (APPROACH 1) ===")
logger.info(f"Total training time: {total_time:.1f} s ({total_time/60:.2f} min)")
logger.info(f"Best Val Dice: {best_dice:.4f}")
logger.info(f"Final Val Dice (step {TRAINING_STEPS}): {last_dice:.4f}")
logger.info(f"Final model saved to: {MODEL_PATH}")
logger.info(f"Full training log saved to: {LOG_PATH}")

# %% [markdown]
# ## 7. Training Curves

# %%
steps_axis = [(i + 1) * VAL_EVERY for i in range(len(train_losses))]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(steps_axis, train_losses, label="Train Loss")
ax1.plot(steps_axis, val_losses, label="Val Loss")
ax1.set_title("Loss Curve (Approach 1)")
ax1.set_xlabel("Step")
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(steps_axis, val_dices, color="green", label="Val Dice")
ax2.set_title("Validation Dice Score (Approach 1)")
ax2.set_xlabel("Step")
ax2.legend()
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()