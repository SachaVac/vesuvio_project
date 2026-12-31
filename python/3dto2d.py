#!/usr/bin/env python
# coding: utf-8

# %% 1. Importy a optimalizace pro CPU
import os
import glob
import numpy as np
import PIL.Image as Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.utils.data as data

# Využití všech jader procesoru naplno
torch.set_num_threads(os.cpu_count())
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on: {DEVICE} (threads: {torch.get_num_threads()})")


# %% 2. Konfigurace hyperparametrů (optimalizováno pro RAM)
PREFIX = '/home/sachavac/Documents/Valencia/Admeav/data/train/1'
BUFFER = 16
Z_START = 24           # Zaměříme se přesně na středové vrstvy (24 až 39)
Z_DIM = 16             # 16 vrstev místo 25 ušetří ~40 % RAM
TRAINING_STEPS = 4000
BATCH_SIZE = 64
LEARNING_RATE = 2e-3
VAL_EVERY = 500


# %% 3. Paměťově úsporné načtení masek, labelů a 3D objemu
mask = np.array(Image.open(os.path.join(PREFIX, "mask.png")).convert('1'))
label_np = (np.array(Image.open(os.path.join(PREFIX, "inklabels.png"))) > 0).astype(np.float32)
label = torch.from_numpy(label_np)

tif_files = sorted(glob.glob(os.path.join(PREFIX, 'surface_volume', '*.tif')))
selected_files = tif_files[Z_START:Z_START + Z_DIM]

# Předalokujeme jeden souvislý tenzor (nevznikají duplicitní kopie v RAM)
first_img = np.array(Image.open(selected_files[0]))
H, W = first_img.shape
image_stack = torch.empty((Z_DIM, H, W), dtype=torch.float32)

for i, f in enumerate(selected_files):
    arr = np.array(Image.open(f), dtype=np.float32)
    arr /= 65535.0
    image_stack[i] = torch.from_numpy(arr)

# Výpočet statistik a standardizace IN-PLACE (podtržítko na konci = bez kopírování RAM!)
sub = image_stack[:, ::8, ::8]
mean, std = sub.mean().item(), sub.std().item()
image_stack.sub_(mean).div_(std)
del sub  # Uvolníme pomocný podvzorek

print(f"Loaded stack shape: {image_stack.shape} | RAM: {image_stack.nbytes / 1e9:.2f} GB")

# %% 4. Rozdělení na trénovací a validační oblast
rect = (1100, 3500, 700, 950)  # (x, y, šířka, výška)

# Vizualizace validačního obdélníku
fig, ax = plt.subplots(figsize=(8, 6))
ax.imshow(label_np, cmap='gray')
ax.add_patch(patches.Rectangle(
    (rect[0], rect[1]), rect[2], rect[3],
    linewidth=2, edgecolor='r', facecolor='none'
))
ax.set_title("inklabels.png s validačním obdélníkem")
ax.axis('off')
plt.show()

not_border = np.zeros(mask.shape, dtype=bool)
not_border[BUFFER:-BUFFER, BUFFER:-BUFFER] = True
valid_area = mask & not_border

inside_rect = np.zeros(mask.shape, dtype=bool)
inside_rect[rect[1]:rect[1]+rect[3], rect[0]:rect[0]+rect[2]] = True
inside_rect &= valid_area

outside_rect = valid_area & (~inside_rect)

# Pro rychlou průběžnou validaci na CPU vzorkujeme každý 2. pixel uvnitř obdélníku
inside_rect_fast = np.zeros_like(inside_rect)
inside_rect_fast[::2, ::2] = inside_rect[::2, ::2]

pixels_train = np.argwhere(outside_rect)
pixels_val_fast = np.argwhere(inside_rect_fast)
pixels_val_full = np.argwhere(inside_rect)


# %% 5. Vyvážený 2.5D Dataset a DataLoadery
class Balanced2DDataset(data.Dataset):
    def __init__(self, image_stack, label, coords, is_train=True):
        self.image_stack = image_stack
        self.label = label
        self.coords = coords
        self.is_train = is_train
        
        if is_train:
            labels_at_coords = label[coords[:, 0], coords[:, 1]] > 0.5
            self.ink_coords = coords[labels_at_coords]
            self.bg_coords = coords[~labels_at_coords]

    def __len__(self):
        return TRAINING_STEPS * BATCH_SIZE if self.is_train else len(self.coords)

    def __getitem__(self, index):
        if self.is_train:
            # 50 % šance na inkoust, 50 % na prázdný papyrus
            pool = self.ink_coords if torch.rand(1).item() < 0.5 else self.bg_coords
            y, x = pool[torch.randint(len(pool), (1,)).item()]
        else:
            y, x = self.coords[index]

        # Výřez o rozměru (Z_DIM, 33, 33) - vrstvy fungují jako kanály 2D obrázku
        patch = self.image_stack[:, y-BUFFER:y+BUFFER+1, x-BUFFER:x+BUFFER+1]
        ink = self.label[y, x].view(1)
        return patch, ink

train_loader = data.DataLoader(
    Balanced2DDataset(image_stack, label, pixels_train, is_train=True),
    batch_size=BATCH_SIZE, shuffle=False, num_workers=0
)

val_loader = data.DataLoader(
    Balanced2DDataset(image_stack, label, pixels_val_fast, is_train=False),
    batch_size=512, shuffle=False, num_workers=0
)


# %% 6. Rychlá 2D CNN architektura (místo pomalého Conv3d)
model = nn.Sequential(
    # 1x1 konvoluce zkomprimuje 25 hloubkových vrstev do 16 příznaků
    nn.Conv2d(Z_DIM, 16, kernel_size=1), nn.BatchNorm2d(16), nn.ReLU(),
    
    # Prostorové 2D konvoluce
    nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
    nn.MaxPool2d(2),
    
    nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
    nn.MaxPool2d(2),
    
    nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
    
    nn.AdaptiveAvgPool2d(1),
    nn.Flatten(),
    nn.Dropout(0.3),
    nn.Linear(128, 1)
).to(DEVICE)

def dice_bce_loss(logits, y, smooth=1.0):
    bce = F.binary_cross_entropy_with_logits(logits, y)
    p = torch.sigmoid(logits)
    inter = (p * y).sum()
    dice = (2 * inter + smooth) / (p.sum() + y.sum() + smooth)
    return bce + (1 - dice)

criterion = dice_bce_loss
optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer, max_lr=LEARNING_RATE, total_steps=TRAINING_STEPS
)


# %% 7. Trénovací a validační smyčka
print("Training started...")
train_losses, val_losses, val_dices = [], [], []
model.train()
running_loss = 0.0

for step, (x, y) in enumerate(tqdm(train_loader, total=TRAINING_STEPS)):
    if step >= TRAINING_STEPS:
        break

    x, y = x.to(DEVICE), y.to(DEVICE)

    # 2D Data augmentace (náhodné překlopení a rotace o 90°)
    if torch.rand(1).item() < 0.5: x = x.flip(2)
    if torch.rand(1).item() < 0.5: x = x.flip(3)
    if torch.rand(1).item() < 0.5: x = x.transpose(2, 3)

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

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_dices.append(dice)
        print(f"Step {step+1:4d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Dice: {dice:.3f}")
        model.train()

print("Training completed!")


# %% 8. Finální predikce a vykreslení celého validačního obdélníku
model.eval()
full_val_loader = data.DataLoader(
    Balanced2DDataset(image_stack, label, pixels_val_full, is_train=False),
    batch_size=1024, shuffle=False, num_workers=0
)

preds = []
with torch.no_grad():
    for vx, _ in tqdm(full_val_loader, desc="Generuji finální mapu"):
        vx = vx.to(DEVICE)
        probs = torch.sigmoid(model(vx)).squeeze(1).cpu().numpy()
        preds.append(probs)

preds = np.concatenate(preds)

# Složíme 1D předpovědi zpět do 2D obrázku
pred_map = np.zeros((rect[3], rect[2]), dtype=np.float32)
for (y, x), p in zip(pixels_val_full, preds):
    pred_map[y - rect[1], x - rect[0]] = p

gt_crop = label_np[rect[1]:rect[1]+rect[3], rect[0]:rect[0]+rect[2]]

fig, axes = plt.subplots(1, 3, figsize=(15, 6))
axes[0].imshow(gt_crop, cmap='gray')
axes[0].set_title("Skutečnost (inklabels.png)")
axes[1].imshow(pred_map, cmap='gray', vmin=0, vmax=1)
axes[1].set_title("Predikce (pravděpodobnost)")
axes[2].imshow(pred_map > 0.5, cmap='gray')
axes[2].set_title("Predikce (práh > 0.5)")
for ax in axes:
    ax.axis('off')
plt.tight_layout()
plt.show()

"""(venv_vesuvio) sachavac@sachavac-LIFEBOOK-U749:~/Documents/Valencia/Admeav/vesuvio_project$ python 3dto2d.py 
Running on: cpu (threads: 8)
Loaded stack shape: torch.Size([16, 8181, 6330]) | RAM: 3.31 GB
Training started...
 12%|████▊                                  | 499/4000 [01:00<04:36, 12.66it/s]Step  500 | Train Loss: 1.0249 | Val Loss: 1.2215 | Val Dice: 0.642
 25%|█████████▋                             | 998/4000 [03:20<04:09, 12.04it/s]Step 1000 | Train Loss: 0.9978 | Val Loss: 1.1379 | Val Dice: 0.668
 37%|██████████████▏                       | 1499/4000 [05:30<03:19, 12.54it/s]Step 1500 | Train Loss: 0.9752 | Val Loss: 1.1439 | Val Dice: 0.657
 50%|██████████████████▉                   | 1998/4000 [07:50<02:46, 12.05it/s]Step 2000 | Train Loss: 0.9665 | Val Loss: 1.1281 | Val Dice: 0.653
 62%|███████████████████████▋              | 2498/4000 [10:20<02:03, 12.15it/s]Step 2500 | Train Loss: 0.9571 | Val Loss: 1.1490 | Val Dice: 0.642
 75%|████████████████████████████▍         | 2998/4000 [12:50<01:29, 11.18it/s]Step 3000 | Train Loss: 0.9428 | Val Loss: 1.0852 | Val Dice: 0.677
 87%|█████████████████████████████████▏    | 3499/4000 [15:10<00:45, 11.13it/s]Step 3500 | Train Loss: 0.9228 | Val Loss: 1.1038 | Val Dice: 0.665
100%|█████████████████████████████████████▉| 3999/4000 [17:30<00:00, 12.35it/s]Step 4000 | Train Loss: 0.9354 | Val Loss: 1.1009 | Val Dice: 0.663
100%|██████████████████████████████████████| 4000/4000 [18:51<00:00,  3.53it/s]
Training completed!
"""
