#!/usr/bin/env python
# coding: utf-8

# %% 1. Importy a optimalizace pro CPU
import os
import glob
import numpy as np
import PIL.Image as Image
import matplotlib
matplotlib.use('Agg')  # Bezoknový režim pro spolehlivý běh v terminálu přes noc
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.utils.data as data

torch.set_num_threads(os.cpu_count())
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on: {DEVICE} (threads: {torch.get_num_threads()})")


# %% 2. Konfigurace pro noční trénink (vysoká přesnost)
PREFIX = '/home/sachavac/Documents/Valencia/Admeav/data/train/1'
BUFFER = 28             # Širší kontext 57x57 px (vidí celé tvary písmen)
Z_START = 24            # Středové vrstvy s inkoustem (24 až 39)
Z_DIM = 16              # 16 hloubkových vrstev (~3.3 GB RAM)
TRAINING_STEPS = 25000  # Ideální délka pro noční běh na CPU
BATCH_SIZE = 64
LEARNING_RATE = 1.5e-3
VAL_EVERY = 2500        # Validace 10x za celou noc (nezdržuje trénink)


# %% 3. Paměťově úsporné načtení dat
mask = np.array(Image.open(os.path.join(PREFIX, "mask.png")).convert('1'))
label_np = (np.array(Image.open(os.path.join(PREFIX, "inklabels.png"))) > 0).astype(np.float32)
label = torch.from_numpy(label_np)

tif_files = sorted(glob.glob(os.path.join(PREFIX, 'surface_volume', '*.tif')))
selected_files = tif_files[Z_START:Z_START + Z_DIM]

first_img = np.array(Image.open(selected_files[0]))
H, W = first_img.shape
image_stack = torch.empty((Z_DIM, H, W), dtype=torch.float32)

for i, f in enumerate(selected_files):
    arr = np.array(Image.open(f), dtype=np.float32)
    arr /= 65535.0
    image_stack[i] = torch.from_numpy(arr)

sub = image_stack[:, ::8, ::8]
mean, std = sub.mean().item(), sub.std().item()
image_stack.sub_(mean).div_(std)
del sub

print(f"Loaded stack shape: {image_stack.shape} | RAM: {image_stack.nbytes / 1e9:.2f} GB")


# %% 4. Rozdělení na trénovací a validační oblast
rect = (1100, 3500, 700, 950)  # (x, y, šířka, výška)

not_border = np.zeros(mask.shape, dtype=bool)
not_border[BUFFER:-BUFFER, BUFFER:-BUFFER] = True
valid_area = mask & not_border

inside_rect = np.zeros(mask.shape, dtype=bool)
inside_rect[rect[1]:rect[1]+rect[3], rect[0]:rect[0]+rect[2]] = True
inside_rect &= valid_area

outside_rect = valid_area & (~inside_rect)

# Rychlá validace během tréninku (každý 4. pixel = 16x rychlejší kontrola)
inside_rect_fast = np.zeros_like(inside_rect)
inside_rect_fast[::4, ::4] = inside_rect[::4, ::4]

pixels_train = np.argwhere(outside_rect)
pixels_val_fast = np.argwhere(inside_rect_fast)
pixels_val_full = np.argwhere(inside_rect)


# %% 5. Dataset a DataLoadery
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
            # 30 % inkoust, 70 % pozadí -> zabraňuje přepredikování tlustých čar
            pool = self.ink_coords if torch.rand(1).item() < 0.3 else self.bg_coords
            y, x = pool[torch.randint(len(pool), (1,)).item()]
        else:
            y, x = self.coords[index]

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


# %% 6. Prostorově přesná 2.5D CNN architektura
model = nn.Sequential(
    # Komprese 16 hloubkových vrstev do 16 příznaků
    nn.Conv2d(Z_DIM, 16, kernel_size=1), nn.BatchNorm2d(16), nn.ReLU(),
    
    # 57x57 -> 28x28
    nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
    nn.Conv2d(32, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
    nn.MaxPool2d(2),
    
    # 28x28 -> 14x14
    nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
    nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
    nn.MaxPool2d(2),
    
    # 14x14 -> 7x7
    nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
    nn.MaxPool2d(2),
    
    # Zachová prostorovou mapu 7x7 (ví přesně, kde je střed výřezu)
    nn.Flatten(),
    nn.Dropout(0.3),
    nn.Linear(128 * 7 * 7, 128), nn.ReLU(),
    nn.Dropout(0.2),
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


# %% 7. Trénovací a validační smyčka s ukládáním nejlepšího modelu
print("Training started...")
best_dice = 0.0
model.train()
running_loss = 0.0

for step, (x, y) in enumerate(tqdm(train_loader, total=TRAINING_STEPS)):
    if step >= TRAINING_STEPS:
        break

    x, y = x.to(DEVICE), y.to(DEVICE)

    # Augmentace (8 symetrií čtverce)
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

        msg = f"Step {step+1:5d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Dice: {dice:.4f}"
        if dice > best_dice:
            best_dice = dice
            torch.save(model.state_dict(), "best_model.pth")
            msg += "  <-- NOVÝ REKORD (uloženo)"
        print(msg)
        model.train()

print(f"Training completed! Nejlepší Val Dice: {best_dice:.4f}")


# %% 8. Finální predikce s nejlepším modelem a uložení obrázků na disk
model.load_state_dict(torch.load("best_model.pth"))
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

pred_map = np.zeros((rect[3], rect[2]), dtype=np.float32)
for (y, x), p in zip(pixels_val_full, preds):
    pred_map[y - rect[1], x - rect[0]] = p

# Uložíme surovou mapu pravděpodobností
np.save("pred_map.npy", pred_map)

# Vykreslení a uložení porovnání do souboru
gt_crop = label_np[rect[1]:rect[1]+rect[3], rect[0]:rect[0]+rect[2]]

fig, axes = plt.subplots(1, 3, figsize=(16, 7))
axes[0].imshow(gt_crop, cmap='gray')
axes[0].set_title("Skutečnost (inklabels.png)")
axes[1].imshow(pred_map, cmap='gray', vmin=0, vmax=1)
axes[1].set_title(f"Predikce pravděpodobnost (Dice: {best_dice:.3f})")
axes[2].imshow(pred_map > 0.5, cmap='gray')
axes[2].set_title("Predikce práh > 0.5")
for ax in axes:
    ax.axis('off')
plt.tight_layout()
plt.savefig("vysledek_inkoust.png", dpi=200)
plt.close()

print("Hotovo! Výsledek uložen do 'vysledek_inkoust.png' a 'best_model.pth'.")

"""
(venv_vesuvio) sachavac@sachavac-LIFEBOOK-U749:~/Documents/Valencia/Admeav/vesuvio_project$ python 3dto2d_night.py 
Running on: cpu (threads: 8)
Loaded stack shape: torch.Size([16, 8181, 6330]) | RAM: 3.31 GB
Training started...
 10%|█████████████▋                                                                                                                           | 2499/25000 [21:20<4:37:34,  1.35it/s]Step  2500 | Train Loss: 1.0578 | Val Loss: 1.1485 | Val Dice: 0.6265  <-- NOVÝ REKORD (uloženo)
 20%|███████████████████████████▍                                                                                                             | 4999/25000 [48:44<2:44:18,  2.03it/s]Step  5000 | Train Loss: 0.9790 | Val Loss: 0.9310 | Val Dice: 0.7457  <-- NOVÝ REKORD (uloženo)
 30%|████████████████████████████████████████▍                                                                                              | 7499/25000 [1:12:55<2:08:00,  2.28it/s]Step  7500 | Train Loss: 0.9404 | Val Loss: 0.9655 | Val Dice: 0.7153
 40%|█████████████████████████████████████████████████████▉                                                                                 | 9999/25000 [1:36:21<2:10:07,  1.92it/s]Step 10000 | Train Loss: 0.8942 | Val Loss: 0.8985 | Val Dice: 0.7555  <-- NOVÝ REKORD (uloženo)
 50%|██████████████████████████████████████████████████████████████████▉                                                                   | 12499/25000 [1:59:57<1:37:43,  2.13it/s]Step 12500 | Train Loss: 0.8422 | Val Loss: 1.0303 | Val Dice: 0.7311
 60%|████████████████████████████████████████████████████████████████████████████████▍                                                     | 14999/25000 [2:23:39<1:24:56,  1.96it/s]Step 15000 | Train Loss: 0.7847 | Val Loss: 0.9105 | Val Dice: 0.7479
 70%|███████████████████████████████████████████████████████████████████████████████████████████████▏                                        | 17499/25000 [2:44:59<54:05,  2.31it/s]Step 17500 | Train Loss: 0.7313 | Val Loss: 0.8408 | Val Dice: 0.7797  <-- NOVÝ REKORD (uloženo)
 80%|████████████████████████████████████████████████████████████████████████████████████████████████████████████▊                           | 19999/25000 [3:05:12<36:50,  2.26it/s]Step 20000 | Train Loss: 0.6767 | Val Loss: 0.9308 | Val Dice: 0.7546
 90%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████▍             | 22499/25000 [7:06:55<17:43,  2.35it/s]Step 22500 | Train Loss: 0.6339 | Val Loss: 0.8260 | Val Dice: 0.7938  <-- NOVÝ REKORD (uloženo)
100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████▉| 24999/25000 [7:29:20<00:00,  1.73it/s]Step 25000 | Train Loss: 0.6173 | Val Loss: 0.8329 | Val Dice: 0.7942  <-- NOVÝ REKORD (uloženo)
100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 25000/25000 [7:31:52<00:00,  1.08s/it]
Training completed! Nejlepší Val Dice: 0.7942
Generuji finální mapu: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 650/650 [41:30<00:00,  3.83s/it]
Hotovo! Výsledek uložen do 'vysledek_inkoust.png' a 'best_model.pth'.
"""
