import os
import time
import random
import numpy as np
import tifffile
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# ==========================================
# 1. KONFIGURACE (širší Z-záběr + větší patch)
# ==========================================
DATA_ROOT = "vesuvius-challenge-ink-detection"
TRAIN_FRAG = os.path.join(DATA_ROOT, "train", "1")

Z_START = 16             # Širší záběr vrstev (16 až 48 = 32 vrstev)
Z_END = 48
Z_STEP = 1               # 1 = všech 32 vrstev (pokud by bylo pomalé na RAM/CPU, dej 2 -> 16 vrstev)
PATCH_SIZE = 128         # 4x větší plocha výřezu než 64x64 -> model uvidí celé tahy písmen
SAMPLES_PER_EPOCH = 1000
BATCH_SIZE = 16          # Menší batch kvůli 128x128 patchům (šetří RAM a stabilizuje gradient)
EPOCHS = 15
LR = 5e-4
SEED = 42
DEVICE = torch.device("cpu")

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

# ==========================================
# 2. NAČTENÍ + Z-SCORE NORMALIZACE UVNITŘ MASKY
# ==========================================
def load_and_normalize_fragment(frag_dir):
    z_indices = list(range(Z_START, Z_END, Z_STEP))
    print(f"Načítám {len(z_indices)} vrstev ({Z_START}..{Z_END-1}, krok {Z_STEP})...")
    
    slices = []
    for z in z_indices:
        path = os.path.join(frag_dir, "surface_volume", f"{z:02d}.tif")
        slices.append(tifffile.imread(path).astype(np.float32))
    volume = np.stack(slices, axis=0)  # (Z, H, W)

    mask = np.array(Image.open(os.path.join(frag_dir, "mask.png"))) > 0
    labels = (np.array(Image.open(os.path.join(frag_dir, "inklabels.png"))) > 0).astype(np.float32)

    # KLÍČOVÁ OPRAVA: Z-score normalizace počítaná jen přes pixely papyru (uvnitř masky)
    valid_voxels = volume[:, mask]
    mean = valid_voxels.mean()
    std = valid_voxels.std()
    volume = (volume - mean) / (std + 1e-6)
    volume[:, ~mask] = 0.0  # Okolí papyru vynulujeme

    print(f"Normalizováno (mean={mean:.1f}, std={std:.1f}) | Tvar: {volume.shape} | RAM: {volume.nbytes/1e6:.0f} MB")
    return volume, mask, labels

# ==========================================
# 3. DATASET S POSUNEM V OSE Z (Z-JITTER)
# ==========================================
class VesuviusRichDataset(Dataset):
    def __init__(self, volume, mask, labels, y_range, patch_size, num_samples, is_train=True):
        self.volume = volume
        self.labels = labels
        self.patch_size = patch_size
        self.num_samples = num_samples
        self.is_train = is_train

        y_min, y_max = y_range
        valid_mask = mask[y_min : y_max - patch_size, : -patch_size]
        ys, xs = np.where(valid_mask)
        # Hustší vzorkování souřadnic
        self.coords = list(zip(ys[::24] + y_min, xs[::24]))

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        y, x = random.choice(self.coords)
        if self.is_train:
            y = max(0, min(y + random.randint(-16, 16), self.volume.shape[1] - self.patch_size))
            x = max(0, min(x + random.randint(-16, 16), self.volume.shape[2] - self.patch_size))

        x_patch = self.volume[:, y : y + self.patch_size, x : x + self.patch_size]
        y_patch = self.labels[y : y + self.patch_size, x : x + self.patch_size]

        if self.is_train:
            # 1) Prostorové augmentace (flip + 90° rotace)
            if random.random() > 0.5:
                x_patch = np.flip(x_patch, axis=2)
                y_patch = np.flip(y_patch, axis=1)
            if random.random() > 0.5:
                k = random.randint(1, 3)
                x_patch = np.rot90(x_patch, k, axes=(1, 2))
                y_patch = np.rot90(y_patch, k, axes=(0, 1))
            
            # 2) Z-shift augmentace (simuluje zvlnění papyru posunem o +-2 vrstvy)
            shift = random.randint(-2, 2)
            if shift != 0:
                x_patch = np.roll(x_patch, shift=shift, axis=0)

        return torch.from_numpy(x_patch.copy()), torch.from_numpy(y_patch.copy()).unsqueeze(0)

# ==========================================
# 4. DVĚ VYLEPŠENÉ ARCHITEKTURY PRO CPU
# ==========================================

# Model A: 2.5D U-Net s větším zorným polem (3 úrovně downsamplingu pro 128x128)
class ImprovedUNet25D(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.enc1 = self._block(in_channels, 24)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = self._block(24, 48)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = self._block(48, 96)
        self.pool3 = nn.MaxPool2d(2)

        self.bottleneck = self._block(96, 128)

        self.up3 = nn.ConvTranspose2d(128, 96, 2, stride=2)
        self.dec3 = self._block(192, 96)
        self.up2 = nn.ConvTranspose2d(96, 48, 2, stride=2)
        self.dec2 = self._block(96, 48)
        self.up1 = nn.ConvTranspose2d(48, 24, 2, stride=2)
        self.dec1 = self._block(48, 24)
        self.out = nn.Conv2d(24, 1, 1)

    def _block(self, in_c, out_c):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        b = self.bottleneck(self.pool3(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.out(d1)

# Model B: 3D-to-2D s využitím Z-gradientu (rozdílů sousedních vrstev) + 2D U-Net dekodér
class Hybrid3DTo2D(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        # 3D enkodér zpracuje surová data i jejich vertikální derivaci (2 kanály v 3D)
        self.enc3d = nn.Sequential(
            nn.Conv3d(2, 12, kernel_size=(3, 3, 3), padding=1, bias=False),
            nn.BatchNorm3d(12),
            nn.SiLU(inplace=True),
            nn.MaxPool3d(kernel_size=(2, 1, 1)),  # Z -> Z/2
            nn.Conv3d(12, 24, kernel_size=(3, 3, 3), padding=1, bias=False),
            nn.BatchNorm3d(24),
            nn.SiLU(inplace=True),
            nn.MaxPool3d(kernel_size=(2, 1, 1)),  # Z/2 -> Z/4
            nn.Conv3d(24, 32, kernel_size=(3, 3, 3), padding=1, bias=False),
            nn.BatchNorm3d(32),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool3d((2, None, None)) # Stlačí Z na 2 reprezentativní roviny
        )
        # 32 kanálů * 2 roviny = 64 2D kanálů -> lehký 2D U-Net dekodér pro prostorový kontext
        self.unet2d = ImprovedUNet25D(in_channels=64)

    def forward(self, x):
        # x: (B, Z, H, W)
        # Spočítáme vertikální gradient (rozdíl mezi vrstvami v ose Z)
        z_grad = torch.diff(x, dim=1, prepend=x[:, :1, :, :])
        x_3d = torch.stack([x, z_grad], dim=1)  # (B, 2, Z, H, W)
        
        feat = self.enc3d(x_3d)
        B, C, Z, H, W = feat.shape
        feat_2d = feat.view(B, C * Z, H, W)
        return self.unet2d(feat_2d)

# ==========================================
# 5. LOSS, METRIKA A INFERENCE
# ==========================================
class BCEDiceLoss(nn.Module):
    def __init__(self, pos_weight=2.0):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]))

    def forward(self, logits, targets):
        bce_loss = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        intersection = (probs * targets).sum()
        dice_loss = 1 - (2. * intersection + 1e-6) / (probs.sum() + targets.sum() + 1e-6)
        return 0.5 * bce_loss + 0.5 * dice_loss

def calc_f05(probs, targets, threshold):
    preds = (probs > threshold).astype(np.float32)
    tp = (preds * targets).sum()
    fp = (preds * (1 - targets)).sum()
    fn = ((1 - preds) * targets).sum()
    return (1.25 * tp) / (1.25 * tp + 0.25 * fn + fp + 1e-7)

def infer_region(model, volume, mask, y_range):
    y_min, y_max = y_range
    sub_vol = volume[:, y_min:y_max, :]
    sub_mask = mask[y_min:y_max, :]
    _, H, W = sub_vol.shape

    prob_map = np.zeros((H, W), dtype=np.float32)
    count_map = np.zeros((H, W), dtype=np.float32)
    stride = PATCH_SIZE // 2

    ys = sorted(set(list(range(0, H - PATCH_SIZE + 1, stride)) + [H - PATCH_SIZE]))
    xs = sorted(set(list(range(0, W - PATCH_SIZE + 1, stride)) + [W - PATCH_SIZE]))
    coords = [(y, x) for y in ys for x in xs if sub_mask[y:y+PATCH_SIZE, x:x+PATCH_SIZE].any()]

    model.eval()
    with torch.no_grad():
        for i in range(0, len(coords), 32):
            batch_c = coords[i:i+32]
            batch_x = np.stack([sub_vol[:, y:y+PATCH_SIZE, x:x+PATCH_SIZE] for (y, x) in batch_c])
            preds = torch.sigmoid(model(torch.from_numpy(batch_x).to(DEVICE))).squeeze(1).numpy()
            for (y, x), p in zip(batch_c, preds):
                prob_map[y:y+PATCH_SIZE, x:x+PATCH_SIZE] += p
                count_map[y:y+PATCH_SIZE, x:x+PATCH_SIZE] += 1.0

    prob_map = np.divide(prob_map, count_map, out=np.zeros_like(prob_map), where=count_map > 0)
    prob_map[~sub_mask] = 0.0
    return prob_map

def run_experiment(name, model, train_loader, val_loader, volume, mask, labels, split_y):
    print(f"\n{'='*60}\nTrénuji: {name} ({sum(p.numel() for p in model.parameters()):,} param.)\n{'='*60}")
    model.to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)
    criterion = BCEDiceLoss(pos_weight=2.0)

    best_val_loss = float("inf")
    best_weights = None
    t0 = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        t_loss = 0.0
        for x, y in tqdm(train_loader, desc=f"Epocha {epoch:02d}/{EPOCHS}", leave=False):
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            t_loss += loss.item()
        scheduler.step()

        model.eval()
        v_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                v_loss += criterion(model(x), y).item()
        v_loss /= len(val_loader)

        if v_loss < best_val_loss:
            best_val_loss = v_loss
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        print(f"Epocha {epoch:02d} | Train Loss: {t_loss/len(train_loader):.4f} | Val Loss: {v_loss:.4f} | LR: {scheduler.get_last_lr()[0]:.1e}")

    model.load_state_dict(best_weights)
    H = volume.shape[1]
    prob_map = infer_region(model, volume, mask, (split_y, H))
    target_map = labels[split_y:H, :]

    best_f05, best_th = 0.0, 0.5
    for th in np.arange(0.20, 0.85, 0.05):
        score = calc_f05(prob_map, target_map, th)
        if score > best_f05:
            best_f05, best_th = score, th

    print(f"--> {name} HOTOVO za {time.time()-t0:.1f}s | Best Val Loss: {best_val_loss:.4f} | Test F0.5: {best_f05:.4f} (práh {best_th:.2f})")
    return prob_map, best_f05, best_th

# ==========================================
# 6. SPUŠTĚNÍ A VIZUÁLNÍ POROVNÁNÍ
# ==========================================
def main():
    seed_everything(SEED)
    volume, mask, labels = load_and_normalize_fragment(TRAIN_FRAG)
    in_channels = volume.shape[0]
    _, H, W = volume.shape
    split_y = int(H * 0.75)

    train_ds = VesuviusRichDataset(volume, mask, labels, (0, split_y), PATCH_SIZE, SAMPLES_PER_EPOCH, is_train=True)
    val_ds = VesuviusRichDataset(volume, mask, labels, (split_y, H), PATCH_SIZE, SAMPLES_PER_EPOCH // 4, is_train=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    prob_25d, f05_25d, th_25d = run_experiment(
        "A_Improved_UNet_2.5D", ImprovedUNet25D(in_channels), train_loader, val_loader, volume, mask, labels, split_y
    )
    prob_3d, f05_3d, th_3d = run_experiment(
        "B_Hybrid_3D_to_2D", Hybrid3DTo2D(in_channels), train_loader, val_loader, volume, mask, labels, split_y
    )

    # Vytvoření srovnávacího obrázku vedle sebe: [Skutečnost | 2.5D U-Net | 3D-to-2D]
    gt_vis = (labels[split_y:H, :] * 255).astype(np.uint8)
    p25_vis = (prob_25d * 255).astype(np.uint8)
    p3d_vis = (prob_3d * 255).astype(np.uint8)
    
    combined = np.concatenate([gt_vis, p25_vis, p3d_vis], axis=1)
    Image.fromarray(combined).save("comparison_visual.png")
    print("\nUloženo 'comparison_visual.png' (Vlevo: Ground Truth | Uprostřed: 2.5D | Vpravo: 3D-to-2D).")

if __name__ == "__main__":
    main()
