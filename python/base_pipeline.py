import os
import random
import numpy as np
import tifffile
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# ==========================================
# 1. KONFIGURACE (snadno laditelné parametry)
# ==========================================
DATA_DIR = "vesuvius-challenge-ink-detection/train/1"
Z_START = 24          # Od které vrstvy bereme (střed je kolem 32)
Z_END = 40            # Do které vrstvy bereme -> celkem 16 kanálů
PATCH_SIZE = 64       # Velikost výřezu (64x64 px je pro CPU velmi rychlé)
SAMPLES_PER_EPOCH = 800  # Kolik náhodných výřezů projde za 1 epochu
BATCH_SIZE = 32
EPOCHS = 20
LR = 1e-3
DEVICE = torch.device("cpu")

# ==========================================
# 2. NAČTENÍ DAT DO RAM (pouze 1 fragment)
# ==========================================
def load_fragment(frag_dir, z_start, z_end):
    print(f"Načítám vrstvy {z_start} až {z_end - 1} z {frag_dir}...")
    slices = []
    for z in range(z_start, z_end):
        path = os.path.join(frag_dir, "surface_volume", f"{z:02d}.tif")
        # Převod z uint16 (0..65535) na float32 (0..1)
        img = tifffile.imread(path).astype(np.float32) / 65535.0
        slices.append(img)
    
    # Výsledný tvar: (Počet_vrstev, Výška, Šířka) -> připraveno pro PyTorch (C, H, W)
    volume = np.stack(slices, axis=0)
    
    mask = np.array(Image.open(os.path.join(frag_dir, "mask.png"))) > 0
    labels = (np.array(Image.open(os.path.join(frag_dir, "inklabels.png"))) > 0).astype(np.float32)
    
    print(f"Hotovo! Tvar 3D bloku: {volume.shape}, využití RAM: {volume.nbytes / 1e6:.1f} MB")
    return volume, mask, labels

# ==========================================
# 3. DATASET (vykrajování náhodných dlaždic)
# ==========================================
class VesuviusPatchDataset(Dataset):
    def __init__(self, volume, mask, labels, y_range, patch_size, num_samples):
        self.volume = volume
        self.labels = labels
        self.patch_size = patch_size
        self.num_samples = num_samples
        
        # Najdeme všechny platné souřadnice uvnitř masky (kde je papyrus)
        # Omezíme se na zadaný rozsah řádků (y_range), abychom oddělili train a val
        y_min, y_max = y_range
        valid_mask = mask[y_min : y_max - patch_size, : -patch_size]
        ys, xs = np.where(valid_mask)
        
        # Uložíme si jen každých 16 pixelů jako kandidáty pro levý horní roh patche
        self.coords = list(zip(ys[::16] + y_min, xs[::16]))

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # Náhodně vybereme souřadnici z platné oblasti
        y, x = random.choice(self.coords)
        
        # Drobný náhodný posun (jitter), ať nekoukáme pořád na stejná místa
        y += random.randint(-8, 8)
        x += random.randint(-8, 8)
        y = max(0, min(y, self.volume.shape[1] - self.patch_size))
        x = max(0, min(x, self.volume.shape[2] - self.patch_size))

        x_patch = self.volume[:, y : y + self.patch_size, x : x + self.patch_size]
        y_patch = self.labels[y : y + self.patch_size, x : x + self.patch_size]

        # Jednoduchá augmentace: náhodné otočení
        if random.random() > 0.5:
            x_patch = np.flip(x_patch, axis=2).copy()
            y_patch = np.flip(y_patch, axis=1).copy()

        return torch.from_numpy(x_patch), torch.from_numpy(y_patch).unsqueeze(0)

# ==========================================
# 4. VELMI LEHKÝ MODEL (Mini 2.5D U-Net)
# ==========================================
class TinyUNet(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        # Encoder
        self.enc1 = self._block(in_channels, 16)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = self._block(16, 32)
        self.pool2 = nn.MaxPool2d(2)
        
        # Bottleneck
        self.bottleneck = self._block(32, 64)
        
        # Decoder
        self.up2 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec2 = self._block(64, 32)
        self.up1 = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
        self.dec1 = self._block(32, 16)
        
        self.out = nn.Conv2d(16, 1, kernel_size=1)

    def _block(self, in_c, out_c):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        b = self.bottleneck(self.pool2(e2))
        
        d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.out(d1)

# ==========================================
# 5. METRIKA F0.5 (soutěžní metrika)
# ==========================================
def compute_f05(preds_logits, targets, threshold=0.5, eps=1e-7):
    probs = torch.sigmoid(preds_logits)
    preds = (probs > threshold).float()
    
    tp = (preds * targets).sum().item()
    fp = (preds * (1 - targets)).sum().item()
    fn = ((1 - preds) * targets).sum().item()
    
    beta = 0.5
    f05 = ((1 + beta**2) * tp) / ((1 + beta**2) * tp + (beta**2) * fn + fp + eps)
    return f05

# ==========================================
# 6. TRÉNINK A VALIDACE
# ==========================================
def main():
    volume, mask, labels = load_fragment(DATA_DIR, Z_START, Z_END)
    _, H, W = volume.shape

    # Rozdělíme fragment 1 prostorově: horních 75 % na trénink, spodních 25 % na validaci
    split_y = int(H * 0.75)
    
    train_ds = VesuviusPatchDataset(volume, mask, labels, (0, split_y), PATCH_SIZE, SAMPLES_PER_EPOCH)
    val_ds = VesuviusPatchDataset(volume, mask, labels, (split_y, H), PATCH_SIZE, SAMPLES_PER_EPOCH // 4)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = TinyUNet(in_channels=Z_END - Z_START).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    # BCEWithLogitsLoss je stabilnější a vhodná pro binární segmentaci
    criterion = nn.BCEWithLogitsLoss()

    print(f"\nSpouštím trénink na {DEVICE} ({sum(p.numel() for p in model.parameters())} parametrů)...")
    
    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        for x, y in tqdm(train_loader, desc=f"Epocha {epoch}/{EPOCHS}", leave=False):
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        # Validace
        model.eval()
        val_loss = 0.0
        val_f05 = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                out = model(x)
                val_loss += criterion(out, y).item()
                val_f05 += compute_f05(out, y, threshold=0.5)

        print(f"Epocha {epoch:02d} | Train Loss: {train_loss/len(train_loader):.4f} | "
              f"Val Loss: {val_loss/len(val_loader):.4f} | Val F0.5: {val_f05/len(val_loader):.4f}")

    # Uložení vah modelu
    torch.save(model.state_dict(), "tiny_unet_baseline.pth")
    print("\nModel uložen jako 'tiny_unet_baseline.pth'.")

if __name__ == "__main__":
    main()
