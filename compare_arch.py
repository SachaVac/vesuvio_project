import os
import time
import random
import numpy as np
import pandas as pd
import tifffile
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp
from tqdm import tqdm

# ==========================================
# 1. KONFIGURACE EXPERIMENTU
# ==========================================
DATA_ROOT = "vesuvius-challenge-ink-detection"
TRAIN_FRAG = os.path.join(DATA_ROOT, "train", "1")
Z_START = 24
Z_END = 40               # 16 vrstev
IN_CHANNELS = Z_END - Z_START
PATCH_SIZE = 64          # Dělitelné 32 (nutné pro SegFormer a ConvNeXt)
SAMPLES_PER_EPOCH = 800
BATCH_SIZE = 32
EPOCHS = 8
LR = 1e-3
SEED = 42
DEVICE = torch.device("cpu")

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

# ==========================================
# 2. NAČTENÍ A PŘÍPRAVA DAT
# ==========================================
def load_fragment(frag_dir, has_labels=True):
    slices = []
    for z in range(Z_START, Z_END):
        path = os.path.join(frag_dir, "surface_volume", f"{z:02d}.tif")
        img = tifffile.imread(path).astype(np.float32) / 65535.0
        slices.append(img)
    volume = np.stack(slices, axis=0)
    mask = np.array(Image.open(os.path.join(frag_dir, "mask.png"))) > 0
    
    labels = None
    if has_labels:
        labels = (np.array(Image.open(os.path.join(frag_dir, "inklabels.png"))) > 0).astype(np.float32)
    return volume, mask, labels

class VesuviusPatchDataset(Dataset):
    def __init__(self, volume, mask, labels, y_range, patch_size, num_samples):
        self.volume = volume
        self.labels = labels
        self.patch_size = patch_size
        self.num_samples = num_samples
        
        y_min, y_max = y_range
        valid_mask = mask[y_min : y_max - patch_size, : -patch_size]
        ys, xs = np.where(valid_mask)
        self.coords = list(zip(ys[::16] + y_min, xs[::16]))

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        y, x = random.choice(self.coords)
        y = max(0, min(y + random.randint(-8, 8), self.volume.shape[1] - self.patch_size))
        x = max(0, min(x + random.randint(-8, 8), self.volume.shape[2] - self.patch_size))

        x_patch = self.volume[:, y : y + self.patch_size, x : x + self.patch_size]
        y_patch = self.labels[y : y + self.patch_size, x : x + self.patch_size]

        # Augmentace: náhodné otočení a rotace o 90 stupňů
        if random.random() > 0.5:
            x_patch = np.flip(x_patch, axis=2)
            y_patch = np.flip(y_patch, axis=1)
        if random.random() > 0.5:
            k = random.randint(1, 3)
            x_patch = np.rot90(x_patch, k, axes=(1, 2))
            y_patch = np.rot90(y_patch, k, axes=(0, 1))

        return torch.from_numpy(x_patch.copy()), torch.from_numpy(y_patch.copy()).unsqueeze(0)

# ==========================================
# 3. DEFINICE ARCHITEKTUR K POROVNÁNÍ
# ==========================================

# A) Klasický lehký 2.5D U-Net
class TinyUNet(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.enc1 = self._block(in_channels, 16)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = self._block(16, 32)
        self.pool2 = nn.MaxPool2d(2)
        self.bottleneck = self._block(32, 64)
        self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec2 = self._block(64, 32)
        self.up1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.dec1 = self._block(32, 16)
        self.out = nn.Conv2d(16, 1, 1)

    def _block(self, in_c, out_c):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1), nn.BatchNorm2d(out_c), nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1), nn.BatchNorm2d(out_c), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        b = self.bottleneck(self.pool2(e2))
        d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.out(d1)

# B) Lehká 3D-to-2D síť (zpracuje Z-osu 3D konvolucemi, pak redukuje do 2D)
class Lite3DTo2D(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        # Vstup: (B, 1, Z, H, W)
        self.conv3d = nn.Sequential(
            nn.Conv3d(1, 8, kernel_size=(3, 3, 3), padding=1),
            nn.BatchNorm3d(8),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(2, 1, 1)),  # Zmenší Z z 16 na 8
            nn.Conv3d(8, 16, kernel_size=(3, 3, 3), padding=1),
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(2, 1, 1)),  # Zmenší Z z 8 na 4
        )
        # Převod na 2D: (B, 16 * 4, H, W) -> 2D dekodér
        self.dec2d = nn.Sequential(
            nn.Conv2d(16 * (in_channels // 4), 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=1)
        )

    def forward(self, x):
        # x přichází jako (B, Z, H, W) -> přidáme kanálovou dimenzi pro 3D konvoluci
        x = x.unsqueeze(1)
        feat3d = self.conv3d(x)
        B, C, Z, H, W = feat3d.shape
        feat2d = feat3d.view(B, C * Z, H, W)
        return self.dec2d(feat2d)

def get_models(in_channels):
    return {
        "1_TinyUNet_2.5D": TinyUNet(in_channels),
        "2_SegFormer_MiT_B0": smp.Segformer(
            encoder_name="mit_b0", encoder_weights="imagenet", in_channels=in_channels, classes=1
        ),
        "3_ConvNeXt_Nano": smp.FPN(
            encoder_name="tu-convnext_nano", encoder_weights="imagenet", in_channels=in_channels, classes=1
        ),
        "4_Lite3DTo2D_CNN": Lite3DTo2D(in_channels),
    }

# ==========================================
# 4. METRIKY A LOSS FUNKCE (BCE + Dice)
# ==========================================
class BCEDiceLoss(nn.Module):
    def __init__(self, pos_weight=2.0):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]))

    def forward(self, logits, targets):
        bce_loss = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        smooth = 1e-6
        intersection = (probs * targets).sum()
        dice_loss = 1 - (2. * intersection + smooth) / (probs.sum() + targets.sum() + smooth)
        return 0.5 * bce_loss + 0.5 * dice_loss

def calc_f05_from_probs(probs, targets, threshold, eps=1e-7):
    preds = (probs > threshold).astype(np.float32)
    tp = (preds * targets).sum()
    fp = (preds * (1 - targets)).sum()
    fn = ((1 - preds) * targets).sum()
    beta = 0.5
    return ((1 + beta**2) * tp) / ((1 + beta**2) * tp + (beta**2) * fn + fp + eps)

# ==========================================
# 5. TRÉNINK A SLIDING WINDOW EVALUACE
# ==========================================
def infer_region(model, volume, mask, y_range):
    y_min, y_max = y_range
    sub_vol = volume[:, y_min:y_max, :]
    sub_mask = mask[y_min:y_max, :]
    _, H, W = sub_vol.shape

    prob_map = np.zeros((H, W), dtype=np.float32)
    count_map = np.zeros((H, W), dtype=np.float32)
    stride = PATCH_SIZE // 2

    ys = list(range(0, H - PATCH_SIZE + 1, stride)) + [H - PATCH_SIZE]
    xs = list(range(0, W - PATCH_SIZE + 1, stride)) + [W - PATCH_SIZE]
    coords = [(y, x) for y in sorted(set(ys)) for x in sorted(set(xs))
              if sub_mask[y:y+PATCH_SIZE, x:x+PATCH_SIZE].any()]

    model.eval()
    start_t = time.time()
    with torch.no_grad():
        for i in range(0, len(coords), 64):
            batch_c = coords[i:i+64]
            batch_x = np.stack([sub_vol[:, y:y+PATCH_SIZE, x:x+PATCH_SIZE] for (y, x) in batch_c])
            preds = torch.sigmoid(model(torch.from_numpy(batch_x).to(DEVICE))).squeeze(1).numpy()
            for (y, x), p in zip(batch_c, preds):
                prob_map[y:y+PATCH_SIZE, x:x+PATCH_SIZE] += p
                count_map[y:y+PATCH_SIZE, x:x+PATCH_SIZE] += 1.0

    infer_time = time.time() - start_t
    prob_map = np.divide(prob_map, count_map, out=np.zeros_like(prob_map), where=count_map > 0)
    prob_map[~sub_mask] = 0.0
    return prob_map, infer_time

def train_and_evaluate(name, model, train_loader, val_loader, volume, mask, labels, split_y):
    print(f"\n{'='*60}\nTrénuji model: {name} ({sum(p.numel() for p in model.parameters()):,} param.)\n{'='*60}")
    model.to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    criterion = BCEDiceLoss(pos_weight=2.5)

    best_val_loss = float("inf")
    best_weights = None
    t0 = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        t_loss = 0.0
        for x, y in tqdm(train_loader, desc=f"Epocha {epoch}/{EPOCHS}", leave=False):
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            t_loss += loss.item()

        model.eval()
        v_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                v_loss += criterion(model(x), y).item()
        v_loss /= len(val_loader)

        if v_loss < best_val_loss:
            best_val_loss = v_loss
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        print(f"Epocha {epoch:02d} | Train Loss: {t_loss/len(train_loader):.4f} | Val Loss: {v_loss:.4f}")

    train_time = time.time() - t0
    model.load_state_dict(best_weights)
    torch.save(best_weights, f"{name}.pth")

    # Plná inference na testovací/validační zóně (spodních 25 % fragmentu 1)
    print(f"Spouštím plnou inferenci na testovací oblasti pro {name}...")
    H = volume.shape[1]
    prob_map, infer_time = infer_region(model, volume, mask, (split_y, H))
    target_map = labels[split_y:H, :]

    # Hledání nejlepšího prahu pro F0.5
    best_f05 = 0.0
    best_th = 0.5
    for th in np.arange(0.15, 0.80, 0.05):
        score = calc_f05_from_probs(prob_map, target_map, th)
        if score > best_f05:
            best_f05 = score
            best_th = th

    print(f"--> Výsledek {name}: Nejlepší F0.5 = {best_f05:.4f} (při prahu {best_th:.2f})")
    return {
        "Model": name,
        "Parametry": sum(p.numel() for p in model.parameters()),
        "Best_Val_Loss": round(best_val_loss, 4),
        "Test_F0.5": round(best_f05, 4),
        "Optimal_Threshold": round(best_th, 2),
        "Train_Time_s": round(train_time, 1),
        "Infer_Time_s": round(infer_time, 1),
        "prob_map": prob_map
    }

# ==========================================
# 6. RLE A HLAVNÍ ORCHESTRÁTOR
# ==========================================
def rle_encode(binary_mask):
    pixels = binary_mask.flatten()
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(str(x) for x in runs)

def main():
    seed_everything(SEED)
    print("Načítám fragment 1 do RAM...")
    volume, mask, labels = load_fragment(TRAIN_FRAG, has_labels=True)
    _, H, W = volume.shape
    split_y = int(H * 0.75)

    train_ds = VesuviusPatchDataset(volume, mask, labels, (0, split_y), PATCH_SIZE, SAMPLES_PER_EPOCH)
    val_ds = VesuviusPatchDataset(volume, mask, labels, (split_y, H), PATCH_SIZE, SAMPLES_PER_EPOCH // 4)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    models = get_models(IN_CHANNELS)
    results = []

    for name, model in models.items():
        res = train_and_evaluate(name, model, train_loader, val_loader, volume, mask, labels, split_y)
        results.append(res)

    # Souhrnná tabulka
    summary_df = pd.DataFrame([{k: v for k, v in r.items() if k != "prob_map"} for r in results])
    summary_df = summary_df.sort_values(by="Test_F0.5", ascending=False)
    print("\n" + "="*70)
    print("FINÁLNÍ SROVNÁNÍ ARCHITEKTUR:")
    print("="*70)
    print(summary_df.to_string(index=False))
    summary_df.to_csv("benchmark_results.csv", index=False)

    # Uložení vizuální predikce nejlepšího modelu na testovací zóně
    winner = max(results, key=lambda x: x["Test_F0.5"])
    print(f"\nVítězný model: {winner['Model']} (F0.5 = {winner['Test_F0.5']})")
    Image.fromarray((winner["prob_map"] * 255).astype(np.uint8)).save("winner_test_probs.png")
    
    # Vygenerování submission.csv pomocí vítězného modelu
    best_model = models[winner["Model"]]
    best_model.load_state_dict(torch.load(f"{winner['Model']}.pth"))
    
    sub_rows = []
    for tid in ["a", "b"]:
        t_vol, t_mask, _ = load_fragment(os.path.join(DATA_ROOT, "test", tid), has_labels=False)
        t_probs, _ = infer_region(best_model, t_vol, t_mask, (0, t_vol.shape[1]))
        t_bin = (t_probs > winner["Optimal_Threshold"]).astype(np.uint8)
        sub_rows.append({"Id": tid, "Predicted": rle_encode(t_bin)})

    pd.DataFrame(sub_rows).to_csv("submission.csv", index=False)
    print("Uloženo 'benchmark_results.csv', 'winner_test_probs.png' a 'submission.csv'.")

if __name__ == "__main__":
    main()
