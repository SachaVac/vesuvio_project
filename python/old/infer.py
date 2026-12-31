import os
import numpy as np
import pandas as pd
import tifffile
from PIL import Image
import torch
import torch.nn as nn
from tqdm import tqdm

# ==========================================
# 1. KONFIGURACE (musí sedět s tréninkem!)
# ==========================================
DATA_ROOT = "vesuvius-challenge-ink-detection"
MODEL_PATH = "tiny_unet_baseline.pth"
Z_START = 24
Z_END = 40
PATCH_SIZE = 64
STRIDE = 32          # Krok posuvného okna (32 = 50% překryv dlaždic pro hladší výsledek)
BATCH_SIZE = 64
THRESHOLD = 0.35     # Sníženo z 0.5 kvůli nízkým pravděpodobnostem v epoše 20
DEVICE = torch.device("cpu")

# ==========================================
# 2. DEFINICE STEJNÉHO MODELU
# ==========================================
class TinyUNet(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.enc1 = self._block(in_channels, 16)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = self._block(16, 32)
        self.pool2 = nn.MaxPool2d(2)
        self.bottleneck = self._block(32, 64)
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
# 3. INFERENCE PŘES SLIDING WINDOW
# ==========================================
def predict_fragment(model, frag_dir):
    print(f"\nNačítám data z {frag_dir}...")
    slices = []
    for z in range(Z_START, Z_END):
        path = os.path.join(frag_dir, "surface_volume", f"{z:02d}.tif")
        slices.append(tifffile.imread(path).astype(np.float32) / 65535.0)
    volume = np.stack(slices, axis=0)
    mask = np.array(Image.open(os.path.join(frag_dir, "mask.png"))) > 0
    
    _, H, W = volume.shape
    
    # Připravíme pole pro sčítání pravděpodobností a počet překryvů
    prob_map = np.zeros((H, W), dtype=np.float32)
    count_map = np.zeros((H, W), dtype=np.float32)

    # Vygenerujeme mřížku souřadnic pro posuvné okno
    ys = list(range(0, H - PATCH_SIZE + 1, STRIDE))
    if ys[-1] != H - PATCH_SIZE:
        ys.append(H - PATCH_SIZE)
    xs = list(range(0, W - PATCH_SIZE + 1, STRIDE))
    if xs[-1] != W - PATCH_SIZE:
        xs.append(W - PATCH_SIZE)

    coords = []
    for y in ys:
        for x in xs:
            # Zpracujeme jen dlaždice, kde je alespoň kousek papyru
            if mask[y : y + PATCH_SIZE, x : x + PATCH_SIZE].any():
                coords.append((y, x))

    model.eval()
    with torch.no_grad():
        for i in tqdm(range(0, len(coords), BATCH_SIZE), desc="Inference"):
            batch_coords = coords[i : i + BATCH_SIZE]
            batch_patches = np.stack([
                volume[:, y : y + PATCH_SIZE, x : x + PATCH_SIZE]
                for (y, x) in batch_coords
            ])
            
            tensor_x = torch.from_numpy(batch_patches).to(DEVICE)
            preds = torch.sigmoid(model(tensor_x)).squeeze(1).cpu().numpy()

            for (y, x), pred_patch in zip(batch_coords, preds):
                prob_map[y : y + PATCH_SIZE, x : x + PATCH_SIZE] += pred_patch
                count_map[y : y + PATCH_SIZE, x : x + PATCH_SIZE] += 1.0

    # Zprůměrujeme překrývající se predikce a vynulujeme místa mimo papyrus
    prob_map = np.divide(prob_map, count_map, out=np.zeros_like(prob_map), where=count_map > 0)
    prob_map[~mask] = 0.0
    
    return prob_map

# ==========================================
# 4. RUN-LENGTH ENCODING (RLE) PRO KAGGLE
# ==========================================
def rle_encode(binary_mask):
    """
    Převede 2D binární masku (0/1) na soutěžní RLE formát:
    řádek po řádku (C-order), indexováno od 1.
    """
    pixels = binary_mask.flatten()
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(str(x) for x in runs)

# ==========================================
# 5. HLAVNÍ BĚH
# ==========================================
def main():
    model = TinyUNet(in_channels=Z_END - Z_START).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))

    # --- A) VIZUÁLNÍ KONTROLA NA TRAIN/1 ---
    val_dir = os.path.join(DATA_ROOT, "train", "1")
    prob_map = predict_fragment(model, val_dir)
    
    print(f"Max pravděpodobnost v obraze: {prob_map.max():.4f}, Průměr: {prob_map.mean():.4f}")
    
    # Uložíme si syrovou heatmapu pravděpodobností (odstíny šedi) i binární predikci
    Image.fromarray((prob_map * 255).astype(np.uint8)).save("val1_probs.png")
    binary_pred = (prob_map > THRESHOLD).astype(np.uint8)
    Image.fromarray(binary_pred * 255).save("val1_binary_pred.png")
    print("Uloženo 'val1_probs.png' (mapa jistoty) a 'val1_binary_pred.png' (binární maska).")

    # --- B) VYGENEROVÁNÍ SUBMISSION.CSV PRO TEST ---
    submission_rows = []
    for test_id in ["a", "b"]:
        test_dir = os.path.join(DATA_ROOT, "test", test_id)
        test_probs = predict_fragment(model, test_dir)
        test_binary = (test_probs > THRESHOLD).astype(np.uint8)
        rle = rle_encode(test_binary)
        submission_rows.append({"Id": test_id, "Predicted": rle})

    df = pd.DataFrame(submission_rows)
    df.to_csv("submission.csv", index=False)
    print("\nHotovo! Soubor 'submission.csv' je připraven.")

if __name__ == "__main__":
    main()
