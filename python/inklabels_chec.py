import numpy as np
from PIL import Image

img = Image.open("../data/train/1/inklabels.png")
arr = np.array(img)

print("Mód obrázku (PIL):", img.mode)
print("Datový typ (dtype):", arr.dtype)
print("Min a Max hodnota:", arr.min(), arr.max())
print("Unikátní hodnoty:", np.unique(arr))
