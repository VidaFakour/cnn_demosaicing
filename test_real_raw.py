import numpy as np
import torch
import cv2
import matplotlib.pyplot as plt
from model import DemosaicCNN

device = ("mps" if torch.backends.mps.is_available() else "cpu")
model = DemosaicCNN().to(device)
model.load_state_dict(torch.load("demosaic_cnn.pth", map_location=device))
model.eval()

W, H = 3848, 2168
RAW_PATH = "0022_lux_253_w_3848_h2168_12bits.raw"

raw = np.fromfile(RAW_PATH, dtype="<u2")
raw = raw.reshape(H, W)

raw_norm = raw.astype(np.float32)/4095.0

mosaic = np.zeros((H, W, 3), dtype=np.float32)

mosaic[0::2, 0::2, 1] = raw_norm[0::2, 0::2]  # G
mosaic[0::2, 1::2, 0] = raw_norm[0::2, 1::2]  # R
mosaic[1::2, 0::2, 2] = raw_norm[1::2, 0::2]  # B
mosaic[1::2, 1::2, 1] = raw_norm[1::2, 1::2]  # G


raw_8bit = (raw_norm * 255).astype(np.uint8)
bilinear = cv2.cvtColor(raw_8bit, cv2.COLOR_BayerGB2RGB)

with torch.no_grad():
    tensor = torch.from_numpy(mosaic).permute(2, 0, 1).unsqueeze(0).to(device)
    cnn_out = model(tensor).clamp(0, 1)[0].cpu().permute(1, 2, 0).numpy()

cv2.imwrite("real_raw_bilinear.png", cv2.cvtColor(bilinear, cv2.COLOR_RGB2BGR))
cv2.imwrite("real_raw_cnn.png", cv2.cvtColor((cnn_out * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
print("Saved full images")

# Crop comparison — pick a detailed region
y, x, size = 800, 1200, 256  # adjust if the region looks uninteresting
fig, axes = plt.subplots(1, 2, figsize=(12, 6))
axes[0].imshow(bilinear[y:y+size, x:x+size])
axes[0].set_title("Bilinear (classical)")
axes[1].imshow(cnn_out[y:y+size, x:x+size])
axes[1].set_title("CNN")
for ax in axes:
    ax.axis("off")
plt.tight_layout()
plt.savefig("real_raw_comparison.png", dpi=150)
print("Saved real_raw_comparison.png")