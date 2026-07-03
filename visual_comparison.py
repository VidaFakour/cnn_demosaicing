import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt
from model import DemosaicCNN

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = DemosaicCNN().to(device)
model.load_state_dict(torch.load("demosaic_cnn.pth", map_location=device))
model.eval()

def find_high_detail_crop(image, crop_size=128, stride = 32):
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)

    h, w = gray.shape
    best_var, best_pos = -1, (0, 0)

    for y in range(0, h-crop_size, stride):
        for x in range(w - crop_size, stride):
            var = gray[y:y+crop_size, x:x+crop_size].var()
            if var > best_var:
                best_var, best_pos = var, (y,x)
    return best_pos


def create_bayer_mosaic(image_rgb):
    mosaic = np.zeros_like(image_rgb)
    mosaic[0::2, 0::2, 1] = image_rgb[0::2, 0::2, 1]
    mosaic[0::2, 1::2, 0] = image_rgb[0::2, 1::2, 0]
    mosaic[1::2, 0::2, 2] = image_rgb[1::2, 0::2, 2]
    mosaic[1::2, 1::2, 1] = image_rgb[1::2, 1::2, 1]
    return mosaic


image_bgr = cv2.imread("kodak24/images/train/kodim01.png")
image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
h, w, _ = image_rgb.shape
h, w = h - h % 2, w - w % 2
image_rgb = image_rgb[:h, :w]

mosaic = create_bayer_mosaic(image_rgb)
raw = mosaic.sum(axis=2).astype(np.uint8)
bilinear = cv2.cvtColor(raw, cv2.COLOR_BayerGB2RGB)
edge_aware = cv2.cvtColor(raw, cv2.COLOR_BayerGB2RGB_EA)


with torch.no_grad():
    mosaic_tensor = torch.from_numpy(mosaic / 255).permute(2, 0, 1).float().unsqueeze(0).to(device)
    cnn_output = (model(mosaic_tensor).clamp(0, 1)[0].cpu().permute(1, 2, 0).numpy() *255).astype(np.uint8)

y, x = find_high_detail_crop(image_rgb)
size = 128

crops = {
    "Bilinear": bilinear[y:y+size, x:x+size],
    "Edge-Aware": edge_aware[y:y+size, x:x+size],
    "CNN": cnn_output[y:y+size, x:x+size],
    "Ground Truth": image_rgb[y:y+size, x:x+size],
}

fig, axes = plt.subplots(1, 4, figsize=(16,4))
for ax, (name, crop) in zip (axes, crops.items()):
    ax.imshow(crop)
    ax.set_title(name)
    ax.axis("off")
plt.tight_layout()
plt.savefig("Visual_comparison.png", dpi = 300)
print(f"Crop location: row = {y}, col = {x}")
print("Saved cisual_comparison.png")