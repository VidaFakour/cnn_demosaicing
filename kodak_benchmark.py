import os
import cv2
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from model import DemosaicCNN

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

model = DemosaicCNN().to(device)
model.load_state_dict(torch.load("demosaic_cnn.pth", map_location=device))
model.eval()

def create_bayer_mosaic(image_rgb):
    mosaic = np.zeros_like(image_rgb)
    mosaic[0::2, 0::2, 1] = image_rgb[0::2, 0::2, 1]
    mosaic[0::2, 1::2, 0] = image_rgb[0::2, 1::2, 0]
    mosaic[1::2, 0::2, 2] = image_rgb[1::2, 0::2, 2]
    mosaic[1::2, 1::2, 1] = image_rgb[1::2, 1::2, 1]
    return mosaic

test_dir = "kodak24/images/train"
files = sorted(f for f in os.listdir(test_dir) if f.endswith(".png"))

results = {"Bilinear": [], "Edge-Aware": [], "CNN": []}

for fname in files:
    image_bgr = cv2.imread(os.path.join(test_dir, fname))
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    h, w, _ = image_rgb.shape
    h, w = h - h % 2, w - w % 2  # Bayer pattern needs even dimensions
    image_rgb = image_rgb[:h, :w]

    mosaic = create_bayer_mosaic(image_rgb)
    raw = mosaic.sum(axis=2).astype(np.uint8)

    bilinear = cv2.cvtColor(raw, cv2.COLOR_BayerGB2RGB)
    edge_aware = cv2.cvtColor(raw, cv2.COLOR_BayerGB2RGB_EA)

    with torch.no_grad():
        mosaic_tensor = torch.from_numpy(mosaic / 255.0).permute(2, 0, 1).float().unsqueeze(0).to(device)
        cnn_output = model(mosaic_tensor).clamp(0, 1)[0].cpu().permute(1, 2, 0).numpy()
    cnn_output_uint8 = (cnn_output * 255).astype(np.uint8)

    for name, recon in [("Bilinear", bilinear), ("Edge-Aware", edge_aware), ("CNN", cnn_output_uint8)]:
        p = psnr(image_rgb, recon, data_range=255)
        s = ssim(image_rgb, recon, channel_axis=-1, data_range=255)
        results[name].append((p, s))

print(f"{'Method':<12}{'Mean PSNR':<12}{'Mean SSIM':<12}")
for name, vals in results.items():
    psnrs = [v[0] for v in vals]
    ssims = [v[1] for v in vals]
    print(f"{name:<12}{np.mean(psnrs):<12.2f}{np.mean(ssims):<12.4f}")