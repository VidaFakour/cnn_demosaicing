import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr

def create_bayer_mosaic(image_rgb):
    mosaic = np.zeros_like(image_rgb)
    mosaic[0::2, 1::2, 0] = image_rgb[0::2, 1::2, 0]
    mosaic[0::2, 0::2, 1] = image_rgb[0::2, 0::2, 1]
    mosaic[1::2, 0::2, 2] = image_rgb[1::2, 0::2, 2]
    mosaic[1::2, 1::2, 1] = image_rgb[1::2, 1::2, 1]

    return mosaic


image_bgr = cv2.imread("kodak24/images/train/kodim01.png")
image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


mosaic = create_bayer_mosaic(image_rgb)
raw = mosaic.sum(axis=2).astype(np.uint8)

print("test")

flags = {
    "BayerBG": cv2.COLOR_BayerBG2RGB,
    "BayerGB": cv2.COLOR_BayerGB2RGB,
    "BayerRG": cv2.COLOR_BayerRG2RGB,
    "BayerGR": cv2.COLOR_BayerGR2RGB,
}

print("Testing which OpenCV flag matches our mosaic pattern:")

for name, flag in flags.items():
    reconstructed = cv2.cvtColor(raw, flag)
    score = psnr(image_rgb, reconstructed, data_range=255)
    print(f"{name}: PSNR = {score:.2f} dB")