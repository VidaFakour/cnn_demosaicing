import cv2
import numpy as np
import matplotlib.pyplot as plt


def create_bayer_mosaic(img):
    mosaic = np.zeros_like(img)

    mosaic[0::2, 0::2, 1] = image_rgb[0::2, 0::2, 1]  # G (even row, even col)
    mosaic[0::2, 1::2, 0] = image_rgb[0::2, 1::2, 0]  # R (even row, odd col)
    mosaic[1::2, 0::2, 2] = image_rgb[1::2, 0::2, 2]  # B (odd row, even col)
    mosaic[1::2, 1::2, 1] = image_rgb[1::2, 1::2, 1]  # G (odd row, odd col)
    return mosaic

image_bgr = cv2.imread("bsds500/images/train/100075.jpg")
image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
mosaic = create_bayer_mosaic(image_rgb)
print(mosaic.shape)
print(image_rgb.shape)

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
axes[0].imshow(image_rgb); axes[0].set_title("Original (ground truth)")
axes[1].imshow(mosaic); axes[1].set_title("Simulated mosaic")
axes[2].imshow(mosaic[100:116, 100:116]); axes[2].set_title("Zoomed 16x16 patch")
for ax in axes:
    ax.axis("off")
plt.tight_layout()
plt.savefig("mosaic_check.png", dpi=150)
print("Saved mosaic_check.png")