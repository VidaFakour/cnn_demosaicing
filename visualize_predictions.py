import torch
import matplotlib.pyplot as plt
from dataset import DemosaicDataset
from model import DemosaicCNN
from torch.utils.data import DataLoader
from skimage.metrics import peak_signal_noise_ratio as psnr

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

model = DemosaicCNN().to(device)
model.load_state_dict(torch.load("demosaic_cnn.pth", map_location=device))
model.eval()


val_ds = DemosaicDataset("bsds500/images/val", patch_size=64, patches_per_image=8)
val_loader = DataLoader(val_ds, batch_size=4, shuffle=True)

mosaic, target = next(iter(val_loader))
mosaic, target = mosaic.to(device), target.to(device)


with torch.no_grad():
    output = model(mosaic).clamp(0,1)

fig, axes = plt.subplots(3,4, figsize=(12,9))

for i in range(4):
    m =mosaic[i].cpu().permute(1,2,0).numpy()
    t =target[i].cpu().permute(1,2,0).numpy()
    o =output[i].cpu().permute(1,2,0).numpy()

    psnr_ =psnr(t, o, data_range=1.0)

    axes[0, i].imshow(m); axes[0, i].set_title("Mosaic")
    axes[1, i].imshow(t); axes[1, i].set_title(f"Target\n PSNR {psnr_:.2f}")
    axes[2, i].imshow(o); axes[2, i].set_title("Output")

for ax in axes.flat:
    ax.axis("off")

plt.tight_layout()
plt.savefig("Val_predicions.png", dpi = 150)
print("Saved val_predictions.png")