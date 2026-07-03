from dataset import DemosaicDataset
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt


ds = DemosaicDataset("bsds500/images/train")
loader = DataLoader(ds, batch_size=4, shuffle=True)

mosaic_batch, target_batch = next(iter(loader))
print("Mosaic batch shape: ", mosaic_batch.shape)
print("Target batch shape: ", target_batch.shape)
print("Data set size: ", len(ds))


fig, axes = plt.subplots(2,4, figsize=(12,6))

for i in range(4):
    axes[0, i].imshow(mosaic_batch[i].permute(1,2,0))
    axes[0, i].set_title("Mosaic")
    axes[1, i].imshow(target_batch[i].permute(1,2,0))
    axes[1, i].set_title("Target")

for ax in axes.flat:
    ax.axis("off")

plt.tight_layout()
plt.savefig("dataset_check.png", dpi=150)
print("Saved dataset_check.png")
