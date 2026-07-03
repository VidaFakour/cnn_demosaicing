import torch
import numpy as np
import torch.nn as nn
from dataset import DemosaicDataset
from model import DemosaicCNN
from torch.utils.data import DataLoader


device = ("mps" if torch.backends.mps.is_available() else "cpu")

model = DemosaicCNN().to(device)
model.load_state_dict(torch.load("demosaic_cnn.pth", map_location=device))
model.eval()


val_ds = DemosaicDataset("bsds500/images/val")
val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)

criterion = nn.L1Loss()
losses = []


with torch.no_grad():
    for mosaic, target in val_loader:
        mosaic, target = mosaic.to(device), target.to(device)
        output = model(mosaic)
        losses.append(criterion(output, target).item())

losses = np.array(losses)

print("Mean L1:", losses.mean())
print("Median L1:", np.median(losses))
print("Min/Max L1:", losses.min(), losses.max())
print("Worst 5 patch indices:", np.argsort(losses)[-5:])
print("How many patches above 0.1:", (losses > 0.1).sum(), "/", len(losses))