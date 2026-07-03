import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataset import DemosaicDataset
from model import DemosaicCNN


device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("Using device is: ", device)

train_ds = DemosaicDataset("bsds500/images/train", patch_size=64, patches_per_image=40, augment=True)
val_ds = DemosaicDataset("bsds500/images/val", patch_size=64, patches_per_image=40, augment=True)

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=32)

model = DemosaicCNN().to(device)
criterion = nn.L1Loss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

epochs = 20

for epoch in range(epochs):
    model.train()
    running_loss = 0

    for mosaic, target in train_loader:
        mosaic, target = mosaic.to(device), target.to(device)

        optimizer.zero_grad()
        output = model(mosaic)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    model.eval()
    val_loss = 0.0

    with torch.no_grad():
        for mosaic, target in val_loader:
            mosaic, target = mosaic.to(device), target.to(device)
            output = model(mosaic)
            val_loss += criterion(output,target).item()
    
    print(f"Epoch {epoch+1}/{epochs} - Train L1: {running_loss/len(train_loader):.4f} - Val L1: {val_loss/len(val_loader):.4f}")

torch.save(model.state_dict(), "demosaic_cnn.pth")
print("Model saved.")