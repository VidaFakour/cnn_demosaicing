import os
import cv2
import numpy as np
import torch
import random
from torch.utils.data import Dataset

def create_bayer_mosaic(image_rgb):
    mosaic = np.zeros_like(image_rgb)
    mosaic[0::2, 0::2, 1] = image_rgb[0::2, 0::2, 1]  # G
    mosaic[0::2, 1::2, 0] = image_rgb[0::2, 1::2, 0]  # R
    mosaic[1::2, 0::2, 2] = image_rgb[1::2, 0::2, 2]  # B
    mosaic[1::2, 1::2, 1] = image_rgb[1::2, 1::2, 1]  # G
    return mosaic

class DemosaicDataset(Dataset):
    def __init__(self, image_dir, patch_size=64, patches_per_image = 8, augment = False):
        self.image_paths = [os.path.join(image_dir, f) for f in os.listdir(image_dir) if f.lower().endswith(".jpg")]
        self.patch_size = patch_size
        self.patches_per_image = patches_per_image
        self.augment = augment


    def __len__(self):
        return len(self.image_paths) * self.patches_per_image
    
    def __str__(self):
        return(f"Dataset has {len(self.image_paths)} images")
    
    def __getitem__(self, index):
        image_bgr = cv2.imread(self.image_paths[index // self.patches_per_image])
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        
        h, w, _ = image_rgb.shape
        ps = self.patch_size

        top = np.random.randint(0, (h - ps) //2) * 2
        left = np.random.randint(0, (w - ps) //2) * 2
        patch = image_rgb[top:top+ps, left:left+ps]

        if self.augment:
            if random.random() < 0.5:
                patch = np.fliplr(patch).copy()
            if random.random() < 0.5:
                patch = np.flipud(patch).copy()

        mosaic = create_bayer_mosaic(patch)
        mosaic_tensor = torch.from_numpy(mosaic / 255.0).permute(2, 0, 1).float()
        target_tensor = torch.from_numpy(patch / 255.0).permute(2, 0, 1).float()
        return mosaic_tensor, target_tensor