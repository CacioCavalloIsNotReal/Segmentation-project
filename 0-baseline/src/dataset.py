import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torch.nn.functional as F

class SatelliteDataset(Dataset):
    def __init__(self, image_dir, mask_dir, fnames, crop_size=(128, 128), transform=None):
        """
        image_dir: cartella immagini
        mask_dir:  cartella maschere
        fnames:    lista nomi file
        transform: augmentation (es. albumentations)
        """
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.crop_size = crop_size
        self.transform = transform
        self.patches = self._precompute_patches(fnames)

    def _precompute_patches(self, fnames):
        """Precalcola gli indici delle patch senza caricare le immagini"""
        patches = []
        ch, cw = self.crop_size
        for fname in fnames:
            img = Image.open(os.path.join(self.image_dir, fname))
            h, w = img.size[1], img.size[0]
            for i in range(h // ch):
                for j in range(w // cw):
                    patches.append((fname, i, j))
        return patches

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, idx):
        fname, i, j = self.patches[idx]
        ch, cw = self.crop_size

        # Carica solo la patch necessaria
        img = np.array(Image.open(os.path.join(self.image_dir, fname)).convert("RGB"))
        mask = np.array(Image.open(os.path.join(self.mask_dir, fname)))

        img_patch  = img [i*ch:(i+1)*ch, j*cw:(j+1)*cw]
        mask_patch = mask[i*ch:(i+1)*ch, j*cw:(j+1)*cw]

        # Augmentation (se presente)
        if self.transform:
            augmented  = self.transform(image=img_patch, mask=mask_patch)
            img_patch  = augmented["image"]
            mask_patch = augmented["mask"]

        # Immagine: (H, W, C) -> (C, H, W), normalizzata
        img_tensor  = torch.from_numpy(img_patch).permute(2, 0, 1).float() / 255.0

        # Maschera: one-hot (num_classes, H, W)
        mask_tensor = torch.from_numpy(mask_patch).long()
        mask_tensor = F.one_hot(mask_tensor, num_classes=7).permute(2, 0, 1).float()

        return img_tensor, mask_tensor