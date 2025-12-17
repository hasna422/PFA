import os
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import albumentations as A
from torchvision import transforms

class PatchMoNuSegDataset(Dataset):
    """Dataset basé sur les patches extraits du dataset MoNuSeg."""

    def __init__(self, image_paths, mask_dir, patch_size=256, stride=128, augmentation=None):
        self.image_paths = image_paths
        self.mask_dir = mask_dir
        self.patch_size = patch_size
        self.stride = stride
        self.augmentation = augmentation

        os.makedirs(mask_dir, exist_ok=True)

        self.normalize = transforms.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])
        self.patches = []

        for img_path in self.image_paths:
            mask_name = os.path.basename(img_path).replace('.tif','.png')
            mask_path = os.path.join(mask_dir, mask_name)
            if not os.path.exists(mask_path):
                raise FileNotFoundError(f"Masque non trouvé pour {img_path}")
            img = np.array(Image.open(img_path).convert('RGB'))
            mask = np.array(Image.open(mask_path).convert('L'))
            mask = (mask>127).astype(np.float32)
            img_patches, mask_patches = self.extract_patches(img, mask)
            for ip, mp in zip(img_patches, mask_patches):
                self.patches.append((ip, mp))

    def extract_patches(self, img, mask):
        H, W = img.shape[:2]
        p_size = self.patch_size
        stride = self.stride
        patches_img, patches_mask = [], []
        for i in range(0, H - p_size + 1, stride):
            for j in range(0, W - p_size + 1, stride):
                patch_img = img[i:i+p_size, j:j+p_size]
                patch_mask = mask[i:i+p_size, j:j+p_size]
                patches_img.append(patch_img)
                patches_mask.append(patch_mask)
        return patches_img, patches_mask

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, idx):
        img, mask = self.patches[idx]
        if self.augmentation:
            augmented = self.augmentation(image=img, mask=mask)
            img = augmented['image']
            mask = augmented['mask']
        img = transforms.ToTensor()(img)
        img = self.normalize(img)
        mask = torch.from_numpy(mask).unsqueeze(0)
        return img, mask


# =================== AUGMENTATIONS ===================
def get_train_augmentations():
    return A.Compose([
        A.Resize(256,256),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ElasticTransform(alpha=120, sigma=120*0.05, p=0.5),
        A.GridDistortion(p=0.3),
        A.RandomBrightnessContrast(p=0.3),
        A.CLAHE(p=0.3),
        A.CoarseDropout(p=0.5),
        A.RandomGamma(gamma_limit=(80,120), p=0.3),
        A.GaussNoise(p=0.2)
    ])

def get_val_augmentations():
    return A.Compose([
        A.Resize(256,256)
    ])
