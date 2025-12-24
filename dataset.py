'''import os
import cv2
import torch
from torch.utils.data import Dataset

class PetDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.images = os.listdir(image_dir)
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]

        img_path = os.path.join(self.image_dir, img_name)
        mask_path = os.path.join(self.mask_dir, img_name.replace(".jpg", ".png"))

        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        mask = (mask == 1).astype("float32")  # pet pixels only

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]

        return image, mask.unsqueeze(0)
'''

import os
import cv2
import torch
from torch.utils.data import Dataset


class PetDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None):
        """
        Oxford-IIIT Pets Dataset Loader (Robust Version)

        Args:
            image_dir (str): Path to image folder (.jpg)
            mask_dir (str): Path to trimap mask folder (.png)
            transform (albumentations.Compose): Image + mask transform
        """
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform

        # Filter only valid JPG images that OpenCV can read
        self.images = []
        for fname in os.listdir(image_dir):
            if not fname.lower().endswith(".jpg"):
                continue

            img_path = os.path.join(image_dir, fname)
            img = cv2.imread(img_path)

            if img is None:
                # Corrupted or unreadable image → skip
                continue

            mask_path = os.path.join(mask_dir, fname.replace(".jpg", ".png"))
            if not os.path.exists(mask_path):
                # Missing mask → skip
                continue

            self.images.append(fname)

        print(f"[INFO] Loaded {len(self.images)} valid image-mask pairs")

        if len(self.images) == 0:
            raise RuntimeError("No valid image-mask pairs found. Check dataset paths.")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        """
        Returns:
            image (Tensor): shape [3, H, W]
            mask (Tensor): shape [1, H, W]
        """
        # Safe modulo in case of fallback
        idx = idx % len(self.images)
        img_name = self.images[idx]

        img_path = os.path.join(self.image_dir, img_name)
        mask_path = os.path.join(self.mask_dir, img_name.replace(".jpg", ".png"))

        image = cv2.imread(img_path)
        if image is None:
            # Skip corrupted sample safely
            return self.__getitem__(idx + 1)

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            return self.__getitem__(idx + 1)

        # Oxford Pets trimap:
        # 1 = pet, 2 = background, 3 = boundary
        mask = (mask == 1).astype("float32")

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]

        # Add channel dimension to mask
        mask = torch.tensor(mask).unsqueeze(0)

        return image, mask
