import torch
from torch.utils.data import DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
from dataset import PetDataset
from model import UNet
from utils import dice_loss, iou_score
from tqdm import tqdm

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

train_transform = A.Compose([
    A.Resize(256, 256),
    A.HorizontalFlip(p=0.5),
    A.Normalize(),
    ToTensorV2(),
])

dataset = PetDataset("data/images", "data/masks", train_transform)
loader = DataLoader(dataset, batch_size=4, shuffle=True)

model = UNet().to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

for epoch in range(10):
    model.train()
    epoch_loss = 0
    for imgs, masks in tqdm(loader):
        imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)

        preds = model(imgs)
        loss = dice_loss(preds, masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()

    print(f"Epoch {epoch+1} | Loss: {epoch_loss/len(loader):.4f}")

torch.save(model.state_dict(), "unet.pth")
