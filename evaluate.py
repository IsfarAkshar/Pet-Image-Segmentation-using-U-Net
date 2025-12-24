import torch
import matplotlib.pyplot as plt
from model import UNet
from utils import iou_score

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

model = UNet().to(DEVICE)
model.load_state_dict(torch.load("unet.pth"))
model.eval()

def visualize(image, mask, pred):
    plt.figure(figsize=(10,4))
    plt.subplot(1,3,1); plt.title("Image"); plt.imshow(image)
    plt.subplot(1,3,2); plt.title("GT"); plt.imshow(mask)
    plt.subplot(1,3,3); plt.title("Pred"); plt.imshow(pred)
    plt.show()
