import torch, config
import torch.nn as nn
from torchvision.transforms import v2 as V
from torchvision.transforms.v2 import functional as F
from torchvision.io import ImageReadMode, decode_image

preprocess_pipeline = V.Compose([
    V.ToImage(),
    V.ToDtype(torch.float32, scale=True)
])

class ModelPredictionChecker(nn.Module):
    def __init__(self, model, patch_size=128, stride=32):
        super().__init__()
        self.model = model.eval()
        self.patch_size = patch_size
        self.stride = stride

    @torch.no_grad()
    def forward(self, img_path:str):
        img = decode_image(img_path, mode=ImageReadMode.RGB)
        x = preprocess_pipeline(img)

        # Spliting into small 128x128 photos [N, 3, 128, 128] (size can be changed)
        patches = x.unfold(1, self.patch_size, self.stride).unfold(2, self.patch_size, self.stride) 
        patches = patches.permute(1, 2, 0, 3, 4).reshape(-1, 3, self.patch_size, self.patch_size)
        device = next(self.model.parameters()).device
        patches = patches.to(device)

        probs = torch.softmax(self.model(patches), dim=1)
        max_probs, classes = torch.max(probs, dim=1)
        best_patch = torch.argmax(max_probs).item()
        
        return classes[best_patch].item(),max_probs[best_patch].item(), best_patch
