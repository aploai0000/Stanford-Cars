from torchvision import transforms
from torchvision.models import ResNet50_Weights
import torch

def build_train_transform():
    std = ResNet50_Weights.IMAGENET1K_V2.transforms().std
    mean = ResNet50_Weights.IMAGENET1K_V2.transforms().mean
    crop_size = ResNet50_Weights.IMAGENET1K_V2.transforms().crop_size
    interpolation = ResNet50_Weights.IMAGENET1K_V2.transforms().interpolation
    antialias = ResNet50_Weights.IMAGENET1K_V2.transforms().antialias

    transform = transforms.Compose([
        transforms.RandomResizedCrop(size=crop_size, interpolation=interpolation, antialias=antialias, scale=(0.8, 1.0), ratio=(0.8, 1.3)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.15, contrast=0.05, hue=0.02, saturation=0.1 ),
        transforms.ToTensor(),
        transforms.Normalize(std=std, mean=mean),
        transforms.RandomErasing(p=0.05, scale=(0.02, 0.1), ratio=(0.9, 1.1))
    ])
    return transform

def build_eval_transform():
    transform = ResNet50_Weights.IMAGENET1K_V2.transforms()
    return transform

def mix_up_data(image, label, alpha=1):
    indes = torch.randperm(image.size(0), device=image.device)
    image_a = image
    image_b = image[indes]
    label_a = label
    label_b = label[indes]
    if alpha > 0:
        lam = torch.distributions.Beta(alpha, alpha).sample().item()
    else:
        lam = 1
    mix_image = image_a * lam + (1 - lam) * image_b
    return mix_image, lam, label_a, label_b
