from torchvision.models import resnet50, ResNet50_Weights
from torch import nn
import torch

def build_model(strategy):
    if strategy == "baseline":
        model = resnet50()
    elif strategy in ["full fine tuning", "partial fine tuning", "feature extraction"]:
        weights = ResNet50_Weights.IMAGENET1K_V2
        model = resnet50(weights=weights)
    else:
        raise ValueError("strategy is unknown")
    return model

def config_prameters(strategy, num_classes):
    model = build_model(strategy)
    in_f = model.fc.in_features
    if num_classes <= 1:
        raise ValueError("num classes must be bigger than 1")
    elif strategy == "full fine tuning" or strategy == "baseline":
        for params in model.parameters():
            params.requires_grad = True
            model.fc = nn.Linear(in_f, num_classes)
    elif strategy == "partial fine tuning":
        for params in model.parameters():
            params.requires_grad = False
        for params2 in model.layer4.parameters():
            params2.requires_grad = True
        model.fc = nn.Linear(in_f, num_classes)
    elif strategy == "feature extraction":
        for params in model.parameters():
            params.requires_grad = False
        model.fc = nn.Linear(in_f, num_classes)
    else:
        raise ValueError("strategy is unknown")

def count_prameters(model):
    total = 0
    for prameters in model.parameters():
        if prameters.requires_grad == True:
            total += torch.numel(prameters)
    return total

def model_train_feature_extraction(model):
    model.eval()
    model.fc.train()

def model_train_partial_fine_tuning(model):
    model.eval()
    model.fc.train()
    model.layer4.train()

def freeze_head(model):
    model.fc = nn.Identity()
def unfreeze_head(model, num_classes):
    in_f = model.fc.in_features
    model.fc = nn.Linear(in_f, num_classes)
    