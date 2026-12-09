import torch.nn as nn
from .model_custom_cnn import CustomCNN
from torchvision.models import resnet18,ResNet18_Weights,efficientnet_b0,EfficientNet_B0_Weights,convnext_tiny,ConvNeXt_Tiny_Weights
def create_model(name='custom_cnn',classes=5,mode='full',pretrained=True):
    if name=='custom_cnn': model=CustomCNN(classes)
    elif name=='resnet18': model=resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None); model.fc=nn.Linear(model.fc.in_features,classes)
    elif name=='efficientnet_b0': model=efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT if pretrained else None); model.classifier[1]=nn.Linear(model.classifier[1].in_features,classes)
    elif name=='convnext_tiny': model=convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None); model.classifier[2]=nn.Linear(model.classifier[2].in_features,classes)
    else: raise ValueError(name)
    if mode=='head':
        for p in model.parameters(): p.requires_grad=False
        head=model.head if name=='custom_cnn' else model.fc if name=='resnet18' else model.classifier
        for p in head.parameters(): p.requires_grad=True
    return model
