import torch.nn as nn
class CustomCNN(nn.Module):
    def __init__(self,classes=5):
        super().__init__(); ch=[3,32,64,128,256]; layers=[]
        for a,b in zip(ch,ch[1:]): layers += [nn.Conv2d(a,b,3,padding=1),nn.BatchNorm2d(b),nn.ReLU(True),nn.MaxPool2d(2)]
        self.features=nn.Sequential(*layers); self.head=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(.4),nn.Linear(256,classes))
    def forward(self,x): return self.head(self.features(x))
