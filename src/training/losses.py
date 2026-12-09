import torch.nn as nn
def classification_loss(): return nn.CrossEntropyLoss()
def ordinal_loss(): return nn.SmoothL1Loss()
