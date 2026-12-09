import torch
def make_optimizer(model,name,lr,weight_decay=1e-4):
    p=[x for x in model.parameters() if x.requires_grad]
    if name=='sgd': return torch.optim.SGD(p,lr=lr)
    if name in ('sgd_momentum','momentum'): return torch.optim.SGD(p,lr=lr,momentum=.9)
    return torch.optim.Adam(p,lr=lr,weight_decay=weight_decay)
