def parameter_counts(model):
    total=sum(p.numel() for p in model.parameters()); trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total,trainable,[n for n,p in model.named_parameters() if not p.requires_grad]
