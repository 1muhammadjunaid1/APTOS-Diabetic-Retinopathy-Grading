import platform, torch
def get_device(requested=None):
    return torch.device('cpu' if requested=='cpu' else ('cuda' if torch.cuda.is_available() else 'cpu'))
def system_info():
    return {'cpu':platform.processor(),'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'unavailable','torch':torch.__version__,'cuda':torch.version.cuda or 'unavailable'}
