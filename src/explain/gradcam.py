from pathlib import Path
import cv2, numpy as np, torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from ..models.factory import create_model

def target_layer(model,name):
    if name=='custom_cnn': return model.features[-4]
    if name=='resnet18': return model.layer4[-1]
    if name=='efficientnet_b0': return model.features[-1]
    raise ValueError(f'Unsupported Grad-CAM model: {name}')

def save_overlay(image_path,out_path,title='Grad-CAM',model=None,model_name='custom_cnn',device=None):
    device=torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    if model is None:
        model=create_model(model_name,pretrained=False)
        ck=Path('outputs/checkpoints')/f'{model_name}.pt'
        model.load_state_dict(torch.load(ck,map_location=device,weights_only=True))
    model.to(device).eval(); size=224 if model_name=='convnext_tiny' else 256
    image=cv2.imread(str(image_path))
    if image is None: raise FileNotFoundError(image_path)
    image=cv2.resize(image,(size,size)); rgb=cv2.cvtColor(image,cv2.COLOR_BGR2RGB).astype(np.float32)/255
    x=torch.from_numpy(rgb.copy()).permute(2,0,1); mean=torch.tensor([.485,.456,.406])[:,None,None]; std=torch.tensor([.229,.224,.225])[:,None,None]; x=((x-mean)/std).unsqueeze(0).to(device)
    with torch.no_grad(): cls=int(model(x).argmax(1).item())
    cam=GradCAM(model=model,target_layers=[target_layer(model,model_name)])
    mask=cam(input_tensor=x,targets=[ClassifierOutputTarget(cls)])[0]
    overlay=show_cam_on_image(rgb,mask,use_rgb=True)
    Path(out_path).parent.mkdir(parents=True,exist_ok=True); cv2.imwrite(str(out_path),cv2.cvtColor(overlay,cv2.COLOR_RGB2BGR)); return cls
