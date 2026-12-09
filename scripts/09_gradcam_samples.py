from pathlib import Path
import sys; sys.path.insert(0,'src')
import pandas as pd, torch
from src.data_dataset import DRDataset
from src.model_factory import create_model
from src.explain_gradcam import save_overlay
from src.utils_device import get_device
def main():
    root=Path('.'); device=get_device(); split=root/'splits/test.csv'
    if not split.exists(): raise FileNotFoundError('Create splits and train models first.')
    choice=root/'outputs/tables/best_model.json'
    name=__import__('json').loads(choice.read_text())['model_name'] if choice.exists() else 'custom_cnn'
    ck=root/'outputs/checkpoints'/f'{name}.pt'; model=create_model(name,pretrained=False); model.load_state_dict(torch.load(ck,map_location=device,weights_only=True)); model.to(device).eval()
    ds=DRDataset(split,root/'data/processed',256,False); correct=wrong=0
    for i in range(len(ds)):
        x,y,code=ds[i]
        with torch.no_grad(): pred=int(model(x.unsqueeze(0).to(device)).argmax(1))
        if pred==int(y) and correct<5: save_overlay(root/'data/processed'/f'{code}.png',root/'outputs/figures/09_gradcam'/f'correct_{code}.png',model=model,model_name=name,device=device);correct+=1
        elif pred!=int(y) and wrong<5: save_overlay(root/'data/processed'/f'{code}.png',root/'outputs/figures/09_gradcam'/f'incorrect_{code}.png',model=model,model_name=name,device=device);wrong+=1
        if correct>=5 and wrong>=5: break
if __name__=='__main__': main()
