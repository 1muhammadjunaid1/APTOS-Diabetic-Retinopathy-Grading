from pathlib import Path
import pandas as pd, torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
class DRDataset(Dataset):
    def __init__(self,csv_path,image_dir,size=256,train=False,ordinal=False):
        self.df=pd.read_csv(csv_path); self.image_dir=Path(image_dir); self.ordinal=ordinal
        ops=[transforms.Resize((size,size))]
        if train: ops += [transforms.RandomHorizontalFlip(),transforms.RandomVerticalFlip(),transforms.RandomRotation(180),transforms.ColorJitter(.15,.15)]
        self.transform=transforms.Compose(ops+[transforms.ToTensor(),transforms.Normalize((.485,.456,.406),(.229,.224,.225))])
    def __len__(self): return len(self.df)
    def __getitem__(self,i):
        r=self.df.iloc[i]; x=self.transform(Image.open(self.image_dir/f'{r.id_code}.png').convert('RGB')); y=float(r.diagnosis) if self.ordinal else int(r.diagnosis)
        return x,torch.tensor(y,dtype=torch.float32 if self.ordinal else torch.long),str(r.id_code)
