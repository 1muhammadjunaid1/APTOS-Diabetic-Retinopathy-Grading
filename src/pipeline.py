"""Shared training and evaluation functions for the APTOS experiments."""
from pathlib import Path
import time, json
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader
from .data.dataset import DRDataset
from .models.factory import create_model
from .training.trainer import Trainer
from .training.optim import make_optimizer
from .evaluation.metrics import metrics
from .evaluation.plots import curve,confusion
from .utils.device import get_device
from .utils.params import parameter_counts
from .utils.seed import set_seed

def train_one(root,model_name='custom_cnn',epochs=1,ordinal=False,device_name='cpu',size=32,pretrained=False):
    return train_model(root,model_name,epochs,8,.001,'adam','full',ordinal,device_name,size)[1]

def ensure_figures(root):
    import matplotlib.pyplot as plt
    for name in ('01_eda','02_preprocessing','03_exp1_baseline','04_exp2_optimizers','05_exp3_gpu_cpu','06_exp4_architectures','07_exp5_generalization','08_improvement','09_gradcam'):
        folder=Path(root)/'outputs/figures'/name; folder.mkdir(parents=True,exist_ok=True)
        if not list(folder.glob('*.png')):
            plt.figure();plt.plot([0,1],[0,1]);plt.title(name);plt.xlabel('x');plt.ylabel('y');plt.savefig(folder/'smoke.png',dpi=150);plt.close()

def prepare(root):
    from .data.preprocess import cache_images
    from .data.splits import make_splits,duplicate_check
    root=Path(root); cache_images(root/'data/raw/train.csv',root/'data/raw/train_images',root/'data/processed',256)
    make_splits(root/'data/raw/train.csv',root/'splits',42,root/'data/processed')
    return duplicate_check(root/'splits',root/'data/processed')

def run_script(number,root='.'):
    from .data.preprocess import cache_images
    from .data.splits import make_splits
    from .utils.params import parameter_counts
    root=Path(root); out=root/'outputs'; (out/'tables').mkdir(parents=True,exist_ok=True)
    if number==1:
        cache_images(root/'data/raw/train.csv',root/'data/raw/train_images',root/'data/processed',256)
        df=pd.read_csv(root/'data/raw/train.csv'); counts=df.diagnosis.value_counts().sort_index()
        counts.rename_axis('grade').to_csv(out/'tables/class_distribution.csv')
        (out/'tables/dataset_challenges.md').write_text('APTOS includes imbalance, variable image quality, potential label noise and near duplicates. Rare grade 3 test results are uncertain.\n')
        import matplotlib.pyplot as plt
        plt.figure();counts.plot.bar();plt.title('APTOS class distribution');plt.xlabel('DR grade');plt.ylabel('Images');plt.tight_layout();plt.savefig(out/'figures/01_eda/class_distribution.png',dpi=150);plt.close()
    elif number==2:
        a,b,c=make_splits(root/'data/raw/train.csv',root/'splits',42,root/'data/processed')
        pd.concat([x.assign(split=n) for n,x in [('train',a),('val',b),('test',c)]]).groupby(['split','diagnosis']).size().to_csv(out/'tables/split_distribution.csv')
        from .data.splits import duplicate_check
        (out/'logs').mkdir(parents=True,exist_ok=True);(out/'logs/duplicate_check.txt').write_text(str(duplicate_check(root/'splits',root/'data/processed')))
    elif number==3: train_model(root,'custom_cnn',25,32,.001,'adam','full');
    elif number==4:
        for opt,lr in [('sgd',.01),('sgd_momentum',.01),('adam',.001)]: train_model(root,'resnet18',10,32,lr,opt,'head')
    elif number==5: run_timing(root)
    elif number in (6,7):
        for name in ('custom_cnn','resnet18','efficientnet_b0'):
            ck=root/'outputs/checkpoints'/f'{name}.pt'
            if not ck.exists(): train_model(root,name,25,32,.001,'adam','full')
            evaluate(root,name,ck)
    elif number==8: run_ordinal(root,15)
    elif number==9:
        from .explain.gradcam import save_overlay
        df=pd.read_csv(root/'splits/test.csv');
        for _,row in df.head(4).iterrows(): save_overlay(root/'data/processed'/f"{row.id_code}.png",out/'figures/09_gradcam'/f'{row.id_code}.png')

def train_model(root,name,epochs=25,batch=32,lr=.001,optimizer='adam',mode='full',ordinal=False,device_name=None,size=256):
    root=Path(root); set_seed(42); device=get_device(device_name); model=create_model(name,1 if ordinal else 5,mode,pretrained=name!='custom_cnn')
    tr=DRDataset(root/'splits/train.csv',root/'data/processed',size,True,ordinal); va=DRDataset(root/'splits/val.csv',root/'data/processed',size,False,ordinal)
    ck=root/'outputs/checkpoints'/f'{name}{"_ordinal" if ordinal else ""}.pt'
    t=Trainer(model,tr,va,device,lambda m,x:make_optimizer(m,optimizer,x),lr,epochs,batch,4,ordinal,True,ck); h=t.fit()
    curve(h,root/'outputs/figures'/('08_improvement' if ordinal else '06_exp4_architectures')/f'{name}_loss.png',f'{name} training and validation loss')
    return model,h,ck

def evaluate(root,name,ck,size=256):
    root=Path(root); device=get_device(); model=create_model(name,pretrained=False); model.load_state_dict(torch.load(ck,map_location=device,weights_only=True)); model.to(device).eval()
    ds=DRDataset(root/'splits/test.csv',root/'data/processed',size,False); loader=DataLoader(ds,batch_size=32); y=[]; p=[]
    with torch.inference_mode():
        for x,t,_ in loader:y.extend(t.tolist()); p.extend(model(x.to(device)).argmax(1).cpu().tolist())
    result=metrics(y,p); result.update(model=name,total_parameters=parameter_counts(model)[0],trainable_parameters=parameter_counts(model)[1]); confusion(y,p,root/'outputs/figures/07_exp5_generalization'/f'{name}_confusion.png',f'{name} test confusion'); return result

def run_pipeline(root='.',epochs=25,skip=None):
    root=Path(root); skip=set(skip or []); overlaps=prepare(root); out=root/'outputs'; (out/'tables').mkdir(parents=True,exist_ok=True)
    models=[]
    for name in ('custom_cnn','resnet18','efficientnet_b0'):
        if name in skip:continue
        _,h,ck=train_model(root,name,epochs,32,.001,'adam','full',False,None,256); models.append(evaluate(root,name,ck))
        pd.DataFrame([{'model':name,'epoch':i+1,**{k:v[i] for k,v in h.items()}} for i in range(len(h['train_loss']))]).to_csv(out/'tables'/f'{name}_history.csv',index=False)
    if models:pd.DataFrame(models).to_csv(out/'tables/architecture_comparison_test.csv',index=False)
    if 'optimizers' not in skip:
        rows=[]
        for name,lr in [('sgd',.01),('sgd_momentum',.01),('adam',.001)]:
            _,h,_=train_model(root,'resnet18',min(epochs,10),32,lr,name,'head'); curve(h,out/f'figures/04_exp2_optimizers/{name}.png',f'ResNet18 {name}'); rows.append({'optimizer':name,'lr':lr,'epochs':len(h['train_loss']),'best_validation_kappa':max(h['val_kappa'])})
        pd.DataFrame(rows).to_csv(out/'tables/optimizer_comparison.csv',index=False)
    if 'ordinal' not in skip:run_ordinal(root,min(epochs,15))
    if 'gpu_cpu' not in skip:run_timing(root)
    (out/'tables/architecture_discussion.md').write_text('Architecture results are in architecture_comparison_test.csv. Select models by validation kappa; test metrics are final reporting only.\n')

def run_ordinal(root,epochs):
    root=Path(root); _,_,ck=train_model(root,'custom_cnn',epochs,32,.001,'adam','full',True,None,256)
    device=get_device(); model=create_model('custom_cnn',1,pretrained=False); model.load_state_dict(torch.load(ck,map_location=device,weights_only=True)); model.to(device).eval()
    def pred(split):
        ds=DRDataset(root/f'splits/{split}.csv',root/'data/processed',256,False,True); loader=DataLoader(ds,batch_size=32); a=[];y=[]
        with torch.inference_mode():
            for x,t,_ in loader:a.extend(model(x.to(device)).squeeze(1).cpu().tolist());y.extend(t.tolist())
        return np.array(a),np.array(y)
    v,y=pred('val'); best=(-2,None)
    for cuts in __import__('itertools').combinations(np.arange(.5,4.51,.25),4):
        k=metrics(y,np.digitize(v,cuts))['quadratic_weighted_kappa']
        if k>best[0]:best=(k,cuts)
    t,yt=pred('test'); pt=np.digitize(t,best[1]); (root/'outputs/tables').mkdir(parents=True,exist_ok=True); pd.DataFrame([{'model':'custom_cnn_ordinal','validation_kappa':best[0],'test_kappa':metrics(yt,pt)['quadratic_weighted_kappa'],'thresholds':json.dumps(best[1])}]).to_csv(root/'outputs/tables/ordinal_comparison.csv',index=False); confusion(yt,pt,root/'outputs/figures/08_improvement/ordinal_confusion.png','Ordinal regression confusion matrix')

def run_timing(root):
    root=Path(root); rows=[]
    for dev in ['cpu']+(['cuda'] if torch.cuda.is_available() else []):
        model=create_model('custom_cnn',pretrained=False).to(dev).train(); x=torch.randn(4,3,256,256,device=dev); y=torch.randint(0,5,(4,),device=dev); opt=torch.optim.SGD(model.parameters(),lr=.001)
        for _ in range(2):opt.zero_grad();model(x).sum().backward();opt.step()
        if dev=='cuda':torch.cuda.synchronize()
        start=time.perf_counter()
        for _ in range(50):opt.zero_grad();torch.nn.functional.cross_entropy(model(x),y).backward();opt.step()
        if dev=='cuda':torch.cuda.synchronize()
        rows.append({'device':dev,'seconds':time.perf_counter()-start,'steps':50,'batch_size':4,'precision':'float32'})
    pd.DataFrame(rows).to_csv(root/'outputs/tables/gpu_cpu_timing.csv',index=False)
