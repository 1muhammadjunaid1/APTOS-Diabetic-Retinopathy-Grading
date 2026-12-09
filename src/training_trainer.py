from pathlib import Path
import time, torch
from torch.utils.data import DataLoader
from .training_losses import classification_loss,ordinal_loss
from .evaluation_metrics import metrics
class Trainer:
    def __init__(self,model,train_ds,val_ds,device,optimizer,lr,epochs=25,batch_size=32,workers=0,ordinal=False,amp=True,checkpoint='outputs/checkpoints/best.pt'):
        self.model=model.to(device); self.device=device; self.ordinal=ordinal; self.epochs=epochs; self.ckpt=Path(checkpoint); self.ckpt.parent.mkdir(parents=True,exist_ok=True); self.optim=optimizer(model,lr); self.scaler=torch.amp.GradScaler('cuda',enabled=amp and device.type=='cuda'); self.amp=amp and device.type=='cuda'; self.train=DataLoader(train_ds,batch_size=batch_size,shuffle=True,num_workers=workers); self.val=DataLoader(val_ds,batch_size=batch_size); self.loss=ordinal_loss() if ordinal else classification_loss()
    def _epoch(self,loader,training):
        self.model.train(training); total=0; ys=[]; ps=[]; start=time.perf_counter()
        for x,y,_ in loader:
            x=x.to(self.device); y=y.to(self.device)
            if training: self.optim.zero_grad(set_to_none=True)
            with torch.autocast(device_type=self.device.type,enabled=self.amp): out=self.model(x); loss=self.loss(out.squeeze(1),y) if self.ordinal else self.loss(out,y)
            if training: self.scaler.scale(loss).backward(); self.scaler.step(self.optim); self.scaler.update()
            total += loss.item()*len(x); ps.extend((out.squeeze(1).round().clamp(0,4) if self.ordinal else out.argmax(1)).detach().cpu().tolist()); ys.extend(y.detach().cpu().tolist())
        m=metrics(ys,ps); m['loss']=total/len(loader.dataset); m['seconds']=time.perf_counter()-start; return m
    def fit(self):
        hist={k:[] for k in ['train_loss','val_loss','val_kappa','train_accuracy','val_accuracy']}; best=-1; stale=0
        for _ in range(self.epochs):
            a=self._epoch(self.train,True); b=self._epoch(self.val,False)
            for k,v in [('train_loss',a['loss']),('val_loss',b['loss']),('val_kappa',b['quadratic_weighted_kappa']),('train_accuracy',a['accuracy']),('val_accuracy',b['accuracy'])]: hist[k].append(v)
            if b['quadratic_weighted_kappa']>best: best=b['quadratic_weighted_kappa']; stale=0; torch.save(self.model.state_dict(),self.ckpt)
            else: stale+=1
            if stale>=5: break
        return hist
