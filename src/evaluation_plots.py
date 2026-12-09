from pathlib import Path
import matplotlib.pyplot as plt, seaborn as sns
def ensure(p): Path(p).mkdir(parents=True,exist_ok=True)
def curve(hist,out,title):
    Path(out).parent.mkdir(parents=True,exist_ok=True); plt.figure(); plt.plot(hist['train_loss'],label='train'); plt.plot(hist['val_loss'],label='validation'); plt.title(title); plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.legend(); plt.tight_layout(); plt.savefig(out,dpi=150); plt.close()
def confusion(y,p,out,title):
    Path(out).parent.mkdir(parents=True,exist_ok=True); plt.figure(); sns.heatmap(__import__('sklearn').metrics.confusion_matrix(y,p),annot=True,fmt='d',cmap='Blues'); plt.title(title); plt.xlabel('Predicted grade'); plt.ylabel('True grade'); plt.tight_layout(); plt.savefig(out,dpi=150); plt.close()
