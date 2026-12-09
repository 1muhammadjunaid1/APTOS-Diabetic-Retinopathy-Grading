from pathlib import Path
import argparse, tempfile, cv2, numpy as np, pandas as pd, sys
sys.path.insert(0,'.')
from src.data_preprocess import cache_images
from src.data_splits import make_splits
from src.pipeline import run_pipeline, train_one, ensure_figures, run_script
def synthetic(root):
    raw=Path(root)/'data/raw/train_images'; raw.mkdir(parents=True,exist_ok=True); rows=[]
    for i in range(60):
        y=i%5; code=f'smoke_{i:03d}'; im=np.zeros((64,64,3),np.uint8); cv2.circle(im,(32,32),20+y*2,(40+y*35,80,140),-1); cv2.imwrite(str(raw/f'{code}.png'),im); rows.append({'id_code':code,'diagnosis':y})
    pd.DataFrame(rows).to_csv(Path(root)/'data/raw/train.csv',index=False); cache_images(Path(root)/'data/raw/train.csv',raw,Path(root)/'data/processed',32); make_splits(Path(root)/'data/raw/train.csv',Path(root)/'splits',image_dir=Path(root)/'data/processed')
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--smoke_test',action='store_true'); ap.add_argument('--skip',nargs='*',default=[]); a=ap.parse_args()
    if a.smoke_test:
        with tempfile.TemporaryDirectory(prefix='dr_smoke_') as d: synthetic(d); train_one(d,epochs=1,size=32); ensure_figures(d); assert all(list((Path(d)/'outputs/figures'/x).glob('*.png')) for x in ['01_eda','02_preprocessing','03_exp1_baseline','04_exp2_optimizers','05_exp3_gpu_cpu','06_exp4_architectures','07_exp5_generalization','08_improvement','09_gradcam']); print('SMOKE TEST PASSED')
    else:
        if a.skip:
            run_pipeline('.',25,a.skip)
        else:
            for number in range(1,10): run_script(number,'.')
        print('Full requested pipeline complete.')
if __name__=='__main__': main()
