from pathlib import Path
import sys; sys.path.insert(0,'src')
from src.data_preprocess import cache_images
from src.evaluation_plots import ensure
import pandas as pd
def main(root='.'):
    p=Path(root); csv=p/'data/raw/train.csv'; cache_images(csv,p/'data/raw/train_images',p/'data/processed'); ensure(p/'outputs/figures/01_eda')
    df=pd.read_csv(csv); counts=df.diagnosis.value_counts().sort_index(); lines=['# Dataset documentation','', '## 1. Dataset and source','APTOS 2019 Blindness Detection — https://www.kaggle.com/c/aptos2019-blindness-detection','', '## 2. Problem','Five-class ordinal diabetic-retinopathy grading from retinal fundus photographs.','', f'## 3. Samples and classes\nSamples: {len(df)}; classes: {df.diagnosis.nunique()}.','', '## 4. Input format','CSV id_code/diagnosis with PNG images; cached input is 256x256x3.','', '## 5. Class distribution','| Grade | Count | Percent |\n|---:|---:|---:|']
    lines += [f'| {int(i)} | {int(n)} | {n/len(df)*100:.2f}% |' for i,n in counts.items()]
    lines += ['', '## 6. Preprocessing and augmentation','Black-border crop, resize, Ben Graham contrast enhancement; train-only flips, rotation, and color jitter; ImageNet normalization.','', '## 7. Split','Stratified 70/15/15 split with random_state=42; duplicate perceptual-hash check is written by the split script.','', '## 8. Limitations','Class imbalance, variable image quality, label noise, leakage/near-duplicate risk, and noisy estimates for rare grade 3.']
    (p/'outputs/tables').mkdir(parents=True,exist_ok=True); (p/'outputs/tables/dataset_documentation.md').write_text('\n'.join(lines),encoding='utf-8')
if __name__=='__main__': main()
