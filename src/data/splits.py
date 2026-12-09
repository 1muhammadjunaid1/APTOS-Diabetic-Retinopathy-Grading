from pathlib import Path
import hashlib, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
def make_splits(csv_path,out_dir,seed=42,image_dir=None):
    df=pd.read_csv(csv_path)
    if image_dir is None:
        train,hold=train_test_split(df,test_size=.30,stratify=df.diagnosis,random_state=seed)
        val,test=train_test_split(hold,test_size=.50,stratify=hold.diagnosis,random_state=seed)
    else:
        image_dir=Path(image_dir); groups={}; ids=[]
        import cv2
        for code in df.id_code.astype(str):
            image=cv2.imread(str(image_dir/f'{code}.png'),cv2.IMREAD_GRAYSCALE)
            if image is None: raise FileNotFoundError(image_dir/f'{code}.png')
            key=hashlib.md5(cv2.resize(image,(32,32)).tobytes()).hexdigest()
            groups.setdefault(key,len(groups)); ids.append(groups[key])
        df=df.assign(_group=ids)
        # Three grouped folds approximate the requested 70/15/15 split while
        # ensuring identical images can never cross a split boundary.
        outer=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=seed)
        train_idx,hold_idx=next(outer.split(df,df.diagnosis,df._group))
        train,hold=df.iloc[train_idx].copy(),df.iloc[hold_idx].copy()
        inner=StratifiedGroupKFold(n_splits=2,shuffle=True,random_state=seed)
        val_idx,test_idx=next(inner.split(hold,hold.diagnosis,hold._group))
        val,test=hold.iloc[val_idx].copy(),hold.iloc[test_idx].copy()
        train=train.drop(columns='_group'); val=val.drop(columns='_group'); test=test.drop(columns='_group')
    Path(out_dir).mkdir(parents=True,exist_ok=True)
    for n,d in [('train',train),('val',val),('test',test)]: d.to_csv(Path(out_dir)/f'{n}.csv',index=False)
    return train,val,test
def duplicate_check(split_dir,image_dir):
    import cv2
    groups={}
    for p in Path(image_dir).glob('*.png'):
        im=cv2.imread(str(p),0)
        if im is not None: groups.setdefault(hashlib.md5(cv2.resize(im,(32,32)).tobytes()).hexdigest(),[]).append(p.stem)
    owners={r.id_code:s for s in ['train','val','test'] for r in pd.read_csv(Path(split_dir)/f'{s}.csv').itertuples()}
    return [g for g in groups.values() if len(g)>1 and len({owners.get(x) for x in g})>1]
