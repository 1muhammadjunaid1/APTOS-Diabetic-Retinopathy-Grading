from pathlib import Path
import sys; sys.path.insert(0,'src')
from src.data_splits import make_splits,duplicate_check
def main(root='.'):
    p=Path(root); make_splits(p/'data/raw/train.csv',p/'splits'); print('duplicate overlaps:',duplicate_check(p/'splits',p/'data/processed'))
if __name__=='__main__': main()
