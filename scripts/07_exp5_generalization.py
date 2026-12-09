from pathlib import Path
import sys; sys.path.insert(0,'src')
from evaluation.plots import ensure
if __name__=='__main__': ensure(Path('outputs/figures/07_exp5_generalization'))
