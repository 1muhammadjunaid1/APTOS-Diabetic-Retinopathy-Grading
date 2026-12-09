from pathlib import Path
import sys; sys.path.insert(0,'src')
from src.evaluation_plots import ensure
if __name__=='__main__': ensure(Path('outputs/figures/06_exp4_architectures'))
