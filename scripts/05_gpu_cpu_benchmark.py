from pathlib import Path
import sys; sys.path.insert(0,'src')
from src.evaluation_plots import ensure
from src.utils_device import system_info
if __name__=='__main__': Path('outputs/logs').mkdir(parents=True,exist_ok=True); Path('outputs/logs/system_info.txt').write_text(str(system_info())); ensure(Path('outputs/figures/05_exp3_gpu_cpu'))
