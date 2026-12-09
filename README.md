# Diabetic Retinopathy Grading

This AI335 Track A project compares a student-built CNN with ImageNet-pretrained ResNet-18, EfficientNet-B0, and optional ConvNeXt-Tiny on the APTOS 2019 Blindness Detection labels. It uses the same stratified 70/15/15 split (seed 42), cached Ben Graham preprocessing, AMP when CUDA is available, quadratic weighted kappa for model selection, and one ordinal-regression improvement.

Assumptions: the Kaggle files are placed at `data/raw/train.csv` and `data/raw/train_images/*.png`; the supplied CSV has `id_code` and `diagnosis`; pretrained weights may be downloaded by torchvision when running a pretrained experiment; and smoke-test figures are intentionally lightweight placeholders because no real clinical data is present during a smoke test. The app is a screening aid only, not a medical diagnosis.

## Setup and run order

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
# put train.csv and train_images in data/raw/
python run_all.py --smoke_test
python run_all.py
```

Run from the project root. In VS Code, select `.venv` as the Python interpreter, then launch scripts from the root. Each script is independently runnable. Use `--model`, `--optimizer`, `--lr`, `--batch_size`, `--epochs`, and `--mode` when extending an experiment; paths and defaults are in `configs/config.yaml`.

## Design notes

Raw images are never read by training: preprocessing crops black borders, resizes, applies Ben Graham contrast enhancement, and caches to `data/processed`. Augmentation is training-only. Validation selects checkpoints; the held-out test split is reserved for final reporting. No additional library beyond the pinned requirements is needed.

`python run_all.py` executes preprocessing and split creation, trains CustomCNN, ResNet-18, and EfficientNet-B0, runs the optimizer, CPU/GPU timing, and ordinal-regression comparisons, and writes results under `outputs/`. Use `python run_all.py --skip resnet18 efficientnet_b0` or `--skip optimizers gpu_cpu ordinal` to skip named components. Pretrained ImageNet weights may be downloaded on the first modern-model run. No test split is used for checkpoint selection.
