# APTOS Diabetic Retinopathy Grading

AI335 Track A project for five-class diabetic-retinopathy grading from APTOS 2019 fundus photographs. It includes a custom CNN, ImageNet-pretrained ResNet-18 and EfficientNet-B0, a FastAPI service, a React frontend, generated results, and an instructor notebook. The application is an educational screening aid, not a medical diagnosis.

## Project layout

```text
src/                 All reusable Python code, one level deep
scripts/             One-file experiment entry points
api/                 FastAPI backend
frontend/            React/Vite frontend
configs/config.yaml  Experiment defaults
outputs/             Generated figures, tables and checkpoints
main.ipynb           Instructor results and evaluation notebook
```

Important source files in `src/` are `data_dataset.py`, `data_preprocess.py`, `data_splits.py`, `evaluation_metrics.py`, `evaluation_plots.py`, `explain_gradcam.py`, `model_custom_cnn.py`, `model_factory.py`, `pipeline.py`, `training_losses.py`, `training_optim.py`, `training_trainer.py`, `utils_device.py`, `utils_params.py`, and `utils_seed.py`.

## Setup

Run from the project root in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

CUDA is selected automatically when available. Check it with:

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## Dataset

Place the Kaggle files at `data/raw/train.csv` and `data/raw/train_images/*.png`. The CSV must contain `id_code` and `diagnosis`. Cached images are written to `data/processed/`; split CSVs are written to `splits/`. These data folders are ignored by Git.

## Training

Run the smoke test:

```powershell
python run_all.py --smoke_test
```

Run the full pipeline:

```powershell
python run_all.py
```

The pipeline prepares data, trains the models, evaluates the held-out test split, runs supported timing and ordinal steps, and writes checkpoints to `outputs/checkpoints/` plus figures and tables to `outputs/`. Pretrained torchvision weights may download on the first modern-model run.

Defaults are in `configs/config.yaml`: seed 42, image size 256, batch size 32, 25 epochs, patience 5, learning rate 0.001, Adam, and AMP on CUDA. Validation kappa selects checkpoints; the held-out test split is reserved for final reporting.

## Quick Review notebook

Open `main.ipynb` in VS Code, select the `.venv` Python 3.11 kernel, and run cells top to bottom. Set `RUN_TRAINING = True` in the control cell to launch the pipeline from the notebook. Leave it `False` to review saved outputs. Sections cover dataset, baseline, optimizers, CPU/GPU timing, architectures, generalization, ordinal regression, Grad-CAM, and a final checklist.

## Web application

Backend terminal:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r api/requirements-api.txt
python -m uvicorn api.main:app --reload
```

Open `http://localhost:8000/docs`. In a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open the Vite URL, usually `http://localhost:5173`. The API loads model checkpoints from `outputs/checkpoints/` and does not save uploaded images.

## Key results

Look in `outputs/` for `held_out_test_model_comparison.csv`, `*_held_out_test_confusion_matrix.png`, `*_training_validation_loss.png`, `ordinal_regression_comparison.csv`, `cpu_gpu_training_timing.csv`, and `gradcam_test_image_*.png`. Do not commit raw data, processed images, splits, checkpoints, virtual environments, frontend dependencies, or generated outputs.
