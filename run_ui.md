# Run the web app

The backend reuses the project's installed PyTorch, torchvision, OpenCV, Pillow, and `grad-cam` packages; these are already listed in the project `requirements.txt`. No additional ML library is used.

## Backend

From the project root in PowerShell, create and activate the Python 3.11 environment, install the API pins, then start FastAPI:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -r api/requirements-api.txt
python -m uvicorn api.main:app --reload
```

The service loads available `custom_cnn.pt`, `resnet18.pt`, and `efficientnet_b0.pt` checkpoints from `outputs/checkpoints/` once at startup. Run `python run_all.py` first to train these models. OpenAPI docs are at `http://localhost:8000/docs`.

## Frontend

Open another terminal from the project root:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. The upload stays in browser memory and is sent directly to the API; the server does not write it to disk. Uploads are limited to PNG/JPG/JPEG and 10 MB.
