from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from .inference import InferenceService
from .schemas import HealthResponse, ModelInfo, PredictionResponse

app=FastAPI(title="DR Grading API",version="1.0.0")
app.add_middleware(CORSMiddleware,allow_origins=["http://localhost:5173"],allow_methods=["GET","POST"],allow_headers=["*"])
service=InferenceService()
@app.get("/health",response_model=HealthResponse)
def health(): return {"status":"ok","device":str(service.device),"models_loaded":list(service.models)}
@app.get("/models",response_model=list[ModelInfo])
def models(): return service.model_info()
@app.post("/predict",response_model=PredictionResponse)
async def predict(file:UploadFile=File(...),model_name:str|None=Form(None)):
    if file.content_type not in ("image/png","image/jpeg"): raise HTTPException(400,"Upload a PNG or JPG/JPEG image.")
    raw=await file.read(10*1024*1024+1)
    if len(raw)>10*1024*1024: raise HTTPException(400,"Image exceeds the 10 MB limit.")
    if not raw: raise HTTPException(400,"Uploaded image is empty.")
    try: return service.predict(raw,model_name)
    except ValueError as e: raise HTTPException(400,str(e)) from e
