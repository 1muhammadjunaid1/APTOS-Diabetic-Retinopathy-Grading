"""Loads local DR checkpoints and predicts directly from uploaded image bytes."""
import base64, io, sys, time
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from src.data_preprocess import crop_black_border
from src.model_factory import create_model
from src.utils_params import parameter_counts
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from src.explain_gradcam import target_layer

LABELS = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]
class InferenceService:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.models = {}
        ckpt_dir = ROOT / "outputs/checkpoints"
        for name in ("custom_cnn", "resnet18", "efficientnet_b0"):
            path = ckpt_dir / f"{name}.pt"
            if not path.is_file():
                continue
            model = create_model(name, pretrained=False).to(self.device)
            state = torch.load(path, map_location=self.device, weights_only=True)
            model.load_state_dict(state); model.eval()
            target = target_layer(model,name)
            self.models[name] = (model, target)
        self.default_model = self._best_model() or ("efficientnet_b0" if "efficientnet_b0" in self.models else next(iter(self.models), None))

    def _best_model(self):
        # Use validation kappa if a result table has an identifiable model and metric column.
        import csv
        for path in (ROOT / "outputs/tables").glob("*.csv"):
            try:
                with path.open(encoding="utf-8-sig", newline="") as f: rows=list(csv.DictReader(f))
                if not rows: continue
                keys={k.lower():k for k in rows[0]}
                model_key=next((keys[k] for k in keys if "model" in k or "architecture" in k),None)
                score_key=next((keys[k] for k in keys if "kappa" in k and "val" in k),None)
                if model_key and score_key:
                    row=max(rows,key=lambda r:float(r[score_key] or -1)); candidate=row[model_key].lower()
                    if candidate in self.models:return candidate
            except (OSError, ValueError, TypeError): pass
        return None

    def model_info(self):
        return [{"model_name":n,"total_parameters":parameter_counts(m)[0],"trainable_parameters":parameter_counts(m)[1]} for n,(m,_) in self.models.items()]

    def predict(self, image_bytes, model_name=None):
        name=model_name or self.default_model
        if not name or name not in self.models: raise ValueError("No trained checkpoint is available. Add a supported checkpoint under outputs/checkpoints.")
        model,target_layer=self.models[name]
        # Decode and apply the same shared border crop and Ben Graham operations in memory.
        arr=cv2.imdecode(np.frombuffer(image_bytes,np.uint8),cv2.IMREAD_COLOR)
        if arr is None: raise ValueError("The uploaded image could not be decoded.")
        rgb=cv2.cvtColor(arr,cv2.COLOR_BGR2RGB); bgr=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
        cropped=crop_black_border(bgr); size=224 if name=="convnext_tiny" else 256
        resized=cv2.resize(cropped,(size,size),interpolation=cv2.INTER_AREA)
        processed=cv2.addWeighted(resized,4,cv2.GaussianBlur(resized,(0,0),size/30),-4,128)
        rgb=cv2.cvtColor(processed,cv2.COLOR_BGR2RGB)
        tensor=torch.from_numpy(rgb.copy()).permute(2,0,1).float().div(255)
        mean=torch.tensor([.485,.456,.406])[:,None,None]; std=torch.tensor([.229,.224,.225])[:,None,None]
        tensor=((tensor-mean)/std).unsqueeze(0).to(self.device)
        start=time.perf_counter()
        with torch.no_grad(): logits=model(tensor); probs=torch.softmax(logits,dim=1)[0]; grade=int(probs.argmax())
        cam=GradCAM(model=model,target_layers=[target_layer])
        grayscale=cam(input_tensor=tensor,targets=[ClassifierOutputTarget(grade)])[0]
        original=cv2.resize(cv2.cvtColor(arr,cv2.COLOR_BGR2RGB),(size,size)).astype(np.float32)/255
        overlay=show_cam_on_image(original,grayscale,use_rgb=True)
        inference_ms=(time.perf_counter()-start)*1000
        buff=io.BytesIO(); Image.fromarray(overlay).save(buff,format="PNG")
        return {"grade":grade,"label":LABELS[grade],"confidences":[float(x) for x in probs.cpu()],"gradcam_png_base64":base64.b64encode(buff.getvalue()).decode(),"inference_ms":inference_ms,"model_name":name,"disclaimer":"Screening aid only, not a medical diagnosis."}
