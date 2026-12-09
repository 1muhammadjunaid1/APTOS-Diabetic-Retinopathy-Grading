from pydantic import BaseModel, Field

class HealthResponse(BaseModel):
    status: str
    device: str
    models_loaded: list[str]

class ModelInfo(BaseModel):
    model_name: str
    total_parameters: int
    trainable_parameters: int

class PredictionResponse(BaseModel):
    grade: int = Field(ge=0, le=4)
    label: str
    confidences: list[float]
    gradcam_png_base64: str
    inference_ms: float
    model_name: str
    disclaimer: str
