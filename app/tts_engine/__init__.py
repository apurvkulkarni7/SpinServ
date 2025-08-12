from app.tts_engine.xttsv2 import XTTSv2TTSModel
from app.tts_engine.kokoro import KokoroTTSModel
import pandas as pd
import torch

_model_instances = {}

def get_tts_model(model_name: str, session: dict, device: str = "cpu"):
    if device == "cuda":
        if not torch.cuda.is_available():
            print("NVIDIA GPU is not available. Switching to CPU.")
            device = "cpu"
    elif device not in ["cuda", "cpu"]:
        raise Exception(f"Invalid device ({device}) provided.")
    
    key = f"{model_name}:{device}"
    if key in _model_instances:
        return _model_instances[key]

    if model_name == "xttsv2":
        model = XTTSv2TTSModel(model_name=model_name, device=device, session=session)
    elif model_name == "kokoro":
        model = KokoroTTSModel(model_name=model_name, device=device,session=session)
    else:
        raise ValueError(f"Unsupported TTS model: {model_name}")

    _model_instances[key] = model
    return model