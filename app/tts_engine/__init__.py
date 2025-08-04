from app.tts_engine.xttsv2 import XTTSv2TTSModel
from app.tts_engine.kokoro import KokoroTTSModel

_model_instances = {}

def get_tts_model(model_name: str, device: str = "cpu"):
    key = f"{model_name}:{device}"
    if key in _model_instances:
        return _model_instances[key]

    if model_name == "xttsv2":
        model = XTTSv2TTSModel(model_name, device)
    elif model_name == "kokoro":
        model = KokoroTTSModel(model_name, device)
    else:
        raise ValueError(f"Unsupported TTS model: {model_name}")

    _model_instances[key] = model
    return model