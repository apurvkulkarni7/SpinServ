from abc import ABC, abstractmethod
import os
import json

class BaseTTSModel(ABC):
    """
    Abstract base class for TTS models.
    """

    def __init__(self, model_name,device: str, session: dict):
        self.device = device
        self.model_name = model_name
        self.output_path = os.path.join(os.path.abspath(session.get('output_dir')),'tts.wav')
        os.makedirs(os.path.dirname(self.output_path),exist_ok=True)
        self.load_model_config(model_name)

    def load_model_config(self,model_name):
        with open('app/models/models_config.json') as f:
            models_config = json.load(f)
        for model in models_config['models']:
            if model['model_name'] == model_name:
                self.model_full_name = model["model_full_name"]
                self.model_path = os.path.abspath(model["model_path"])
                self.model_path_full = os.path.abspath(model["model_path_full"])
                self.model_config_path_full = os.path.abspath(model["model_config_path_full"])

    @abstractmethod
    def synthesize(
        self,
        text,
        word_dictionary,
        speaker_name,
        language,
        gender=None,
        temperature=None,
        repetition_penalty=None,
        split_sentences=None,
        speed=None,
        output_sample_rate=None,
    ):
        """
        Generate speech and save it to self.output_path.
        """
        pass