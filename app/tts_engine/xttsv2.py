from TTS.api import TTS
from app.tts_engine.base import BaseTTSModel
from app.utils import dataframe_to_dict
import re
import os
from dotenv import load_dotenv

load_dotenv()

class XTTSv2TTSModel(BaseTTSModel):
    """
    Wrapper for XTTSv2 model.
    """

    def __init__(self, model_name="xttsv2",device="cpu"):
        super().__init__(model_name,device)
        print(f"[XTTSv2] Loading model on {device}")
        self.load_model_config
        self.model = TTS(
            model_path=self.model_path_full,
            config_path=self.model_config_path_full,
            progress_bar=True
                ).to(device)
    
    def pre_process_text(self,text: str, lexicon_dict: dict):
        for key, value in lexicon_dict.items():
            pattern = re.compile(re.escape(key), re.IGNORECASE)
            text = pattern.sub(value, text)
        return text

    def synthesize(
        self,
        text,
        dictionary_df,
        speaker_name,
        language,
        gender,
        temperature,
        repetition_penalty,
        split_sentences,
        speed,
        output_sample_rate
    ):
        processed_text = self.pre_process_text(text, dataframe_to_dict(dictionary_df))
        params = {
            "temperature": temperature,
            "repetition_penalty": repetition_penalty,
            "split_sentences": split_sentences,
            "speed": speed,
            "audio": {
                "output_sample_rate": output_sample_rate
            }
        }

        try:

            print(f"[XTTSv2] Synthesizing: {processed_text[:50]}...")
            self.model.tts_to_file(
                text=processed_text,
                language=language,
                speaker=speaker_name,
                file_path=self.output_path,
                kwargs=params
            )
            return self.output_path
        except Exception as e:
            print(f"[XTTSv2] Error: {e}")
            return f"Error: {str(e)}"