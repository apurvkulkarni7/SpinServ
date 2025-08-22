from TTS.api import TTS
from app.utils import dataframe_to_dict
from app.tts_engine.base import BaseTTSModel
import re
import os
from dotenv import load_dotenv
from openai import OpenAI
from app.logger import logger

load_dotenv()

class KokoroTTSModel(BaseTTSModel):
    def __init__(self, model_name="kokoro",device="cpu"):
        super().__init__(model_name=model_name,device=device)
        logger.info(f"[Kokoro] Loading model on {device}")
        # Maybe get a health check here to see if model is available or not?
        self.model = None
        
    def pre_process_text(self,text: str, lexicon_dict: dict):
        for key, value in lexicon_dict.items():
            pattern = re.compile(re.escape(key), re.IGNORECASE)
            text = pattern.sub(value, text)
        return text

    def synthesize(
        self,
        output_dir,
        text,
        dictionary_df,
        speaker_name,
        language,
        gender,
        temperature=None,
        repetition_penalty=None,
        split_sentences=None,
        speed=None,
        output_sample_rate=None
    ):
        if text == "" or text == None:
            return "Error: No text provided"
        
        processed_text = self.pre_process_text(text, dataframe_to_dict(dictionary_df))


        voice = ""
        if language == "english_american":
            voice = f"{voice}a"
        elif language == "english_british":
            voice = f"{voice}b"
        
        if gender == "male":
            voice = f"{voice}m"
        else:
            voice = f"{voice}f"
        voice = f"{voice}_{str(speaker_name).lower()}"

        try:
            logger.info(f"[Kokoro] Using voice: {voice}")
            logger.info(f"[Kokoro] Synthesizing: {processed_text[:50]}...")

            client = OpenAI(
                base_url="https://llm.scads.ai/v1",
                api_key=os.environ['OPENAI_API_KEY']
                )

            response = client.audio.speech.create(
                model="Kokoro-82M",  
                voice=voice,
                input=processed_text,
                response_format="wav"
            )
            output_path = os.path.join(output_dir, "tts_kokoro.wav")
            response.write_to_file(output_path)

            return output_path
        except Exception as e:
            logger.error(f"[Kokoro] Error: {e}")
            return f"Error: {str(e)}"