import os
import json
import tempfile
from datetime import timedelta
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from pydub import AudioSegment
import whisper
from openai import OpenAI
from utils import chatbot
from zipfile import ZipFile
from app.logger import logger
# Assumes these helper functions exist:
# chatbot(system_prompt, user_prompt)
# write_to_file(content, path)

class Whisper:
    def __init__(self, model_size="tiny"):
        """
        model_size: 'tiny', 'base', 'small', 'medium' (local) or 'large' (API)
        """
        logger.info(f"Initializing whisper mode: {model_size}")
        self.model_size = model_size
        if model_size.lower() == "large":
            logger.info("Using Whisper-large via API.")
            self.client = OpenAI(
                base_url="https://llm.scads.ai/v1",
                api_key=os.environ["OPENAI_API_KEY"]
            )
            self.model = None
        else:
            self.model = whisper.load_model(model_size)
        
        logger.info("Model loaded.")
        
    def write_to_file(contents, file_path, write_type='w'):
        with open(file=file_path, mode=write_type, encoding="utf-8") as f:
            f.write(contents)
        return file_path

    def get_audio_duration(self, filepath: str) -> float:
        audio = AudioSegment.from_file(filepath)
        return len(audio) / 1000.0

    def format_srt_timestamp(self, seconds: float) -> str:
        td = timedelta(seconds=seconds)
        total_seconds = int(td.total_seconds())
        millis = int((td.total_seconds() - total_seconds) * 1000)
        hours = total_seconds // 3600
        minutes = (total_seconds % 3600) // 60
        seconds = total_seconds % 60
        return f"{hours:02}:{minutes:02}:{seconds:02},{millis:03}"

    def segments_to_srt(self, segments, audio_file_path: str, translation: bool = False,translation_languages: list=[]) -> str:
        """Convert Whisper segments to an SRT file."""
        tempdir_path = os.path.dirname(audio_file_path)

        subtitle_file_path = os.path.join(tempdir_path,"subtitle.srt")
        with open(subtitle_file_path, "w", encoding="utf-8") as f:
            for i in range(len(segments)):
                for seg in segments:
                    if seg["id"] == i:
                        text = seg["text"].strip()
                        if text == "":
                            continue
                        start = self.format_srt_timestamp(seg["start"])
                        end = self.format_srt_timestamp(
                            seg["end"] if seg["end"] is not None else self.get_audio_duration(audio_file_path)
                        )
                        f.write(f"{i+1}\n{start} --> {end}\n{text}\n\n")
        logger.info("Subtitle generation - Completed")
        logger.debug(f"Subtitle file saved to: {subtitle_file_path}")

        if translation and translation_languages!=[]:            
            subtitle_tr_file_path = os.path.join(tempdir_path,"subtitles.json")
            with open(subtitle_file_path, "r") as f:
                subtitle_content = f.read()
                system_prompt = """
    You are a professional translator.Translate all provided text into a formal and polite style. Retain all original timestamps exactly as given. Output only the translated content in pure JSON format - no code blocks, no additional commentary, no labels, and no subtitles for the source language. Do not include any introductory or explanatory text. The output must strictly follow this structure:

    {
    "language_1": {
    "timestamp_start --> timestamp_end": "translated_text"
    },
    "language_2": {
    "timestamp_start --> timestamp_end": "translated_text"
    }
    }

    Display only the JSON content in plain text — not inside a code block.
                """
                user_prompt = f"Translate the following subtitle text into {', '.join(translation_languages)}:\n\n'{subtitle_content}'."
                subtitle_tr_contents = chatbot(system_prompt=system_prompt, user_prompt=user_prompt)
            self.write_to_file(subtitle_tr_contents, subtitle_tr_file_path)
            subtitle_tr_contents_json = json.loads(subtitle_tr_contents)
            
            if len(translation_languages) == 1:
                for j, lang in enumerate(subtitle_tr_contents_json.keys()):
                    timestamps = subtitle_tr_contents_json[lang]
                    subtitle = ""
                    for i,time_i in enumerate(timestamps):
                        subtitle += f"{i+1}\n{time_i}\n{timestamps[time_i]}\n\n"
                    sub_file = os.path.join(tempdir_path,lang.lower() + ".srt")
                    with open(sub_file,'w+') as f:
                        f.write(subtitle)
                subtitle_tr_file_path = sub_file
            elif len(translation_languages) > 1:
                zipfile_path = os.path.join(tempdir_path,'subtitles.zip')
                for j, lang in enumerate(subtitle_tr_contents_json.keys()):
                    timestamps = subtitle_tr_contents_json[lang]
                    subtitle = ""
                    for i,time_i in enumerate(timestamps):
                        subtitle += f"{i+1}\n{time_i}\n{timestamps[time_i]}\n\n"
                    sub_file = os.path.join(tempdir_path,lang.lower() + ".srt")
                    with open(sub_file,'w+') as f:
                        f.write(subtitle)
                    if j == 0:
                        mode = "w"
                    else:
                        mode = "a"
                    with ZipFile(zipfile_path, mode) as myzip:
                            myzip.write(sub_file,arcname=os.path.basename(sub_file))
                subtitle_tr_file_path = zipfile_path 
            logger.info("Subtitle translation - Completed")
            logger.debug(f"Translated subtitle file saved to: {subtitle_file_path}")
            return subtitle_file_path, subtitle_tr_file_path
        return subtitle_file_path, None

    def transcribe_audio(self, audio_path: str, input_language="auto-detect"):
        if self.model_size.lower() == "large":
            with open(audio_path, "rb") as audio_file:
                params = {
                    "model": "openai/whisper-large-v3",
                    "file": audio_file,
                    "response_format": "json"
                }
                if input_language != "auto-detect":
                    params["language"] = input_language
                transcription = self.client.audio.transcriptions.create(**params)
                return transcription.text, transcription.language, transcription.segments
        else:
            result = self.model.transcribe(audio_path, verbose=True, language=None if input_language=="auto-detect" else input_language)
            return result["text"], result.get("language", None), result["segments"]

    def process(
        self,
        audio_path,
        input_language="auto-detect",
        translate=False,
        tr_languages=[],
        subtitle=False,
        subtitle_tr=False,
        sub_tr_languages=[]
    ):
        logger.info("Transcribing audio")
        text, lang, segments = self.transcribe_audio(audio_path, input_language)
        logger.info("Transcribing audio - Completed")
        transcription_file_path = tempfile.NamedTemporaryFile(suffix=".txt", delete=False).name
        self.write_to_file(text, transcription_file_path)

        translated_file_path = None
        if translate and tr_languages:
            system_prompt = "You are a professional translator. Translate the text to formal and polite language."
            user_prompt = f"Translate the following text into {', '.join(tr_languages)}:\n\n'{text}'"
            logger.info("Transcription translation - Started")
            translated_text = chatbot(system_prompt, user_prompt)
            logger.info("Transcription translation - Completed")
            translated_file_path = tempfile.NamedTemporaryFile(suffix=".txt", delete=False).name
            self.write_to_file(translated_text, translated_file_path)
            logger.debug(f"Transcription translation file saved to {translated_file_path}")
        else:
            translated_text = None

        subtitle_file_path = None
        subtitle_tr_file_path = None
        if subtitle or subtitle_tr:
            subtitle_file_path = tempfile.NamedTemporaryFile(suffix=".srt", delete=False).name
            
            subtitle_file_path, subtitle_tr_file_path = self.segments_to_srt(segments=segments, audio_file_path=audio_path, translation=subtitle_tr,translation_languages=sub_tr_languages)

            # if subtitle_tr and sub_tr_languages:
                # with open(subtitle_file_path, "r") as f:
                #     subs = f.read()
                # system_prompt = """
                # You are a professional translator.Translate all provided text into a formal and polite style. Retain all original timestamps exactly as given. Output only the translated content in pure JSON format - no code blocks, no additional commentary.
                # """
                # user_prompt = f"Translate the following subtitle text into {', '.join(sub_tr_languages)}:\n\n'{subs}'"
                # subtitle_tr_contents = chatbot(system_prompt, user_prompt)
                # subtitle_tr_file_path = tempfile.NamedTemporaryFile(suffix=".txt", delete=False).name
                # self.write_to_file(subtitle_tr_contents, subtitle_tr_file_path)

        return text, translated_text, transcription_file_path, translated_file_path, subtitle_file_path, subtitle_tr_file_path
