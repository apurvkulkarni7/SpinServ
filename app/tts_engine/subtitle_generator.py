import whisper
from pydub import AudioSegment
from datetime import timedelta
import tempfile
from app.utils import chatbot, write_to_file
import json
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import os
from app.logger import logger

class WhisperSubtitleGenerator:
    def __init__(self, model_size="tiny"):
        logger.info(f"Loading Whisper model: {model_size}")
        self.model = whisper.load_model(model_size)
        logger.info(f"Model loaded: {model_size}")

    def transcribe_audio(self, audio_path: str):
        logger.info(f"Transcribing audio: {audio_path}")
        result = self.model.transcribe(audio_path, verbose=True)
        logger.info("Transcription complete.")
        return result

    def get_audio_duration(self, filepath: str) -> float:
        audio = AudioSegment.from_file(filepath)
        return len(audio) / 1000.0  # duration in seconds

    def format_srt_timestamp(self, seconds: float) -> str:
        """Convert seconds to SRT timestamp format: HH:MM:SS,mmm"""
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
        logger.debug(f"Saved subtitles at {subtitle_file_path}") 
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
            write_to_file(subtitle_tr_contents, subtitle_tr_file_path)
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
            logger.debug(f"Saved translated subtitles at {subtitle_tr_file_path}")  
            return subtitle_file_path, subtitle_tr_file_path
        return subtitle_file_path, None
