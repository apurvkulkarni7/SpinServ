import whisper
from pydub import AudioSegment
from datetime import timedelta
import tempfile
from app.utils import chatbot, write_to_file

class WhisperSubtitleGenerator:
    def __init__(self, model_size="tiny"):
        print(f"Loading Whisper model: {model_size}")
        self.model = whisper.load_model(model_size)
        print("Model loaded.")

    def transcribe_audio(self, audio_path: str):
        print(f"Transcribing audio: {audio_path}")
        result = self.model.transcribe(audio_path, verbose=True)
        print("Transcription complete.")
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
        subtitle_file = tempfile.NamedTemporaryFile(suffix=".srt", delete=False)
        subtitle_file_path = subtitle_file.name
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
        print(f"[Subtitle Generator] Subtitle file saved to: {subtitle_file_path}")

        if translation and translation_languages!=[]:
            subtitle_tr_file = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
            subtitle_tr_file_path = subtitle_tr_file.name
            with open(subtitle_file_path, "r") as f:
                subtitle_content = f.read()
                # system_prompt = "You are a professional translator. Translate the text to formal and polite language. Do not ask any further questions show me only output with languages labeled clearly"
                # Tring to get structured output
                system_prompt = "You are a professional translator. Translate the text to formal and polite language. Preserve the original timestamp. Show mw the contents of JSON only. Do not add sentences in the beginning like, \"Here is the translation in JSON format:\". Do not ask any further questions show me output wihtout code block only in the JSON format { \"language_1\": {\"timestap_start --> timestamp_end\":\"text\"},\"language_2\": {\"timestap_start --> timestamp_end\":\"text\"} }"
                # user_prompt = f"Translate the following subtitle text into {", ".join(translation_languages)}:\n\n'{subtitle_content}'\n\nRespond with each translation separated and labeled clearly. Preserve the original timestamp."
                user_prompt = f"Translate the following subtitle text into {", ".join(translation_languages)}:\n\n'{subtitle_content}'."
                subtitle_tr_contents = chatbot(system_prompt=system_prompt, user_prompt=user_prompt)

            write_to_file(subtitle_tr_contents, subtitle_tr_file_path)
            return subtitle_file_path, subtitle_tr_file_path
        return subtitle_file_path, None
