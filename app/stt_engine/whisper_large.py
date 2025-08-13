from openai import OpenAI
import os
import requests
import gradio as gr
import json
from datetime import timedelta
from pydub import AudioSegment
import tempfile
from app.utils import chatbot, write_to_file
import ffmpeg
from datetime import timedelta
from zipfile import ZipFile

languages = [
    "auto-detect",
    "english",
    "german",
    "afrikaans",
    "albanian",
    "amharic",
    "arabic",
    "armenian",
    "assamese",
    "azerbaijani",
    "bashkir",
    "basque",
    "belarusian",
    "bengali",
    "bosnian",
    "breton",
    "bulgarian",
    "burmese",
    "cantonese",
    "castilian",
    "catalan",
    "chinese",
    "croatian",
    "czech",
    "danish",
    "dutch",
    "estonian",
    "faroese",
    "finnish",
    "flemish",
    "french",
    "galician",
    "georgian",
    "greek",
    "gujarati",
    "haitian",
    "haitian creole",
    "hausa",
    "hawaiian",
    "hebrew",
    "hindi",
    "hungarian",
    "icelandic",
    "indonesian",
    "italian",
    "japanese",
    "javanese",
    "kannada",
    "kazakh",
    "khmer",
    "korean",
    "lao",
    "latin",
    "latvian",
    "letzeburgesch",
    "lingala",
    "lithuanian",
    "luxembourgish",
    "macedonian",
    "malagasy",
    "malay",
    "malayalam",
    "maltese",
    "mandarin",
    "maori",
    "marathi",
    "moldavian",
    "moldovan",
    "mongolian",
    "myanmar",
    "nepali",
    "norwegian",
    "nynorsk",
    "occitan",
    "panjabi",
    "pashto",
    "persian",
    "polish",
    "portuguese",
    "punjabi",
    "pushto",
    "romanian",
    "russian",
    "sanskrit",
    "serbian",
    "shona",
    "sindhi",
    "sinhala",
    "sinhalese",
    "slovak",
    "slovenian",
    "somali",
    "spanish",
    "sundanese",
    "swahili",
    "swedish",
    "tagalog",
    "tajik",
    "tamil",
    "tatar",
    "telugu",
    "thai",
    "tibetan",
    "turkish",
    "turkmen",
    "ukrainian",
    "urdu",
    "uzbek",
    "valencian",
    "vietnamese",
    "welsh",
    "yiddish",
    "yoruba",
]


# Functions related to subtitle
def get_audio_duration(filepath):
    audio = AudioSegment.from_file(filepath)
    return len(audio) / 1000.0  # duration in seconds

def optimize_audio_if_large(input_file: str,max_size_mb: int = 20):
    if not os.path.isfile(input_file):
        raise FileNotFoundError(f"Input file not found: {input_file}")
    
    audio_dir = os.path.dirname(input_file)
    output_file = os.path.join(audio_dir,'output.ogg')

    file_size = os.path.getsize(input_file)
    size_mb = file_size / (1024 * 1024)
    print(f"Input file size: {size_mb:.2f} MB")

    if size_mb > max_size_mb:
        print(f"File larger than {max_size_mb} MB. Optimizing...")
        (
            ffmpeg
            .input(input_file)
            .output(
                output_file,
                vn=None,
                map_metadata='-1',
                ac=1,
                **{'c:a': 'libopus'},
                **{'b:a': '12k'},
                application='voip'
            )
            .run(overwrite_output=True)
        )
        print(f"Optimized file saved as: {output_file}")
        return output_file
    else:
        print(f"File size is under {max_size_mb} MB. No optimization needed for file:")
        print(f"{input_file} : {os.path.getsize(input_file)/(1024*1024)}")
        return input_file


def format_srt_timestamp(seconds: float) -> str:
    """Convert seconds to SRT timestamp format: HH:MM:SS,mmm"""
    td = timedelta(seconds=seconds)
    total_seconds = int(td.total_seconds())
    millis = int((td.total_seconds() - total_seconds) * 1000)
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    seconds = total_seconds % 60
    return f"{hours:02}:{minutes:02}:{seconds:02},{millis:03}"


# def segments_to_srt(segments, audio_file_path, output_path="output.srt"):
#     """Convert Whisper segments to an SRT file."""
#     with open(output_path, "w", encoding="utf-8") as f:
#         for i in range(len(segments)):
#             for seg_i in segments:
#                 if seg_i["id"] == i:
#                     text = seg_i["text"].strip()
#                     if text == "":  # Remove blank transcription
#                         continue
#                     start = format_srt_timestamp(seg_i["start"])
#                     if seg_i["end"] == None:
#                         end = format_srt_timestamp(get_audio_duration(audio_file_path))
#                     else:
#                         end = format_srt_timestamp(seg_i["end"])
#                     # print(f"{i:02}. {start} -- {end} \t: {text}")
#                     f.write(f"{i}\n{start} --> {end}\n{text}\n\n")
#     print(f"SRT file saved to: {output_path}")
#     return output_path

def get_audio_duration(filepath: str) -> float:
    audio = AudioSegment.from_file(filepath)
    return len(audio) / 1000.0  # duration in seconds

def format_srt_timestamp(seconds: float) -> str:
    """Convert seconds to SRT timestamp format: HH:MM:SS,mmm"""
    td = timedelta(seconds=seconds)
    total_seconds = int(td.total_seconds())
    millis = int((td.total_seconds() - total_seconds) * 1000)
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    seconds = total_seconds % 60
    return f"{hours:02}:{minutes:02}:{seconds:02},{millis:03}"

def segments_to_srt(segments, audio_file_path: str, translation: bool = False,translation_languages: list=[]) -> str:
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
                    start = format_srt_timestamp(seg["start"])
                    end = format_srt_timestamp(
                        seg["end"] if seg["end"] is not None else get_audio_duration(audio_file_path)
                    )
                    f.write(f"{i+1}\n{start} --> {end}\n{text}\n\n")
    print(f"[Subtitle Generator] Subtitle file saved to: {subtitle_file_path}")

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
        print("Saved translated subtitles successfully")  
        return subtitle_file_path, subtitle_tr_file_path
    return subtitle_file_path, None


def whisper_transcription(
    audio,
    input_language,
    translate=False,
    tr_languages=[],
    subtitle=False,
    subtitle_tr=False,
    sub_tr_languages=[],
):

    audio_opt = optimize_audio_if_large(input_file=audio)
    audio_file = open(audio_opt, "rb")

    client = OpenAI(
        base_url="https://llm.scads.ai/v1", api_key=os.environ["OPENAI_API_KEY"]
    )

    model_params = {
        "model": "openai/whisper-large-v3",
        "file": audio_file,
        "response_format": "json",
    }

    if input_language != "auto-detect":
        model_params["language"] = input_language
    
    transcription = client.audio.transcriptions.create(**model_params)
    if transcription:
        translated_text = None
        translated_file_path = None
        subtitle_file = None
        subtitle_file_path = None
        subtitle_tr_file = None
        subtitle_tr_file_path = None

        transcription_text = transcription.text
        transcription_file = tempfile.NamedTemporaryFile(suffix=".txt", delete=False)
        transcription_file_path = transcription_file.name
        write_to_file(transcription_text,transcription_file_path)
        transcription_lang = transcription.language

        if translate:
            system_prompt = "You are a professional translator. Translate the text as it is. Output only the translated content no additional commentary."
            user_prompt = f"""Translate the following text into {', '.join(tr_languages)}:\n\n'{transcription_text}'\n\nRespond with each translation separated and labeled clearly. The text should be in simple text format"""
            translated_text = chatbot(system_prompt=system_prompt, user_prompt=user_prompt)
            translated_file = tempfile.NamedTemporaryFile(suffix=".txt", delete=False)
            translated_file_path = translated_file.name
            write_to_file(translated_text,translated_file_path)

        if subtitle or subtitle_tr:
        #     subtitle_file = tempfile.NamedTemporaryFile(suffix=".srt", delete=False)
        #     subtitle_file_path = subtitle_file.name
        #     subtitle_file_path = segments_to_srt(audio_file_path=audio,segments=transcription.segments,output_path=subtitle_file_path)
        #     if subtitle_tr and (sub_tr_languages != []):
        #         subtitle_tr_file = tempfile.NamedTemporaryFile(suffix=".srt", delete=False)
        #         subtitle_tr_file_path = subtitle_tr_file.name
        #         with open(subtitle_file_path, "r") as f:
        #             subs = f.read()
        #             system_prompt = "You are a professional translator. Translate the text to formal and polite language."
        #             user_prompt = f"Translate the following subtitle text into {', '.join(sub_tr_languages)}:\n\n'{subs}'\n\nRespond with each translation separated and labeled clearly. Preserve the original timestamp."
        #             subtitle_tr_contents = chatbot(system_prompt=system_prompt, user_prompt=user_prompt)
        #         write_to_file(subtitle_tr_contents, subtitle_tr_file_path)
        #     if not subtitle:
        #         subtitle_file = None
            (
                subtitle_file_path,
                subtitle_tr_file_path,
            ) = segments_to_srt(
                segments=transcription.segments,
                audio_file_path=audio,
                translation=subtitle_tr,
                translation_languages=sub_tr_languages,
            )

        return transcription_text, translated_text, transcription_file_path, translated_file_path, subtitle_file_path, subtitle_tr_file_path
    else:
        raise RuntimeError(f"Transcription failed.")
