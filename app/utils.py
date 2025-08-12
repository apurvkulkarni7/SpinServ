import gradio as gr
import json
from pprint import pprint
import sys
import pandas as pd
import re
import os
from dotenv import load_dotenv
from openai import OpenAI, InternalServerError
import json
from pytubefix import YouTube
from pytubefix.cli import on_progress
import re
import tempfile

load_dotenv()

VOICE_JSON_PATH = "app/models/voices.json"

def load_dictionary(file="app/models/dictionary.json", type="dataframe"):
    # JSON -> Dict -> Dataframe
    with open(file, "r") as f:
        dictionary = json.load(f)
    if type == "dataframe":
        if dictionary is None:
            df = pd
        else:
            df = pd.DataFrame(
                list(dictionary.items()), columns=["Word", "Pronunciation"]
            )
        return df
    return dictionary


def dataframe_to_dict(df: pd.DataFrame):
    # Drop any rows where Key is NaN
    df = df.dropna(subset=["Word"])
    return dict(zip(df["Word"], df["Pronunciation"]))


def load_voices():
    with open(os.path.abspath("app/models/voices.json"), "r") as f:
        voices = json.load(f)
    # Map speakers -> voice settings
    speaker_map = {v["speaker"]: v for v in voices}
    return voices, speaker_map


def load_text(file):
    if file is None:
        return ""
    with open(file, "r") as f:
        file_content = f.read()
    return file_content


def dier(msg):
    pprint(msg)
    sys.exit(10)


def calculate_speaker_choices(lang_text, gender_text):
    # Calculates speaker dropdown list based on provided language and gender
    return [
        voice["speaker"]
        for voice in load_voices()[0]
        if voice["language"] == lang_text and voice["gender"] == gender_text
    ]


def update_speakers(lang, gender):
    choices = calculate_speaker_choices(lang, gender)
    return gr.Dropdown(choices=choices, value=choices[0] if choices else None)


# def update_dropdown(model_name, lang, gender=None):
#     if gender == None:
#         genders = get_gender(model_name=model_name, language=lang)
#         speakers = ["Select language and gender"]
#         return (
#             gr.Dropdown(choices=genders, value=genders[0] if genders else None),
#             gr.Dropdown(choices=speakers, value=speakers[0])
#             )
#     else:
#         speakers = get_speaker(model_name=model_name, language=lang, gender=gender)
#         return gr.Dropdown(
#             choices=speakers, value=speakers[0] if speakers else None
#         )

def update_dropdown(model_name, lang, gender=None):
    if gender is None or gender == "" or gender == "Select language":
        genders = get_gender(model_name=model_name, language=lang)
        speakers = ["Select language and gender"]
        return (
            gr.update(choices=genders, value=genders[0] if genders else None),
            gr.update(choices=speakers, value=speakers[0])
        )
    else:
        speakers = get_speaker(model_name=model_name, language=lang, gender=gender)
        return (
            gr.update(),  # No update to gender dropdown
            gr.update(choices=speakers, value=speakers[0] if speakers else None)
        )


def update_parameters(speaker_name):
    """When speaker changes, update parameter knobs in UI"""
    if speaker_name in load_voices()[1].keys():
        voice = load_voices()[1][speaker_name]
        params = voice.get("model_parameters", {})
        return (
            params.get("temperature", 0.9),
            params.get("repetition_penalty", 5),
            params.get("split_sentences", True),
            params.get("speed", 1.0),
            params.get("audio", {}).get("output_sample_rate", 24000),
        )
    else:
        return (
            0.9,
            5,
            True,
            1.0,
            24000,
        )


# def check_device(device):
#     if device == "cuda":
#         if not torch.cuda.is_available():
#             device = "cpu"
#             raise ValueError("NVIDIA GPU is not available. Switching to CPU.")
#     return device


def load_voice_data():
    json_file_path = VOICE_JSON_PATH
    try:
        with open(json_file_path, "r") as file:
            data = json.load(file)
    except FileNotFoundError:
        print(f"File {json_file_path} not found.")
        return {}
    except json.JSONDecodeError:
        print(f"Failed to parse JSON in file {json_file_path}.")
        return {}

    return pd.DataFrame(data)


def prepare_header():
    with open("app/static/js/script.js", "r") as f_js:
        js_content = f_js.read()

    with open("app/static/head.html.orig", "r") as f_html:
        html_template = f_html.read()

    # Replace the first <script>...</script> block
    updated_html = re.sub(
        r"<script[^>]*>.*?</script>",
        f"<script>\n{js_content}\n</script>",
        html_template,
        flags=re.DOTALL,
    )

    with open("app/static/head.html", "w+") as f_out:
        f_out.write(updated_html)

    with open("app/static/head.html", "r") as f_head:
        final_header_content = f_head.read()

    return final_header_content


VOICE_DATA = load_voice_data()


def get_lang(model_name):
    return sorted(
        VOICE_DATA[VOICE_DATA["model_name"] == model_name]["language"].unique()
    )

def get_gender(model_name, language):
    model_name = model_name
    return sorted(
        VOICE_DATA[
            (VOICE_DATA["model_name"] == model_name)
            & (VOICE_DATA["language"] == language)
        ]["gender"].unique()
    )


def get_speaker(model_name, language, gender):
    model_name = model_name
    return sorted(
        VOICE_DATA[
            (VOICE_DATA["model_name"] == model_name)
            & (VOICE_DATA["language"] == language)
            & (VOICE_DATA["gender"] == gender)
        ]["speaker"].unique()
    )


def chatbot(system_prompt, user_prompt):
    client = OpenAI(
        base_url="https://llm.scads.ai/v1", api_key=os.environ["OPENAI_API_KEY"],
        timeout=60
    )
    model_list = [i.strip() for i in os.environ["TRANSLATION_MODEL"].split(",")]
    for model in model_list:
        try:
            chat_params = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            chat_completion = client.chat.completions.create(**chat_params)
            return chat_completion.choices[0].message.content
        except InternalServerError as e:
            print(f"Internal server error occurred for model {model}: {str(e)}")
            print("Switching to next model...")
            continue
        except Exception as e:
            print(f"Error occurred in {model}: {str(e)}")
            print("Switching to next model...")
            continue
    return None 

def write_to_file(contents, file_path, write_type='w'):
    with open(file=file_path, mode=write_type, encoding="utf-8") as f:
        f.write(contents)
    return file_path


def get_youtbe_audio(url:str):

    tmp_dir = tempfile.TemporaryDirectory(delete=False)
    progress_callback = on_progress
    try:
        yt = YouTube(url, on_progress_callback=progress_callback)
    except Exception as exc:
        raise ValueError(f"Could not initialise YouTube object for URL {url!r}: {exc}")
    audio = yt.streams.get_audio_only().download(output_path=tmp_dir.name)
    return audio

def get_youtube(youtube_source:str):
    
    # video link
    if "watch?v=" in youtube_source:
        match = re.search(r"v=([^&]+)", youtube_source)
        #youtube_source = youtube_source.replace("watch?v=","embed/")
    
    # sharelink
    if "https://youtu.be/" in youtube_source:
        match = re.search(r".be/([^&]+)\?si",youtube_source)
        youtube_source = youtube_source.replace("watch?v=","embed/")
        youtube_source = youtube_source.replace("https://youtu.be/", "https://www.youtube.com/embed/")
    
    if match:
        video_code = match.group(1)
        youtube_source = "https://www.youtube.com/embed/" + video_code

    #embed_html = f'<embed width="100%" src="{youtube_source}" title="YouTube video player"></embed>'
    embed_html = f'<iframe width="100%" height="345" src="{youtube_source}"></iframe>'
    embed_video = gr.HTML(embed_html, visible=True)
    
    audio = get_youtbe_audio(youtube_source)

    audio_source = gr.Audio(label="Upload Audio File", type="filepath", interactive=False, visible=True, value=audio, show_download_button=False)

    return embed_video, audio_source


from multiprocessing import Manager
import time
from tempfile import TemporaryDirectory

class SessionDict:
    def __init__(self, max_size=10):
        self.max_size = max_size
        self.manager = Manager()
        self.session_dict = self.manager.dict()
    
    def _init_session_dict(self, session_id: str):
        if len(self.session_dict) >= self.max_size:
            self._flush()
        timestamp = time.time()
        self.session_dict[session_id] = self.manager.dict()
        self.session_dict[session_id]['timestamp'] = timestamp
        self.session_dict[session_id]['output_dir_obj'] = TemporaryDirectory(delete=False, ignore_cleanup_errors=True)
        self.session_dict[session_id]['output_dir'] = self.session_dict[session_id]['output_dir_obj'].name
                
    def put(self, session_id, key, value):
        if session_id not in self.session_dict.keys():
            self._init_session_dict(session_id)
        self.session_dict[session_id][key] = value

    def get(self, session_id):
        return self.session_dict.get(session_id)

    def _flush(self):
        print(f"Max size of the dictionary reached: {len(self.session_dict)}")
        last_n_sessions = int(0.3*len(self.session_dict))
        print("Flushing")
        sorted_sessions = sorted(self.session_dict, key=lambda session: self.get(session).get("timestamp"))
        for session in sorted_sessions[:last_n_sessions]:
            print(f"Clearing : {session}")
            self.session_dict[session]['output_dir_obj'].cleanup()
            del self.session_dict[session]
