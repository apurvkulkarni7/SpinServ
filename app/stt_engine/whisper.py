
from openai import OpenAI
import os
import requests
import gradio as gr

languages = [
    'auto-detect', 'english', 'german', 'afrikaans', 'albanian', 
    'amharic', 'arabic', 'armenian', 'assamese', 'azerbaijani',
    'bashkir', 'basque', 'belarusian', 'bengali', 'bosnian',
    'breton', 'bulgarian', 'burmese', 'cantonese', 'castilian',
    'catalan', 'chinese', 'croatian', 'czech', 'danish', 'dutch',
    'estonian', 'faroese', 'finnish', 'flemish', 'french', 'galician',
    'georgian', 'greek', 'gujarati', 'haitian', 'haitian creole',
    'hausa', 'hawaiian', 'hebrew', 'hindi', 'hungarian', 'icelandic',
    'indonesian', 'italian', 'japanese', 'javanese', 'kannada',
    'kazakh', 'khmer', 'korean', 'lao', 'latin', 'latvian',
    'letzeburgesch', 'lingala', 'lithuanian', 'luxembourgish',
    'macedonian', 'malagasy', 'malay', 'malayalam', 'maltese',
    'mandarin', 'maori', 'marathi', 'moldavian', 'moldovan', 'mongolian', 'myanmar', 'nepali', 'norwegian', 'nynorsk', 'occitan', 'panjabi', 'pashto', 'persian', 'polish', 'portuguese', 'punjabi', 'pushto', 'romanian', 'russian', 'sanskrit', 'serbian', 'shona', 'sindhi', 'sinhala', 'sinhalese', 'slovak', 'slovenian', 'somali', 'spanish', 'sundanese', 'swahili', 'swedish', 'tagalog', 'tajik', 'tamil', 'tatar', 'telugu', 'thai', 'tibetan', 'turkish', 'turkmen', 'ukrainian', 'urdu', 'uzbek', 'valencian', 'vietnamese', 'welsh', 'yiddish', 'yoruba'
]

def whisper_transcription(audio,input_language, translate=False, tr_languages=[]):
    """audio: path to audio file in wav format"""
    
    audio_file= open(audio, "rb")

    client = OpenAI(
                base_url="https://llm.scads.ai/v1",
                api_key=os.environ['OPENAI_API_KEY']
                )
    
    model_params = {
        "model": "openai/whisper-large-v3", 
        "file": audio_file,
        "response_format": "json",
    }
    
    if input_language != 'auto-detect':
        model_params["language"] = input_language
    
    transcription = client.audio.transcriptions.create(**model_params)
    if transcription:
        transcription_text = transcription.text
        transcription_lang = transcription.language
        if translate:
            system_prompt = "You are a professional translator. Translate the text to formal and polite language."
            user_prompt = f"Translate the following text into {", ".join(tr_languages)}:\n\n'{transcription_text}'\n\nRespond with each translation separated and labeled clearly."
            chat_params = {
                "model": "meta-llama/Llama-4-Scout-17B-16E-Instruct",
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
            }
            chat_completion = client.chat.completions.create(**chat_params)
            translated_text = chat_completion.choices[0].message.content
            return transcription_text, translated_text
        else:
            return transcription_text, None
    
    else:
    
        raise RuntimeError(f"Transcription failed.")
    
    # import pprint
    # pprint.pprint(transcription)
    # print("[STT-OpenAIWishper]: Successfully transcribed.")
    # return transcription.text
    # api_url = "https://llm.scads.ai/v1/audio/transcriptions"
    # api_key = os.getenv("OPENAI_API_KEY", "dummy-key")  # optional depending on server

    # with open(audio, "rb") as audio_file:
    #     files = {
    #         "file": (audio, audio_file, "audio/wav")
    #     }

    #     data = {
    #         "model": "openai/whisper-large-v3",
    #         "response_format": "json",
    #         "translate": True,
    #         "task": "translate"
    #     }

    #     if input_language != "auto-detect":
    #         data["language"] = input_language

    #     headers = {
    #         "Authorization": f"Bearer {api_key}"
    #     }

    #     response = requests.post(api_url, files=files, data=data, headers=headers)

    # if response.ok:
    #     import pprint
    #     pprint.pprint(response.json())
    #     return response.json().get("text", "[No transcription returned]")
    # else:
    #     raise RuntimeError(f"Transcription failed: {response.status_code} - {response.text}")
