import sys
import gradio as gr
import json
import torch
import re
from app.utils import (
    get_device,
    load_text,
    update_speakers,
    load_dictionary,
    update_parameters,
    check_device,
    prepare_header,
    get_lang,
    update_dropdown,
)
from app.tts_engine import get_tts_model
from app.tts_engine.base import BaseTTSModel
from multiprocessing import Process, Manager
from app.stt_engine.whisper import whisper_transcription, languages
import time
import uuid

processes = {}
manager = Manager()
tts_output = manager.dict()


def update_tts_model(model_name, device):
    device = check_device(device=device)
    model = get_tts_model(model_name, device)
    return device, model


def xttsv2_tab_selected():
    return gr.State("xttsv2")


def kokoro_tab_selected():
    return gr.State("kokoro")


def tts_task(session_id, args):
    print(f"[{session_id}] TTS synthesis started...")

    tts_output[session_id] = args["tts_model"].synthesize(
        text=args["text"],
        dictionary_df=args["dictionary_df"],
        speaker_name=args["speaker"],
        language=args["language"],
        gender=args["gender"],
        temperature=args["temp"],
        repetition_penalty=args["penalty"],
        split_sentences=args["split"],
        speed=args["speed"],
        output_sample_rate=args["sample_rate"],
    )
    print(f"[{session_id}] TTS synthesis completed.")


def start_tts(
    session_id,
    tts_model,
    text,
    dictionary_df,
    speaker,
    language,
    gender,
    temp,
    penalty,
    split,
    speed,
    sample_rate,
):

    if session_id in processes and processes[session_id].is_alive():
        processes[session_id].terminate()
        processes[session_id].join()

    args = {
        "tts_model": tts_model,
        "text": text,
        "dictionary_df": dictionary_df,
        "speaker": speaker,
        "language": language,
        "gender": gender,
        "temp": temp,
        "penalty": penalty,
        "split": split,
        "speed": speed,
        "sample_rate": sample_rate,
    }

    p = Process(target=tts_task, args=(session_id, args))
    processes[session_id] = p
    p.start()

    while p.is_alive():
        time.sleep(0.5)
    yield tts_output.get(session_id, None)


def cancel_tts(session_id):
    p = processes.get(session_id)
    if p and p.is_alive():
        print(f"[{session_id}] Terminating process {p}")
        p.kill()
    yield None


def build_interface():
    # Load voices JSON
    with gr.Blocks(
        theme=gr.themes.Ocean(),
        head=prepare_header(),
        css_paths=["app/static/css/style.css"],
    ) as demo:
        session_id = gr.State(lambda: str(uuid.uuid4()))
        # gr.HTML()
        gr.HTML(
            """
<div style="overflow: visible; margin: 0; padding: 0; height:70px; width: 85%">
    <h1 style="display: flex; align-items: center; margin: 0; padding: 0;">
        <a href="https://www.scads.ai" target="_blank" style="display: flex; align-items: center; text-decoration: none; color: inherit;">
            <img src="https://scads.ai/wp-content/themes/scads2023/assets/images/logo.png" 
                 alt="Logo" style="height: 50px; margin-right: 12px;">
        </a>
        <span style="font-size: 50px; line-height: 1; display: inline-block;">SpInServ<span style="margin-left:1em ; font-size: 30px;">Speech Intelligence Service</span></span>
    </h1>
</div>
<div id="theme-toggle" style="position: absolute; top: 10px; right: 10px; z-index: 1000;">
  <button onclick="toggleTheme()" style="padding: 5px 10px; border-radius: 6px; cursor: pointer;">Toggle Theme</button>
</div>
"""
        )

        with gr.Tab("Text to Speech", elem_id="serviceType") as tts_tab:
            with gr.Row(equal_height=True):
                with gr.Column(scale=9):
                    text_input = gr.Textbox(
                        label="Text",
                        placeholder="Enter text to convert to speech",
                        lines=10,
                        max_lines=10,
                        show_copy_button=True,
                    )
                with gr.Column(scale=1):
                    file_upload = gr.File(
                        label="Upload Text File", type="filepath", file_types=[".txt"]
                    )

            # When a file is uploaded, populate the text box
            file_upload.change(fn=load_text, inputs=file_upload, outputs=text_input)

            with gr.Row(equal_height=True):
                with gr.Column(scale=9):
                    dictionary_table = gr.DataFrame(
                        value=load_dictionary(),
                        headers=["Word", "Pronunciation"],
                        datatype=["str", "str"],
                        row_count=(7, "dynamic"),
                        col_count=(2, "fixed"),
                        label="Word dictionary",
                        max_height=300,
                        show_copy_button=True,
                        show_search=True,
                        show_row_numbers=True,
                        wrap=True,
                    )
                with gr.Column(scale=1):
                    dictionary_upload = gr.File(
                        label="Upload lexicon dictionary in JSON format",
                        file_types=[".json"],
                        type="filepath",
                        scale=9,
                    )
                    process_button = gr.Button("Process JSON", scale=1)
            process_button.click(
                fn=load_dictionary, inputs=dictionary_upload, outputs=dictionary_table
            )

            gr.Markdown("## Models")
            with gr.Tab("XTTSV2", elem_id="xttsv2Tab") as xttsv2_tab:
                tts_model_name = gr.State("xttsv2")
                gr.Markdown("## 🎛️ Basic Setup")
                with gr.Row():
                    lang_dropdown = gr.Dropdown(
                        label="Language",
                        interactive=True,
                        choices=["en", "de"],
                        value="en",
                    )
                    gender_dropdown = gr.Dropdown(
                        label="Gender",
                        interactive=True,
                        choices=["male", "female"],
                        value="female",
                    )
                    speaker_dropdown = gr.Dropdown(
                        choices=[], label="Speaker", interactive=True
                    )

                # Update the speaker_dropdown on updating either lang_dropdown or gender_dropdown
                lang_dropdown.change(
                    update_speakers,
                    inputs=[lang_dropdown, gender_dropdown],
                    outputs=speaker_dropdown,
                )
                gender_dropdown.change(
                    update_speakers,
                    inputs=[lang_dropdown, gender_dropdown],
                    outputs=speaker_dropdown,
                )

                # dict_output = gr.JSON(label="Dictionary Output")
                gr.Markdown("## 🎛️ Model Parameters")
                with gr.Row(equal_height=True):
                    with gr.Column():
                        speed = gr.Slider(
                            0.5,
                            2.0,
                            step=0.1,
                            value=1.0,
                            interactive=True,
                            label="Speaking Speed",
                            info="Adjust how fast the speech sounds.",
                        )
                    with gr.Column():
                        temperature = gr.Slider(
                            0.1,
                            1,
                            step=0.1,
                            value=0.65,
                            interactive=True,
                            label="Temperature",
                            info="Lower = clear & safe, Higher = more expressive.",
                        )
                    with gr.Column():
                        repetition_penalty = gr.Slider(
                            1,
                            10,
                            step=0.5,
                            value=5,
                            interactive=True,
                            label="Repetition Penalty",
                            info="Higher values help avoid repeating words or sounds.",
                        )
                    with gr.Column():
                        with gr.Row():
                            sentence_split = gr.Checkbox(
                                value=True, interactive=True, label="Sentence Splitting"
                            )
                        with gr.Row():
                            output_sample_rate = gr.Number(
                                label="Output Sample Rate (Hz)", value=24000
                            )

                # When speaker is changed, update parameters
                speaker_dropdown.change(
                    fn=update_parameters,
                    inputs=[speaker_dropdown],
                    outputs=[
                        temperature,
                        repetition_penalty,
                        sentence_split,
                        speed,
                        output_sample_rate,
                    ],
                )

                gr.Markdown("## ⚡ Device Settings")
                device_dropdown = gr.Dropdown(
                    choices=["cpu", "cuda"],
                    value=get_device(),
                    label="Device (CPU or GPU)",
                )
                device, initial_tts_model_value = update_tts_model(
                    tts_model_name.value, device_dropdown.value
                )
                tts_model = gr.State(initial_tts_model_value)

                device_dropdown.change(
                    fn=update_tts_model,
                    inputs=[tts_model_name, device_dropdown],
                    outputs=[device_dropdown, tts_model],
                )

                # Synthesize
                with gr.Row():
                    synth_button = gr.Button("🎤 Generate Speech")
                    cancel_button = gr.Button("❌ Cancel Generation")

                audio_output = gr.Audio(
                    label="Generated Speech", type="filepath", show_download_button=True
                )

                synth_button.click(
                    fn=start_tts,
                    inputs=[
                        session_id,
                        tts_model,
                        text_input,
                        dictionary_table,
                        speaker_dropdown,
                        lang_dropdown,
                        gender_dropdown,
                        temperature,
                        repetition_penalty,
                        sentence_split,
                        speed,
                        output_sample_rate,
                    ],
                    outputs=audio_output,
                )

                cancel_button.click(
                    fn=cancel_tts, inputs=[session_id], outputs=audio_output
                )

            with gr.Tab("Kokoro", elem_id="kokoroTab") as kokoro_tab:
                gr.Markdown(
                    "This service is provided through the [ScaDS.AI LLM Service](https://llm.scads.ai/). By using it, you agree to adhere to the additional policies and guidelines established by ScaDS.AI."
                )
                tts_model_name = gr.State("kokoro")
                gr.Markdown("## 🎛️ Basic Setup")
                with gr.Row():
                    lang_dropdown = gr.Dropdown(
                        label="Language",
                        interactive=True,
                        choices=get_lang(tts_model_name.value),
                    )

                    gender_dropdown = gr.Dropdown(
                        label="Gender", choices=["Select language"], interactive=True
                    )

                    speaker_dropdown = gr.Dropdown(
                        label="Speaker",
                        choices=["Select language and gender"],
                        interactive=True,
                    )

                # Update the speaker_dropdown on updating either lang_dropdown or gender_dropdown
                lang_dropdown.change(
                    update_dropdown,
                    inputs=[tts_model_name, lang_dropdown],
                    outputs=[gender_dropdown, speaker_dropdown],
                )

                gender_dropdown.change(
                    update_dropdown,
                    inputs=[tts_model_name, lang_dropdown, gender_dropdown],
                    outputs=[gender_dropdown, speaker_dropdown],
                )

                device, initial_tts_model_value = update_tts_model(
                    device="gpu",
                    model_name=tts_model_name.value,
                )
                tts_model = gr.State(initial_tts_model_value)

                # Synthesys
                with gr.Row():
                    synth_button = gr.Button("🎤 Generate Speech")
                    cancel_button = gr.Button("❌ Cancel Generation")

                audio_output = gr.Audio(
                    label="Generated Audio", type="filepath", show_download_button=True
                )

                synth_button.click(
                    fn=start_tts,
                    inputs=[
                        session_id,
                        tts_model,
                        text_input,
                        dictionary_table,
                        speaker_dropdown,
                        lang_dropdown,
                        gender_dropdown,
                        gr.State(None),
                        gr.State(None),
                        gr.State(None),
                        gr.State(None),
                        gr.State(None),
                    ],
                    outputs=audio_output,
                )
                cancel_button.click(
                    fn=cancel_tts, inputs=[session_id], outputs=audio_output
                )

            xttsv2_tab.select(fn=kokoro_tab_selected, outputs=tts_model_name)
            kokoro_tab.select(fn=kokoro_tab_selected, outputs=tts_model_name)

        with gr.Tab("Speech to Text", elem_id="serviceType") as tts_tab:
            with gr.Row(equal_height=True):
                with gr.Column():
                    gr.Markdown("## Select Source")
                    with gr.Tab("Audio File"):
                        audio_source = gr.Audio(
                            label="Upload Audio File", type="filepath", interactive=True
                        )

                    gr.Markdown("## Model")
                    with gr.Tab(
                        "Whisper Large v3", elem_id="whisperTab"
                    ) as whisper_tab:
                        gr.Markdown(
                            "This service is provided through the [ScaDS.AI LLM Service](https://llm.scads.ai/). By using it, you agree to adhere to the additional policies and guidelines established by ScaDS.AI."
                        )

                        language_dropdown = gr.Dropdown(
                            label="Select Audio Language",
                            info="If set, the transcription will be faster",
                            choices=languages,
                            value="auto-detect",
                        )
                    tr_languages = [
                        "English",
                        "German",
                        "French",
                        "Spanish",
                        "Chinese",
                        "Japanese",
                    ]
                    with gr.Row(equal_height=True):
                        translate_checkbox = gr.Checkbox(
                            label="Translate", value=False, scale=1
                        )
                        tr_lang = gr.Dropdown(
                            choices=[],
                            interactive=False,
                            label="",
                            visible=False,
                            scale=2,
                        )

                    def render_translation_dropdown(translate):
                        if translate:
                            return gr.Dropdown(
                                tr_languages,
                                label="Select a language",
                                interactive=True,
                                visible=True,
                                multiselect=True,
                            )
                        else:
                            return gr.Dropdown(
                                choices=[],
                                label="",
                                interactive=False,
                                visible=False,
                                multiselect=True,
                            )

                    translate_checkbox.change(
                        fn=render_translation_dropdown,
                        inputs=[translate_checkbox],
                        outputs=[tr_lang],
                    )
                    process_audio_button = gr.Button("Transcribe")

                with gr.Column():
                    transcription_textbox = gr.Textbox(
                        label="Transcription",
                        show_copy_button=True,
                        interactive=True,
                        lines=15,
                        max_lines=15,
                    )
                    translation_textbox = gr.Textbox(
                        label="Translation",
                        show_copy_button=True,
                        visible=False,
                        interactive=True,
                        lines=15,
                        max_lines=15,
                    )

            def get_transcription(audio, input_lang, translate, tr_lang):
                transcription, translation = whisper_transcription(
                    audio, input_lang, translate, tr_lang
                )
                visible = translation is not None
                return (
                    gr.Textbox(
                        label="Transcription",
                        value=transcription,
                        interactive=True,
                        lines=15,
                        max_lines=15,
                    ),
                    gr.Textbox(
                        label="Translation",
                        value=translation,
                        visible=visible,
                        interactive=True,
                        lines=15,
                        max_lines=15,
                    ),
                )

            process_audio_button.click(
                fn=get_transcription,
                inputs=[audio_source, language_dropdown, translate_checkbox, tr_lang],
                outputs=[transcription_textbox, translation_textbox],
            )

    return demo
