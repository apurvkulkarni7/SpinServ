import uuid
import time
from multiprocessing import Process, Manager
from typing import Dict, List, Generator, Tuple, Any
import gradio as gr


from app.utils import (
    load_text,
    update_speakers,
    load_dictionary,
    update_parameters,
    prepare_header,
    get_lang,
    update_dropdown,
    get_youtube
)
from app.stt_engine.whisper_large import whisper_transcription, languages
from app.tts_engine.subtitle_generator import WhisperSubtitleGenerator
from app.tts_engine import get_tts_model
from app.logger import logger

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
XTTSV2_MODEL = "xttsv2"
KOKORO_MODEL = "kokoro"

# --------------------------------------------------------------------------- #
# Global objects
# --------------------------------------------------------------------------- #
processes: Dict[str, Process] = {}
# manager = Manager()
# session_dict = manager.dict()
from app.utils import SessionDict

SESSION_MANAGER = SessionDict()
subtitle_generator = WhisperSubtitleGenerator(model_size="tiny")

translation_language_list_total = [
    "English",
    "German",
    "French",
    "Spanish",
    "Japanese"
]

# --------------------------------------------------------------------------- #
# Helper functions
# --------------------------------------------------------------------------- #

def xttsv2_tab_selected() -> gr.State:
    """Return a Gradio State indicating the XTTSV2 tab is selected."""
    return gr.State(XTTSV2_MODEL)

def kokoro_tab_selected() -> gr.State:
    """Return a Gradio State indicating the Kokoro tab is selected."""
    return gr.State(KOKORO_MODEL)

def create_session_id() -> str:
    """Generate a new UUID string for a user session."""
    return str(uuid.uuid4())

def init_session() -> gr.State:
    session_id = gr.State(create_session_id())
    session_id_value = session_id.value
    SESSION_MANAGER._init_session_dict(session_id_value)
    logger.info(f"Started new session: {session_id_value}")
    logger.debug(SESSION_MANAGER.get(session_id_value))
    return session_id

def create_gui_input():
    # Text input / file upload
    gr.Markdown("## ✏️ Input")
    with gr.Row(equal_height=True) as input_row:
        with gr.Column(scale=9):
            text_input = gr.Textbox(
                label="Text",
                placeholder="Enter text to convert to speech",
                lines=10,
                max_lines=10,
                show_copy_button=True,
                scale=9
            )
        with gr.Column(scale=1):
            file_upload = gr.File(
                label="Upload Text File", type="filepath", file_types=[".txt"],scale=1
            )
    file_upload.change(fn=load_text, inputs=file_upload, outputs=text_input)

    # Dictionary table & upload
    gr.Markdown("## 📖 Customize Pronunciation")
    with gr.Row(equal_height=True) as dict_row:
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
                wrap=True
            )
        with gr.Column(scale=1):
            gr.Markdown("The dictionary can be added using json file in following format")
            gr.Markdown("""```json
                        { 
                        "algorithm": "al-guh-rith-um",
                        "artificial": "ahr-tuh-fish-uhl"
                        }
                        ```""")
            dictionary_upload = gr.File(
                label="Upload lexicon dictionary in JSON format",
                file_types=[".json"],
                type="filepath"
            )
            process_button = gr.Button("Process Dictionary")
    
    process_button.click(
        fn=load_dictionary, inputs=dictionary_upload, outputs=dictionary_table
    )
    return input_row, dict_row, text_input, dictionary_table

def get_translation_dropdown(enabled: bool) -> gr.Dropdown:
    """
    Build the translation language dropdown.

    Parameters
    ----------
    enabled : bool
        Whether the dropdown should be visible and interactive.

    Returns
    -------
    gr.Dropdown
        Configured dropdown component.
    """
    if enabled:
        return gr.Dropdown(
            translation_language_list_total,
            label="Select a language",
            interactive=True,
            visible=True,
            multiselect=True,
        )
    return gr.Dropdown(
        choices=[],
        label="",
        interactive=False,
        visible=False,
        multiselect=True,
    )

def create_download_buttons() -> Tuple[
    gr.DownloadButton, gr.DownloadButton, gr.DownloadButton
]:
    """
    Create the three download buttons used after TTS generation.

    Returns
    -------
    Tuple[gr.DownloadButton, gr.DownloadButton, gr.DownloadButton]
        (audio, subtitle, translated subtitle) buttons with default visibility.
    """
    audio_btn = gr.DownloadButton(
        "Download generated audio", interactive=False, visible=False
    )
    subtitle_btn = gr.DownloadButton(
        "Download subtitle", interactive=False, visible=False
    )
    subtitle_tr_btn = gr.DownloadButton(
        "Download translated subtitle", interactive=False, visible=False
    )
    return audio_btn, subtitle_btn, subtitle_tr_btn

def create_gui_subtitle():
    with gr.Row() as subtitle_row:
            # Subtitle options
            generate_subtitle_checkbox = gr.Checkbox(
                label="Generate Subtitle", value=False
            )
            with gr.Column():
                generate_subtitle_translation_checkbox = gr.Checkbox(
                    label="Generate Translated Subtitle", value=False
                )
                sub_tr_lang_dropdown = get_translation_dropdown(False)
    return generate_subtitle_checkbox, generate_subtitle_translation_checkbox, sub_tr_lang_dropdown

def create_gui_output():
    with gr.Column() as output:
        # Synthesis buttons
        with gr.Row():
            synth_button = gr.Button("🎤 Generate Speech")
            cancel_button = gr.Button("❌ Cancel")

        gr.Markdown("## 🎤 Result")
        # Output components
        audio_output = gr.Audio(label="Generated Speech", type="filepath", show_download_button=True,elem_id="audio_output")
        with gr.Row():
            download_audio_btn, download_subtitle_btn, download_subtitle_tr_btn = create_download_buttons()       
    return output, synth_button, cancel_button, audio_output, download_audio_btn, download_subtitle_btn, download_subtitle_tr_btn

def tts_task(session_id: str, args: Dict[str, Any]) -> None:
    
    logger.info(f"[{session_id}] TTS synthesis started...")

    audio_path = args["tts_model"].synthesize(
        output_dir=SESSION_MANAGER.get(session_id).get("output_dir"),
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
    SESSION_MANAGER.put(session_id,"audio_path",audio_path)
    logger.info(f"[{session_id}] TTS synthesis completed.")
    gr.Info("TTS synthesis completed.")

    if args["generate_subtitle"] or args["generate_subtitle_tr"]:
        gr.Info("Generating subtitles. Please wait...")
        transcription = subtitle_generator.transcribe_audio(audio_path)
        (
            subtitle_path,
            subtitle_tr_path,
        ) = subtitle_generator.segments_to_srt(
            segments=transcription["segments"],
            audio_file_path=audio_path,
            translation=args["generate_subtitle_tr"],
            translation_languages=args["translation_language_list"],
        )
        SESSION_MANAGER.put(session_id,"subtitle_path",subtitle_path)
        SESSION_MANAGER.put(session_id,"subtitle_tr_path",subtitle_tr_path)

def start_tts(
    session_id: gr.State,
    tts_model: Any,
    text: str,
    dictionary_df: Any,
    speaker: str,
    language: str,
    gender: str,
    temp: float,
    penalty: float,
    split: bool,
    speed: float,
    sample_rate: int,
    generate_subtitle: bool,
    generate_subtitle_tr: bool,
    translation_language_list: List[str],
) -> Generator[Tuple[Any, ...], None, None]:
    
    if isinstance(session_id, gr.State):
        session_id = session_id.value
    
    # Terminate any existing process for this session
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
        "generate_subtitle": generate_subtitle,
        "generate_subtitle_tr": generate_subtitle_tr,
        "translation_language_list": translation_language_list,
    }

    null_output = (
                gr.Audio(label="Generated Audio", type="filepath", value=None),
                gr.DownloadButton("Download generated audio", visible=False),
                gr.DownloadButton("Download subtitle", visible=False),
                gr.DownloadButton("Download translated subtitle", visible=False),
            )
    try:
        p = Process(target=tts_task, args=(session_id, args))
        processes[session_id] = p
        p.start()

        while p.is_alive():
            time.sleep(0.5)
        try:
            output = SESSION_MANAGER.get(session_id)
        except:
            output = None
        logger.debug(f"{session_id}: {output}")
        if output:
            audio_path = output.get("audio_path")
            sub_path = output.get("subtitle_path")
            sub_tr_path = output.get("subtitle_tr_path")
            visible_sub = sub_path is not None
            visible_sub_tr = sub_tr_path is not None

            yield (
                audio_path,
                gr.DownloadButton(
                    "Download generated audio",
                    value=audio_path,
                    interactive=True,
                    visible=True,
                ),
                gr.DownloadButton(
                    "Download subtitle",
                    value=sub_path,
                    interactive=visible_sub,
                    visible=visible_sub,
                ),
                gr.DownloadButton(
                    "Download translated subtitle",
                    value=sub_tr_path,
                    interactive=visible_sub_tr,
                    visible=visible_sub_tr,
                ),
            )
        else:
            yield null_output
    except:
        yield null_output

def cancel_tts(session_id: str) -> Generator[None, None, None]:
    if isinstance(session_id,gr.State):
        session_id = session_id.value
    p = processes.get(session_id)
    if p and p.is_alive():
        logger.info(f"[{session_id}] Terminating process {p}")
        p.kill()
    yield (
        None,
        gr.DownloadButton("Download audio", interactive=False, visible=False),
        gr.DownloadButton("Download subtitle", interactive=False, visible=False),
        gr.DownloadButton("Download translated subtitle", interactive=False, visible=False),
    )

def process_input_audio(file_path):
    logger.debug(f"Got audio file: {file_path}")
    return file_path

def stt_task(session_id: str, args: Dict[str, Any]) -> None:
    logger.info(f"[{session_id}] STT synthesis started...")
    logger.debug(f"[{session_id}]: {args}")
    (
        transcription,
        translation,
        transcription_path,
        translation_path,
        subtitle_path,
        subtitle_tr_path,
    ) = whisper_transcription(
        audio=args["audio"],
        input_language=args["input_lang"],
        translate=args["translate"],
        tr_languages=args["tr_lang"],
        subtitle=args["generate_subtitle"],
        subtitle_tr=args["generate_subtitle_translation"],
        sub_tr_languages=args["sub_tr_lang"]
        )
    
    SESSION_MANAGER.put(session_id,"transcription",transcription)
    SESSION_MANAGER.put(session_id,"translation",translation)
    SESSION_MANAGER.put(session_id,"transcription_path",transcription_path)
    SESSION_MANAGER.put(session_id,"translation_path",translation_path)
    SESSION_MANAGER.put(session_id,"subtitle_path",subtitle_path)
    SESSION_MANAGER.put(session_id,"subtitle_tr_path",subtitle_tr_path)
    logger.info(f"[{session_id}] STT synthesis completed.")
    gr.Info("STT synthesis completed.")

def start_stt(
    session_id: gr.State,
    stt_model,
    audio_path,
    input_lang,
    translate,
    tr_lang,
    generate_subtitle,
    generate_subtitle_translation,
    sub_tr_lang
) -> Generator[Tuple[Any, ...], None, None]:

    if isinstance(session_id, gr.State):
        session_id = session_id.value

    # Terminate any existing process for this session
    if session_id in processes and processes[session_id].is_alive():
        processes[session_id].terminate()
        processes[session_id].join()

    args = {
        "stt_model": stt_model,
        "audio": audio_path,
        "input_lang":input_lang,
        "translate":translate,
        "tr_lang":tr_lang,
        "generate_subtitle":generate_subtitle,
        "generate_subtitle_translation":generate_subtitle_translation,
        "sub_tr_lang":sub_tr_lang
    }

    logger.debug(f"{session_id} : {args}")

    null_output = (
        gr.Textbox(label="Transcription",value="", visible=True,interactive=False),
        gr.Textbox(label="Translation", visible=False,interactive=False),
        gr.DownloadButton("Download transcription",interactive=False,visible=False,),
        gr.DownloadButton("Download translation",interactive=False,visible=False,),
        gr.DownloadButton("Download subtitle",interactive=False,visible=False,),
        gr.DownloadButton("Download translated subtitle",interactive=False,visible=False,),
    )

    try:
        p = Process(target=stt_task, args=(session_id, args))
        processes[session_id] = p
        p.start()

        while p.is_alive():
            time.sleep(0.5)
        try:
            output = SESSION_MANAGER.get(session_id)
        except:
            output = None
        logger.debug(f"{session_id}: {output}")
        if output:
            transcription = output.get("transcription")
            transcription_path = output.get("transcription_path")
            translation = output.get("translation")
            translation_path = output.get("translation_path")
            subtitle_path = output.get("subtitle_path")
            subtitle_tr_path = output.get("subtitle_tr_path")

            visible_trs = transcription_path is not None
            visible_trl = translation is not None
            visible_sub = subtitle_path is not None
            visible_sub_tr = subtitle_tr_path is not None

            yield (
                gr.Textbox(
                    label="Transcription",
                    value=transcription,
                    interactive=visible_trs,
                    visible=True,
                    lines=15,
                    max_lines=15,
                ),
                gr.Textbox(
                    label="Translation",
                    value=translation,
                    visible=visible_trl,
                    interactive=visible_trl,
                    lines=15,
                    max_lines=15,
                ),
                gr.DownloadButton(
                    "Download transcription",
                    value=transcription_path,
                    interactive=visible_trs,
                    visible=visible_trs,
                ),
                gr.DownloadButton(
                    "Download translation",
                    value=translation_path,
                    interactive=visible_trl,
                    visible=visible_trl,
                ),
                gr.DownloadButton(
                    "Download subtitle",
                    value=subtitle_path,
                    interactive=visible_sub,
                    visible=visible_sub,
                ),
                gr.DownloadButton(
                    "Download translated subtitle",
                    value=subtitle_tr_path,
                    interactive=visible_sub_tr,
                    visible=visible_sub_tr,
                ),
            )
        else:
            yield null_output
    except:
        yield null_output

def cancel_stt(session_id: gr.State) -> Generator[None, None, None]:
    if isinstance(session_id,gr.State):
        session_id = session_id.value
    p = processes.get(session_id)
    if p and p.is_alive():
        logger.info(f"[{session_id}] Terminating process {p}")
        p.kill()
    yield (
        gr.Textbox(label="Transcription", value="", visible=True, interactive=False),
        gr.Textbox(label="Translation", visible=False,interactive=False),
        gr.DownloadButton("Download transcription",interactive=False,visible=False,),
        gr.DownloadButton("Download translation",interactive=False,visible=False,),
        gr.DownloadButton("Download subtitle",interactive=False,visible=False,),
        gr.DownloadButton("Download translated subtitle",interactive=False,visible=False,)
    )

def build_xttsv2_tab(
    session_id: gr.State,
    tts_model_state: gr.State,
    text_input: gr.Textbox,
    dictionary_table: gr.DataFrame,
) -> Tuple[
    gr.Column,
    gr.Column,
]:
    tts_model_name = "xttsv2"
    tts_model_state = gr.State(tts_model_name)
    # session_id = gr.State(session_id)
    
    with gr.Column() as setup:

        with gr.Row():
            lang_dropdown = gr.Dropdown(
                label="Language", interactive=True, choices=["en", "de"], value="en"
            )
            gender_dropdown = gr.Dropdown(
                label="Gender", interactive=True, choices=["male", "female"], value="female"
            )
            speaker_dropdown = gr.Dropdown(choices=[], label="Speaker", interactive=True)

        # Sliders & checkboxes
        with gr.Row():
            speed = gr.Slider(0.5, 2.0, step=0.1, value=1.0, label="Speaking Speed")
            temperature = gr.Slider(0.1, 1, step=0.1, value=0.65, label="Temperature")
            repetition_penalty = gr.Slider(1, 10, step=0.5, value=5, label="Repetition Penalty")
            sentence_split = gr.Checkbox(value=True, label="Sentence Splitting")
            output_sample_rate = gr.Number(label="Output Sample Rate (Hz)", value=24000)

        # Subtitle options
        (
            generate_subtitle_checkbox,
            generate_subtitle_translation_checkbox,
            sub_tr_lang_dropdown,
        ) = create_gui_subtitle()

    # Bind UI callbacks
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
    generate_subtitle_translation_checkbox.change(
        fn=get_translation_dropdown,
        inputs=[generate_subtitle_translation_checkbox],
        outputs=[sub_tr_lang_dropdown],
    )

    # Initialise model
    tts_model = gr.State(get_tts_model(device="cuda", model_name=tts_model_state.value))

    (
        output,
        synth_button,
        cancel_button,
        audio_output,
        download_audio_btn,
        download_subtitle_btn,
        download_subtitle_tr_btn,
    ) = create_gui_output()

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
            generate_subtitle_checkbox,
            generate_subtitle_translation_checkbox,
            sub_tr_lang_dropdown,
        ],
        outputs=[
            audio_output,
            download_audio_btn,
            download_subtitle_btn,
            download_subtitle_tr_btn,
        ],
    )

    cancel_button.click(
        fn=cancel_tts,
        inputs=[session_id],
        outputs=[
            audio_output,
            download_audio_btn,
            download_subtitle_btn,
            download_subtitle_tr_btn,
        ],
    )

    return (
        setup,
        output,
    )

def build_kokoro_tab(
    session_id: gr.State,
    tts_model_state: gr.State,
    text_input: gr.Textbox,
    dictionary_table: gr.DataFrame,
) -> Tuple[
    gr.Column,
    gr.Column,
]:

    gr.Markdown("This service is provided through the [ScaDS.AI LLM Service](https://llm.scads.ai/). By using it, you agree to adhere to the additional policies and guidelines established by ScaDS.AI.")
    
    tts_model_name = "kokoro"
    tts_model_state = gr.State(tts_model_name)
    #session_id = gr.State(session_id)
    
    # Model‑specific UI
    with gr.Column() as setup:
        with gr.Row() as speaker_row:
            lang_dropdown = gr.Dropdown(
                label="Language",
                interactive=True,
                choices=get_lang(model_name=tts_model_name),
            )
            gender_dropdown = gr.Dropdown(
                label="Gender", choices=["Select language"], interactive=True
            )
            speaker_dropdown = gr.Dropdown(
                label="Speaker", choices=["Select language and gender"], interactive=True
            )
        (
            generate_subtitle_checkbox,
            generate_subtitle_translation_checkbox,
            sub_tr_lang_dropdown,
        ) = create_gui_subtitle()
        
    (
        output,
        synth_button,
        cancel_button,
        audio_output,
        download_audio_btn,
        download_subtitle_btn,
        download_subtitle_tr_btn,
    ) = create_gui_output()

    # Bind callbacks
    lang_dropdown.change(
        update_dropdown,
        inputs=[tts_model_state, lang_dropdown],
        outputs=[gender_dropdown, speaker_dropdown],
    )
    gender_dropdown.change(
        update_dropdown,
        inputs=[tts_model_state, lang_dropdown, gender_dropdown],
        outputs=[gender_dropdown, speaker_dropdown],
    )
    generate_subtitle_translation_checkbox.change(
        fn=get_translation_dropdown,
        inputs=[generate_subtitle_translation_checkbox],
        outputs=[sub_tr_lang_dropdown],
    )

    # Initialise model
    tts_model = gr.State(get_tts_model(device="cuda", model_name=tts_model_state.value))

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
            gr.State(None),  # temperature not used
            gr.State(None),  # penalty not used
            gr.State(None),  # split not used
            gr.State(None),  # speed not used
            gr.State(None),  # sample_rate not used
            generate_subtitle_checkbox,
            generate_subtitle_translation_checkbox,
            sub_tr_lang_dropdown,
        ],
        outputs=[
            audio_output,
            download_audio_btn,
            download_subtitle_btn,
            download_subtitle_tr_btn,
        ],
    )

    cancel_button.click(
        fn=cancel_tts,
        inputs=[session_id],
        outputs=[
            audio_output,
            download_audio_btn,
            download_subtitle_btn,
            download_subtitle_tr_btn,
        ],
    )

    return (
        setup,
        output,
    )

def build_stt_tab(session_id: gr.State,) -> Tuple[
    gr.Row,
]:
    """
    Construct the Speech‑to‑Text tab UI components.
    """
    with gr.Row() as gui_stt:
        with gr.Column() as input_stt :
            # Audio Source selection
            with gr.Column() as source_audio:
                gr.Markdown("## 🔊 Audio Source")
                audio_source = gr.State()
                with gr.Tab("🎵 Audio File"):
                    #audio_source = gr.Audio(label="Upload Audio File", type="filepath", interactive=True, sources='upload')
                    file_source_init = gr.Audio(label="Upload Audio File", type="filepath", interactive=True, sources='upload')
                with gr.Tab("🎤 Microphone"):
                    # audio_source = gr.Microphone(label="Record from mic", type="filepath", interactive=True)
                    mic_source_init = gr.Microphone(label="Record from mic", type="filepath", interactive=True)
                with gr.Tab("📺 YouTube"):
                    youtube_source = gr.Textbox(label="Youtube video URL")
                    youtube_source_btn = gr.Button("Submit")
                    embed_video = gr.HTML(visible=False)
                    audio_source = gr.Audio(label="Upload Audio File", type="filepath", visible=False, editable=True)
                    youtube_source_btn.click(fn=get_youtube, inputs=[youtube_source], outputs=[embed_video,audio_source])
            
            gr.Markdown("## ⚙️ Setup")
            gr.Markdown("Choose the models you need by selecting their tabs below.")
            with gr.Tab("Whisper Large V3"):
                gr.Markdown("This service is provided through the [ScaDS.AI LLM Service](https://llm.scads.ai/). By using it, you agree to adhere to the additional policies and guidelines established by ScaDS.AI.")
                language_dropdown = gr.Dropdown(
                    label="Select Audio Language",
                    info="If set, the transcription will be faster",
                    choices=languages,
                    value="auto-detect",
                )
            
            with gr.Row():
                translate_checkbox = gr.Checkbox(label="Translate", value=False)
                tr_lang_dropdown = get_translation_dropdown(False)

            # Subtitle options
            with gr.Row():
                generate_subtitle_checkbox = gr.Checkbox(label="Generate Subtitle", value=False)
                with gr.Column():
                    generate_subtitle_translation_checkbox = gr.Checkbox(
                        label="Generate Translated Subtitle", value=False
                    )
                    sub_tr_lang_dropdown = get_translation_dropdown(False)

            # Transcription button
            with gr.Row():
                process_btn = gr.Button("📝 Transcribe")
                cancel_btn = gr.Button("❌ Cancel")

        with gr.Column() as output_stt:
            gr.Markdown("## 📝 Result")
            # Output boxes
            transcription_textbox = gr.Textbox(
                label="Transcription",
                show_copy_button=True,
                interactive=True,
                lines=15,
                max_lines=15,
            )
            with gr.Row():
                download_transcription_btn = gr.DownloadButton(
                    "Download transcription", interactive=False, visible=False
                )
                download_subtitle_btn = gr.DownloadButton(
                    "Download subtitle", interactive=False, visible=False
                )
            translation_textbox = gr.Textbox(
                label="Translation",
                show_copy_button=True,
                visible=False,
                interactive=True,
                lines=15,
                max_lines=15,
            )
            with gr.Row():
                download_translation_btn = gr.DownloadButton(
                    "Download translation", interactive=False, visible=False
                )
                download_subtitle_tr_btn = gr.DownloadButton(
                    "Download translated subtitle", interactive=False, visible=False
                )

    file_source_init.upload(process_input_audio, inputs=file_source_init, outputs=audio_source)
    mic_source_init.stop_recording(process_input_audio, inputs=mic_source_init, outputs=audio_source)
    
    # Callback to render translation dropdowns
    translate_checkbox.change(
        fn=get_translation_dropdown,
        inputs=[translate_checkbox],
        outputs=[tr_lang_dropdown],
    )
    generate_subtitle_translation_checkbox.change(
        fn=get_translation_dropdown,
        inputs=[generate_subtitle_translation_checkbox],
        outputs=[sub_tr_lang_dropdown],
    )  

    process_btn.click(
        fn=start_stt,
        inputs=[
            session_id,
            gr.State(None), # In future selected STT model will be passed here
            audio_source,
            language_dropdown,
            translate_checkbox,
            tr_lang_dropdown,
            generate_subtitle_checkbox,
            generate_subtitle_translation_checkbox,
            sub_tr_lang_dropdown,
        ],
        outputs=[
            transcription_textbox,
            translation_textbox,
            download_transcription_btn,
            download_translation_btn,
            download_subtitle_btn,
            download_subtitle_tr_btn,
        ],
    )

    cancel_btn.click(
        fn=cancel_stt,
        inputs=[session_id],
        outputs=[
            transcription_textbox,
            translation_textbox,
            download_transcription_btn,
            download_translation_btn,
            download_subtitle_btn,
            download_subtitle_tr_btn,
        ],
    )

    # Return all components that need to be placed in the layout
    return gui_stt

def build_interface() -> gr.Blocks:
    """
    Assemble the full Gradio interface, wiring together the TTS and STT tabs.
    """
    with gr.Blocks(
        theme=gr.themes.Ocean(),
        head=prepare_header(),
        css_paths=["app/static/css/style.css"],
    ) as demo:
        # Initialise session
        session_id = gr.State("init")
        SESSION_MANAGER._init_session_dict(session_id.value)
        
        demo.load(fn=init_session, outputs=[session_id])
        
        # if session_id.value != None:
        #     session_id = gr.State("init")
        #     SESSION_MANAGER._init_session_dict(session_id.value)
        
        # Header
        header = gr.HTML(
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

        # ------------------------------------------------------------------- #
        # TTS Tab (contains XTTSV2 and Kokoro sub‑tabs)
        # ------------------------------------------------------------------- #
        with gr.Tab("Text ➡️ Speech ", elem_id="serviceType") as tts_main_tab:
            tts_model_state = gr.State(XTTSV2_MODEL)
            
            tts_input, dict_row, text_input, dictionary_table = create_gui_input()

            # Sub‑tabs
            gr.Markdown("## ⚙️ Model Setup")
            gr.Markdown("Choose the models you need by selecting their tabs below.")
            with gr.Tab("XTTSV2", elem_id="xttsv2Tab") as xttsv2_tab:
                *_, = build_xttsv2_tab(
                    session_id=session_id,
                    tts_model_state=tts_model_state,
                    dictionary_table=dictionary_table,
                    text_input=text_input
                    )
                       
            with gr.Tab("Kokoro", elem_id="kokoroTab") as kokoro_tab:
                *_, = build_kokoro_tab(
                    session_id=session_id,
                    tts_model_state=tts_model_state,
                    dictionary_table=dictionary_table,
                    text_input=text_input
                    )
            
            # Switch model state when a sub‑tab is selected
            xttsv2_tab.select(fn=xttsv2_tab_selected, outputs=tts_model_state)
            kokoro_tab.select(fn=kokoro_tab_selected, outputs=tts_model_state)

        # ------------------------------------------------------------------- #
        # STT Tab
        # ------------------------------------------------------------------- #
        with gr.Tab("Speech ➡️ Text", elem_id="serviceType") as stt_tab:
            stt = build_stt_tab(session_id=session_id)

    return demo
