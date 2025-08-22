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

def stt_task(session_id: str, args: Dict[str, Any]) -> None:
    print(f"[{session_id}] STT synthesis started...")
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
        translate=["translate"],
        tr_languages=["tr_lang"],
        subtitle=["generate_subtitle"],
        subtitle_tr=["generate_subtitle_translation"],
        sub_tr_languages=["sub_tr_lang"]
        )
    
    SESSION_MANAGER.put(session_id,"transcription",transcription)
    SESSION_MANAGER.put(session_id,"translation",translation)
    SESSION_MANAGER.put(session_id,"transcription_path",transcription_path)
    SESSION_MANAGER.put(session_id,"translation_path",translation_path)
    SESSION_MANAGER.put(session_id,"subtitle_path",subtitle_path)
    SESSION_MANAGER.put(session_id,"subtitle_tr_path",subtitle_tr_path)

    print(f"[{session_id}] STT synthesis completed.")

def start_stt(
    session_id: gr.State,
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
        "audio": audio_path,
        "input_lang":input_lang,
        "translate":translate,
        "tr_lang":tr_lang,
        "generate_subtitle":generate_subtitle,
        "generate_subtitle_translation":generate_subtitle_translation,
        "sub_tr_lang":sub_tr_lang
    }

    null_output = (
        gr.Textbox(label="Transcription", interactive=False),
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
        print(f"{session_id}: {output}")
        if output:
            transcription = output.get("transcription")
            transcription_path = output.get("transcription_path")
            translation = output.get("translation")
            translation_path = output.get("translation_path")
            subtitle_path = output.get("subtitle_path")
            subtitle_tr_path = output.get("subtitle_tr_path")

            visible_trs = transcription is not None
            visible_trl = translation is not None
            visible_sub = subtitle_path is not None
            visible_sub_tr = subtitle_tr_path is not None

            yield (
                gr.Textbox(
                    label="Transcription",
                    value=transcription,
                    interactive=visible_trs,
                    visible=visible_trs,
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

def cancel_stt(session_id: str) -> Generator[None, None, None]:
    p = processes.get(session_id)
    if p and p.is_alive():
        print(f"[{session_id}] Terminating process {p}")
        p.kill()
    yield (
        gr.Textbox(label="Transcription", interactive=False),
        gr.Textbox(label="Translation", visible=False,interactive=False),
        gr.DownloadButton("Download transcription",interactive=False,visible=False,),
        gr.DownloadButton("Download translation",interactive=False,visible=False,),
        gr.DownloadButton("Download subtitle",interactive=False,visible=False,),
        gr.DownloadButton("Download translated subtitle",interactive=False,visible=False,),
    )

# Transcription function
def get_transcription(
    audio,
    input_lang,
    translate,
    tr_lang,
    generate_subtitle,
    generate_subtitle_translation,
    sub_tr_lang,
):
    (
        transcription,
        translation,
        transcription_path,
        translation_path,
        subtitle_path,
        subtitle_tr_path,
    ) = whisper_transcription(
        audio,
        input_lang,
        translate,
        tr_lang,
        generate_subtitle,
        generate_subtitle_translation,
        sub_tr_lang,
    )
    visible_tr = translation is not None
    visible_sub = subtitle_path is not None
    visible_sub_tr = subtitle_tr_path is not None

    return (
        gr.Textbox(label="Transcription", value=transcription, interactive=True, lines=15, max_lines=15,),
        gr.Textbox(label="Translation",value=translation,visible=visible_tr,interactive=True,lines=15,max_lines=15,),
        gr.DownloadButton("Download transcription",value=transcription_path,interactive=True,visible=True,),
        gr.DownloadButton("Download translation",value=translation_path,interactive=visible_tr,visible=visible_tr,),
        gr.DownloadButton("Download subtitle",value=subtitle_path,interactive=visible_sub,visible=visible_sub,),
        gr.DownloadButton("Download translated subtitle",value=subtitle_tr_path,interactive=visible_sub_tr,visible=visible_sub_tr,),
    )
