from app.interface import build_interface
from fastapi import FastAPI, Request
import os
from app.logger import logger

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["DISABLE_TELEMETRY"] = "1"
os.environ["DO_NOT_TRACK"] = "1"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import gradio as gr

demo = build_interface()

app = FastAPI()


@app.middleware("http")
async def log_ip(request: Request, call_next):
    client_ip = request.client.host
    logger.info(f"Client IP - {client_ip}")
    response = await call_next(request)
    return response


app = gr.mount_gradio_app(app, demo, path="")

if __name__ == "__main__":
    demo.queue().launch(server_name="0.0.0.0", server_port=7860, allowed_paths=["."])
