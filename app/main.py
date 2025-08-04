from app.interface import build_interface
from fastapi import FastAPI
import gradio as gr
demo = build_interface()

app = FastAPI()
app = gr.mount_gradio_app(app, demo, path="")

if __name__ == "__main__":
    demo.queue().launch(server_name="0.0.0.0", server_port=7860, share=False, allowed_paths=["."])