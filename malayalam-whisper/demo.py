import gradio as gr
import torch
from transformers import pipeline

device = 0 if torch.cuda.is_available() else -1
models = [pipeline("automatic-speech-recognition", model=m, device=device)
          for m in ("openai/whisper-small", "whisper-small-ml")]


def run(path):
    if not path:
        return "", ""
    kwargs = {"language": "malayalam", "task": "transcribe"}
    return tuple(m(path, generate_kwargs=kwargs)["text"] for m in models)


gr.Interface(run, gr.Audio(sources=["microphone", "upload"], type="filepath"),
             [gr.Textbox(label="Whisper-small"), gr.Textbox(label="Fine-tuned")],
             title="Malayalam speech to text").launch(share=True)
