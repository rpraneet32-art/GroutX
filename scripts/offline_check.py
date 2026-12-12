import os
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

import gradio as gr

with gr.Blocks() as demo:
    light = gr.Textbox(label="Traffic light")
    gr.Button("Show").click(lambda: "SLOW DOWN", outputs=light)

demo.launch()