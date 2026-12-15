# D9: start the demo with every library told to stay offline.
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:GRADIO_ANALYTICS_ENABLED = "False"
.\.venv\Scripts\python.exe -m groutx.ui
