"""D9 check: is this laptop ready to run the demo with no internet?

Run:  python scripts/check_offline.py
Exit code 0 = ready for the stub demo. Model files only matter for --rows real.
"""
import importlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # find groutx from the repo folder
REQUIRED = ["numpy", "scipy", "soundfile", "gradio", "groutx.ui", "groutx.simulate"]
OPTIONAL = ["torch", "transformers", "sklearn", "joblib", "pyttsx3"]
CLIPS = ["clips/calm.wav", "clips/stressed.wav"]
MODELS = ["models/xlsr", "models/heads.joblib", "models/d_calibrator.joblib"]

ok = True
print(f"Python {sys.version.split()[0]}")
for name in REQUIRED:
    try:
        importlib.import_module(name)
        print(f"  ok       {name}")
    except Exception as e:
        ok = False
        print(f"  MISSING  {name}: {e}")
for name in OPTIONAL:
    try:
        importlib.import_module(name)
        print(f"  ok       {name}")
    except Exception as e:
        print(f"  absent   {name} (optional): {e}")
for path in CLIPS:
    found = Path(path).exists()
    ok = ok and found
    print(f"  {'ok      ' if found else 'MISSING '} {path}")
for path in MODELS:
    print(f"  {'ok      ' if Path(path).exists() else 'absent  '} {path} (only for --rows real)")
for var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
    print(f"  {var} = {os.environ.get(var, '(not set)')}")
print("READY" if ok else "NOT READY")
sys.exit(0 if ok else 1)
