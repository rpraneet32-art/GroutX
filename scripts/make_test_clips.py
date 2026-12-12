"""Placeholder clips for E2/E3 until C provides real consented ones. Do not commit."""
import numpy as np
import soundfile as sf

for name in ("calm", "stressed"):
    sf.write(f"clips/{name}.wav", np.zeros(180 * 8000, dtype=np.float32), 8000)
    print(f"wrote clips/{name}.wav (180 s of silence)")