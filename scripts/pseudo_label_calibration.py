"""Write the required pseudo-labels for calibration or final-test segments.

Arousal and valence come from a separate pretrained model,
audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim, run on each segment's
audio (outputs 0..1, mapped to -1..1). State comes from the C4 segment words
and distress flags via a fixed mapping. These are not human gold ratings;
report/threats.md says so.

    python scripts/pseudo_label_calibration.py
    python scripts/pseudo_label_calibration.py --split final_test
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch import nn
from transformers import Wav2Vec2Model, Wav2Vec2PreTrainedModel, Wav2Vec2Processor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from groutx.roleplay import PROMISE  # noqa: E402

MODEL_ID = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"
TEMPLATE = ROOT / "data" / "labels" / "calibration.template.csv"
FINAL_TEST_SPLIT = ROOT / "data" / "splits" / "final_test.csv"
FINAL_TEST_OUT = ROOT / "data" / "labels" / "final_test.csv"
SEGMENTS = ROOT / "data" / "labels" / "roleplay_segments.csv"
AUDIO = ROOT / "data" / "raw"
COLUMNS = ("path", "t", "arousal", "valence", "state", "speaker")
SR = 16_000


class RegressionHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.final_dropout)
        self.out_proj = nn.Linear(config.hidden_size, config.num_labels)

    def forward(self, x):
        x = torch.tanh(self.dense(self.dropout(x)))
        return self.out_proj(self.dropout(x))


class EmotionModel(Wav2Vec2PreTrainedModel):
    """Model-card architecture: mean-pooled wav2vec2 -> (arousal, dominance, valence)."""

    def __init__(self, config):
        super().__init__(config)
        self.wav2vec2 = Wav2Vec2Model(config)
        self.classifier = RegressionHead(config)
        self.post_init()

    def forward(self, input_values):
        hidden = self.wav2vec2(input_values)[0].mean(dim=1)
        return self.classifier(hidden)


def segment_state(script: str, index: int, word: str, distress: int, speaker: str) -> int:
    """0 distressed, 1 resigned, 2 anxious, 3 cooperative, 4 neutral."""
    if script in ("relative", "bad"):
        return 4
    if word == "distress":
        # The last segment of a distress clip is the defeated end.
        return 1 if script == "distress" and index == 2 else 0
    if word == "rising":
        return 0 if index == 2 and distress else 2
    if word == "promise":
        return 3 if PROMISE.get(speaker) == "sincere" and not distress else 2
    if word == "calm":
        return 2 if distress else 4
    return 4  # angry


def _read_segments() -> dict[str, list[dict]]:
    segments: dict[str, list[dict]] = {}
    with SEGMENTS.open(newline="", encoding="utf-8") as handle:
        for seg in csv.DictReader(handle):
            segments.setdefault(seg["file"], []).append(seg)
    for items in segments.values():
        items.sort(key=lambda seg: float(seg["start_s"]))
    return segments


def _calibration_targets(segments: dict[str, list[dict]]) -> list[dict]:
    with TEMPLATE.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 96:
        raise SystemExit(f"expected 96 template rows, found {len(rows)}")
    targets = []
    for row in rows:
        name = Path(row["path"]).name
        t = float(row["t"])
        matches = [i for i, seg in enumerate(segments[name])
                   if float(seg["start_s"]) <= t < float(seg["end_s"])]
        if len(matches) != 1:
            raise SystemExit(f"t={t} does not pick one segment in {name}")
        targets.append({
            "path": row["path"],
            "t": row["t"],
            "speaker": row["speaker"],
            "name": name,
            "index": matches[0],
            "seg": segments[name][matches[0]],
        })
    return targets


def _final_test_targets(segments: dict[str, list[dict]]) -> list[dict]:
    with FINAL_TEST_SPLIT.open(newline="", encoding="utf-8") as handle:
        split = list(csv.DictReader(handle))
    if len(split) != 30:
        raise SystemExit(f"expected 30 final-test clips, found {len(split)}")
    targets = []
    for row in split:
        if row["pile"].strip() != "final_test":
            raise SystemExit(f"{row['file_name']}: row is outside final_test")
        name = row["file_name"].strip()
        clip_segments = segments.get(name)
        if not clip_segments or len(clip_segments) != 3:
            raise SystemExit(f"{name}: expected three segments")
        for index, seg in enumerate(clip_segments):
            start, end = float(seg["start_s"]), float(seg["end_s"])
            t = round((start + end) / 2)
            if not start <= t < end:
                raise SystemExit(f"{name} segment {index}: midpoint {t} is outside the segment")
            targets.append({
                "path": f"roleplay/{name}",
                "t": str(t),
                "speaker": row["speaker_id"].strip(),
                "name": name,
                "index": index,
                "seg": seg,
            })
    return targets


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python scripts/pseudo_label_calibration.py")
    parser.add_argument("--split", choices=("calibration", "final_test"), default="calibration")
    args = parser.parse_args(argv)
    segments = _read_segments()
    if args.split == "final_test":
        targets = _final_test_targets(segments)
        output = FINAL_TEST_OUT
    else:
        targets = _calibration_targets(segments)
        output = TEMPLATE

    processor = Wav2Vec2Processor.from_pretrained(MODEL_ID)
    model = EmotionModel.from_pretrained(MODEL_ID).eval()

    out = []
    for row in targets:
        name = row["name"]
        index = row["index"]
        seg = row["seg"]
        signal, sr = sf.read(str(AUDIO / row["path"]), dtype="float32", always_2d=True)
        if sr != SR:
            raise SystemExit(f"{name}: expected {SR} Hz, got {sr}")
        signal = signal.mean(axis=1)
        piece = signal[int(float(seg["start_s"]) * SR): int(float(seg["end_s"]) * SR)]
        inputs = processor(piece, sampling_rate=SR, return_tensors="pt").input_values
        with torch.no_grad():
            arousal01, _dominance, valence01 = model(inputs)[0].tolist()

        script = name.split("_")[3]
        state = segment_state(script, index, seg["state"], int(seg["distress"]), row["speaker"])
        out.append({
            "path": row["path"],
            "t": row["t"],
            "arousal": round(float(np.clip(2 * arousal01 - 1, -1.0, 1.0)), 4),
            "valence": round(float(np.clip(2 * valence01 - 1, -1.0, 1.0)), 4),
            "state": state,
            "speaker": row["speaker"],
        })
        print(f"{name} seg{index} {seg['state']}/{seg['distress']} -> "
              f"a={out[-1]['arousal']:+.3f} v={out[-1]['valence']:+.3f} s={state}", flush=True)

    counts = Counter(r["state"] for r in out)
    if set(counts) != set(range(5)):
        raise SystemExit(f"not all five states present: {dict(counts)}")
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(out)
    print(f"wrote {len(out)} rows to {output}; states {dict(sorted(counts.items()))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
