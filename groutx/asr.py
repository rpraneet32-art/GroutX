"""Speech to text, for the audit log and the text baseline only (C7).

A transcript never becomes a column of the row. The row stays at eight
columns (``groutx.schema``). Text is used in two places only:

    the audit log  what the borrower said, beside the row numbers
    the baseline   a text-only model, to show that the words alone do not
                   carry the emotion on fixed-sentence data

    python -m groutx.asr clip.wav              # one JSON line: text and language
    python -m groutx.asr clip.wav --offline    # same, with the network off
    python -m groutx.asr --wer pairs.csv       # WER per language

The first run needs internet: the ``small`` weights download into
``models/whisper/``. That folder is ignored by Git. After the download the
same call runs with no network, which is what the demo needs.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import jiwer
import numpy as np

from groutx import audio

# --- The numbers the project fixed ---------------------------------------

MODEL_SIZE: str = "small"  # reads English and Hindi
DEVICE: str = "cpu"  # there is no GPU
COMPUTE_TYPE: str = "int8"  # fastest on CPU, small memory
ROOT: Path = Path(__file__).resolve().parent.parent
MODEL_DIR: Path = ROOT / "models" / "whisper"  # ignored by Git
ASR_RATE: int = 16_000  # Whisper reads 16 kHz; the ingest 8 kHz is then upsampled
WER_COLUMNS: tuple[str, ...] = ("language", "reference", "hypothesis")


# --- 1. text clean-up -----------------------------------------------------


def normalise(text: str) -> str:
    """Lower case, drop punctuation and symbols, collapse spaces.

    A WER that counts a comma as an error says nothing about the model. Hindi
    keeps its vowel signs, which are combining marks and not letters, so the
    test is the Unicode category: letters, marks and digits stay, the rest
    becomes a space.
    """
    chars: list[str] = []
    for char in str(text).lower():
        category = unicodedata.category(char)
        chars.append(char if category[0] in ("L", "M", "N") else " ")
    return re.sub(r"\s+", " ", "".join(chars)).strip()


# --- 2. word error rate ---------------------------------------------------


def wer(reference: str, hypothesis: str) -> float:
    """Word error rate for one clip, between 0 and 1. 0 means a perfect match.

    An empty reference has no words to be wrong about: the score is 0 when the
    transcript is also empty, and 1 when the model invented words.
    """
    ref = normalise(reference)
    hyp = normalise(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return float(jiwer.wer(ref, hyp))


def wer_by_language(pairs: list[tuple[str, str, str]]) -> dict[str, dict[str, float]]:
    """WER per language, over all clips of that language joined together.

    ``pairs`` holds ``(language, reference, hypothesis)``. One number per
    language is what the report promises, and it is less noisy than a mean of
    per-clip scores.
    """
    grouped: dict[str, tuple[list[str], list[str]]] = {}
    for language, reference, hypothesis in pairs:
        refs, hyps = grouped.setdefault(str(language), ([], []))
        refs.append(normalise(reference))
        hyps.append(normalise(hypothesis))

    out: dict[str, dict[str, float]] = {}
    for language, (refs, hyps) in sorted(grouped.items()):
        ref_text = " ".join(r for r in refs if r)
        hyp_text = " ".join(h for h in hyps if h)
        if not ref_text:
            score = 0.0 if not hyp_text else 1.0
        else:
            score = float(jiwer.wer(ref_text, hyp_text))
        out[language] = {"wer": round(score, 4), "clips": float(len(refs))}
    return out


def read_pairs(path: str | Path) -> list[tuple[str, str, str]]:
    """Read a CSV with the header ``language,reference,hypothesis``."""
    rows: list[tuple[str, str, str]] = []
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = [c for c in WER_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: missing column(s) {', '.join(missing)}")
        for row in reader:
            rows.append((row["language"], row["reference"], row["hypothesis"]))
    return rows


# --- 3. the model ---------------------------------------------------------


@dataclass(frozen=True)
class Transcript:
    """What one clip says. Text is for the log only, never for the row."""

    path: str
    text: str
    language: str
    language_probability: float
    end_s: float
    n_segments: int

    def as_dict(self) -> dict[str, object]:
        return {
            "path": self.path,
            "text": self.text,
            "language": self.language,
            "language_probability": round(self.language_probability, 3),
            "end_s": round(self.end_s, 3),
            "n_segments": self.n_segments,
        }


def load_audio(path: str | Path, sr: int = ASR_RATE) -> np.ndarray:
    """Read a clip as 16 kHz mono float32, the array Whisper wants.

    The model gets samples, not a file name. That skips the model library's own
    file decoder, which asks a newer ``av`` for an argument that ``av`` 19 no
    longer takes. It also means a clip needs no temporary copy.
    """
    x, sr_in = audio.read_mono(str(path))
    x = audio.resample(x, sr_in, sr)
    return np.ascontiguousarray(x, dtype=np.float32)


def load_model(
    size: str = MODEL_SIZE,
    model_dir: Path = MODEL_DIR,
    offline: bool = False,
):
    """Load the Whisper model on CPU. The weights go into ``model_dir``.

    Import is inside the function so that the rest of the module, and the
    tests, work without the package installed.
    """
    from faster_whisper import WhisperModel

    Path(model_dir).mkdir(parents=True, exist_ok=True)
    return WhisperModel(
        size,
        device=DEVICE,
        compute_type=COMPUTE_TYPE,
        download_root=str(model_dir),
        local_files_only=offline,
    )


def transcribe(path: str | Path, model=None, language: str | None = None) -> Transcript:
    """Turn one clip into text. Pass ``model`` to reuse a loaded model.

    ``language=None`` lets the model detect the language, which is what the
    per-language WER needs. Pass ``language="hi"`` to force Hindi.
    """
    model = model if model is not None else load_model()
    samples = load_audio(path)
    segments, info = model.transcribe(samples, language=language, vad_filter=False)
    parts: list[str] = []
    end_s = 0.0
    for segment in segments:
        parts.append(segment.text.strip())
        end_s = max(end_s, float(getattr(segment, "end", 0.0)))
    text = " ".join(p for p in parts if p).strip()
    return Transcript(
        path=str(path),
        text=text,
        language=str(getattr(info, "language", "")),
        language_probability=float(getattr(info, "language_probability", 0.0)),
        end_s=end_s,
        n_segments=len(parts),
    )


# --- 4. command line ------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m groutx.asr")
    parser.add_argument("clip", nargs="?", help="a wav file to transcribe")
    parser.add_argument("--wer", metavar="PAIRS.csv", help="print WER per language")
    parser.add_argument("--language", default=None, help="force a language, e.g. hi")
    parser.add_argument("--offline", action="store_true", help="use the local copy only")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    if args.wer:
        scores = wer_by_language(read_pairs(args.wer))
        for language, value in scores.items():
            print(json.dumps({"language": language, **value}))
        return 0

    if not args.clip:
        parser.print_usage(sys.stderr)
        return 2

    model = load_model(offline=args.offline)
    print(json.dumps(transcribe(args.clip, model=model, language=args.language).as_dict()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
