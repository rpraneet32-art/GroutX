"""Speech to text, for the audit log and the text baseline only (C7).

A transcript never becomes a column of the row. The row stays at eight
columns (``groutx.schema``). Text is used in two places only:

    the audit log  what the borrower said, beside the row numbers
    the baseline   a text-only model, to show that the words alone do not
                   carry the emotion on fixed-sentence data

    python -m groutx.asr clip.wav --language en   # one JSON line: the text
    python -m groutx.asr clip.wav --offline       # same, with the network off
    python -m groutx.asr --batch --language hi    # every Hindi role-play clip
    python -m groutx.asr --wer                    # word error rate per language

A batch run writes ``data/asr/<language>_transcripts.csv`` with the columns
``file_name, transcript, language``. ``--wer`` joins those sheets to
``data/asr/reference.csv``, which holds the true borrower lines from the
recording scripts, and writes ``data/asr/wer.json``. C12 reads that file.

The model is the open-source OpenAI Whisper, ``small``, on the CPU. It is the
same model that reads English and Hindi well enough for an audit line. The
scores come from the audio, the video and the two heads. No module that makes a
decision imports this one, and ``tests/test_asr.py`` checks that.

The first run needs internet: ``small.pt`` downloads into ``models/whisper/``,
which is ignored by Git. After the download the same call runs with
``--offline``, which is what the demo needs.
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
ROOT: Path = Path(__file__).resolve().parent.parent
MODEL_DIR: Path = ROOT / "models" / "whisper"  # ignored by Git
ASR_RATE: int = 16_000  # Whisper reads 16 kHz; the ingest 8 kHz is upsampled
ASR_DIR: Path = ROOT / "data" / "asr"  # the transcript sheets and the WER
ROLEPLAY: Path = ROOT / "data" / "raw" / "roleplay"  # the 62 role-play clips
LANGUAGES: tuple[str, ...] = ("en", "hi")

# RAVDESS has two fixed sentences. The fifth field in the file stem decides which.
# 03-01-02-01-01-01-01.wav → parts[4] = "01" → kids are talking by the door.
RAVDESS_STATEMENTS: dict[str, str] = {
    "01": "kids are talking by the door",
    "02": "dogs are sitting by the door",
}

# The sheet is the audit log and nothing else, so it holds no score.
TRANSCRIPT_COLUMNS: tuple[str, ...] = ("file_name", "transcript", "language")

# The true words of each clip, typed from the recording scripts.
REFERENCE_COLUMNS: tuple[str, ...] = ("file_name", "reference_text", "language")

# The numbers C12 puts in a table. One row per language.
WER_COLUMNS: tuple[str, ...] = ("language", "wer", "wer_percent", "clips", "missing")


# --- 1. text clean-up -----------------------------------------------------

# A number that is written as a word and a number that is written as digits are
# the same word to a listener. The normaliser spells the digits out, so a WER
# does not count "8500" against "eight thousand five hundred".
_EN = None
_HI = None


def _english_normaliser():
    global _EN
    if _EN is None:
        from whisper_normalizer.english import EnglishTextNormalizer

        _EN = EnglishTextNormalizer()
    return _EN


def _hindi_normaliser():
    global _HI
    if _HI is None:
        from whisper_normalizer.indic import HindiNormalizer

        _HI = HindiNormalizer()
    return _HI


def strip_marks(text: str) -> str:
    """Drop punctuation and symbols, keep letters, marks and digits.

    Hindi vowel signs are combining marks, not letters, so the test is the
    Unicode category. A comma or a question mark says nothing about the model.
    """
    chars: list[str] = []
    for char in str(text):
        category = unicodedata.category(char)
        chars.append(char if category[0] in ("L", "M", "N") else " ")
    return re.sub(r"\s+", " ", "".join(chars)).strip()


def normalise(text: str, language: str = "en") -> str:
    """Lower case, spell numbers out, drop punctuation, collapse spaces.

    English goes through ``whisper_normalizer``: it lower cases, removes
    punctuation, and writes "8,500" as words, so the WER compares the words a
    person would write. Hindi goes through the Hindi normaliser, which also
    writes a digit in Devanagari words.
    """
    if not str(text).strip():
        return ""
    if str(language).lower() == "hi":
        return strip_marks(_hindi_normaliser()(str(text)).lower())
    return strip_marks(_english_normaliser()(str(text)).lower())


# --- 2. word error rate ---------------------------------------------------

def wer(reference: str, hypothesis: str, language: str = "en") -> float:
    """Word error rate for one clip, between 0 and 1. 0 means a perfect match.

    An empty reference has no words to be wrong about: the score is 0 when the
    transcript is also empty, and 1 when the model invented words.
    """
    ref = normalise(reference, language)
    hyp = normalise(hypothesis, language)
    if not ref:
        return 0.0 if not hyp else 1.0
    return float(jiwer.wer(ref, hyp))


def wer_by_language(pairs: list[tuple[str, str, str]]) -> dict[str, dict[str, float]]:
    """WER per language, over all clips of that language joined together.

    ``pairs`` holds ``(language, reference, hypothesis)``. One number per
    language is what the report promises, and it is less noisy than a mean of
    per-clip scores.
    """
    grouped: dict[str, list[tuple[str, str]]] = {}
    for language, reference, hypothesis in pairs:
        grouped.setdefault(str(language), []).append((reference, hypothesis))

    out: dict[str, dict[str, float]] = {}
    for language, rows in sorted(grouped.items()):
        ref_text = " ".join(normalise(r, language) for r, _ in rows if normalise(r, language))
        hyp_text = " ".join(normalise(h, language) for _, h in rows if normalise(h, language))
        if not ref_text:
            score = 0.0 if not hyp_text else 1.0
        else:
            score = float(jiwer.wer(ref_text, hyp_text))
        out[language] = {
            "wer": round(score, 4),
            "wer_percent": round(100.0 * score, 2),
            "clips": float(len(rows)),
            "missing": float(sum(1 for r, h in rows if normalise(r, language) and not normalise(h, language))),
        }
    return out


def read_sheet(path: str | Path, columns: tuple[str, ...]) -> list[dict[str, str]]:
    """Read one CSV and check that it carries the columns this module wants."""
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = [name for name in columns if name not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: missing column(s) {', '.join(missing)}")
        return [dict(row) for row in reader]


def pairs_from(
    reference: list[dict[str, str]], transcripts: list[dict[str, str]]
) -> list[tuple[str, str, str]]:
    """Join the true lines to the sheets, one pair for each reference row.

    A clip with no transcript row gives an empty hypothesis, so a clip the batch
    missed shows up as errors and not as a smaller average.
    """
    heard = {row["file_name"]: row.get("transcript", "") for row in transcripts}
    pairs: list[tuple[str, str, str]] = []
    for row in reference:
        language = row.get("language") or "en"
        pairs.append((language, row.get("reference_text", ""), heard.get(row["file_name"], "")))
    return pairs


def wer_report(
    reference_path: str | Path | None = None,
    folder: str | Path | None = None,
) -> dict[str, dict[str, float]]:
    """Read the reference and the sheets, and score each language."""
    folder = ASR_DIR if folder is None else folder
    reference = read_sheet(reference_path or Path(folder) / "reference.csv", REFERENCE_COLUMNS)
    rows: list[dict[str, str]] = []
    for language in LANGUAGES:
        path = Path(folder) / f"{language}_transcripts.csv"
        if path.exists():
            rows.extend(read_sheet(path, TRANSCRIPT_COLUMNS))
    return wer_by_language(pairs_from(reference, rows))


def write_wer(scores: dict[str, dict[str, float]], path: str | Path) -> Path:
    """Write the WER rows as JSON, so C12 reads numbers and not a table."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": f"openai-whisper {MODEL_SIZE}",
        "normaliser": "whisper_normalizer (en, hi)",
        "metric": "jiwer.wer over the joined clips of one language",
        "languages": scores,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def markdown_rows(scores: dict[str, dict[str, float]]) -> list[str]:
    """One markdown table row per language, for ``report/results.md``."""
    return [
        f"| {language.upper()} | {value['wer']:.4f} | {value['wer_percent']:.2f} % | {int(value['clips'])} |"
        for language, value in sorted(scores.items())
    ]


# --- 3. the model ---------------------------------------------------------


@dataclass(frozen=True)
class Transcript:
    """What one clip says. Text is for the log only, never for the row."""

    path: str
    text: str
    language: str

    def as_dict(self) -> dict[str, object]:
        return {"file_name": Path(self.path).name, "transcript": self.text, "language": self.language}


def load_audio(path: str | Path, sr: int = ASR_RATE) -> np.ndarray:
    """Read a clip as 16 kHz mono float32, the array Whisper wants.

    The model gets samples, not a file name, so the call does not need the
    ``ffmpeg`` program and a clip needs no temporary copy.
    """
    x, sr_in = audio.read_mono(str(path))
    x = audio.resample(x, sr_in, sr)
    return np.ascontiguousarray(x, dtype=np.float32)


def load_model(size: str = MODEL_SIZE, model_dir: Path | None = None, offline: bool = False):
    """Load the open-source Whisper model on the CPU. The weights go to ``model_dir``.

    Import is inside the function so that the rest of the module, and the
    tests, work without the package installed. ``offline`` refuses a download,
    which is what the venue needs.
    """
    import whisper

    root = Path(MODEL_DIR if model_dir is None else model_dir)
    if offline:
        filename = Path(whisper._MODELS[size]).name if size in whisper._MODELS else f"{size}.pt"
        local_file = Path(size) if Path(size).is_file() else root / filename
        if not local_file.is_file():
            raise FileNotFoundError(
                f"offline whisper model missing: {local_file} "
                f"(run once online to download {size}.pt into {root})"
            )
    root.mkdir(parents=True, exist_ok=True)
    return whisper.load_model(size, device=DEVICE, download_root=str(root))


def transcribe(audio_path: str | Path, language: str = "en", model=None) -> Transcript:
    """Turn one clip into text. Pass ``model`` to reuse a loaded model.

    ``language`` is ``en`` or ``hi``. We always say which language it is: the
    role-play names already hold it, and a wrong guess on a short clip would
    show up as a wrong transcript, not as a wrong number.
    """
    model = model if model is not None else load_model()
    samples = load_audio(audio_path)
    result = model.transcribe(samples, language=language, fp16=False, verbose=None)
    text = " ".join(str(result.get("text", "")).split())
    return Transcript(path=str(audio_path), text=text, language=str(result.get("language", language)))


# --- 4. the transcript sheets ---------------------------------------------


# A folder default must be None, never ASR_DIR. Python binds a default when the
# module loads, so a test that patches ASR_DIR could not reach it and would
# write the real sheets. These functions read ASR_DIR at call time instead.


def transcript_path(language: str, folder: str | Path | None = None) -> Path:
    """Where the role-play transcript sheet of one language goes."""
    folder = ASR_DIR if folder is None else folder
    return Path(folder) / f"{language}_transcripts.csv"


def ravdess_transcript_path(folder: str | Path | None = None) -> Path:
    """Where the RAVDESS English transcript sheet goes (separate from role-play)."""
    folder = ASR_DIR if folder is None else folder
    return Path(folder) / "ravdess_en_transcripts.csv"


def reference_path(folder: str | Path | None = None) -> Path:
    """Where the true borrower lines live."""
    folder = ASR_DIR if folder is None else folder
    return Path(folder) / "reference.csv"


def clips_for(language: str, folder: str | Path | None = None) -> list[Path]:
    """The role-play clips of one language, in file name order.

    The language sits in the name, as ``rp_s04_hi_calm_1.wav``, so the sheet
    cannot pick up a clip of the other language.
    """
    folder = ROLEPLAY if folder is None else folder
    return sorted(path for path in Path(folder).glob("*.wav") if f"_{language}_" in path.name)


def write_transcripts(rows: list[dict[str, object]], path: str | Path) -> Path:
    """Write one transcript sheet, with no extra text and no extra column."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(TRANSCRIPT_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)
    return path


def transcribe_clips(
    clips: list[Path],
    language: str,
    model,
    out: str | Path | None = None,
) -> dict[str, object]:
    """Transcribe every clip of one language and report what came back.

    The text goes to a sheet, never to a row. ``empty`` counts the clips where
    the model heard no word: a silent or broken clip shows up here and not in a
    score.
    """
    rows: list[dict[str, object]] = []
    total = len(clips)
    for number, path in enumerate(clips, start=1):
        heard = transcribe(path, language=language, model=model)
        rows.append({"file_name": Path(path).name, "transcript": heard.text, "language": language})
        # A batch runs for many minutes. One line per clip shows in the log
        # that it moves, and where it is when something stops.
        print(f"[{number}/{total}] {Path(path).name}", file=sys.stderr, flush=True)
    report: dict[str, object] = {
        "language": language,
        "clips": len(rows),
        "empty": sum(1 for row in rows if not row["transcript"]),
    }
    if out is not None:
        report["out"] = str(write_transcripts(rows, out))
    return report


# --- 5. RAVDESS WER -------------------------------------------------------


def ravdess_reference_text(stem: str) -> str:
    """Reference sentence for one RAVDESS clip, read from the file stem.

    RAVDESS stems are seven hyphen-separated fields (e.g. 03-01-02-01-01-01-01).
    The fifth field (index 4) is the statement: '01' → 'kids are talking by
    the door', '02' → 'dogs are sitting by the door'. Returns '' for any name
    that does not fit the pattern.
    """
    parts = str(stem).split("-")
    if len(parts) != 7:
        return ""
    return RAVDESS_STATEMENTS.get(parts[4], "")


def ravdess_wer(
    folder: str | Path,
    n_per_actor: int = 5,
    model=None,
    out: str | Path | None = None,
) -> dict[str, dict[str, float]]:
    """Transcribe n_per_actor RAVDESS clips per actor and return English WER.

    Each actor directory is ``Actor_01`` to ``Actor_24``. The reference text
    comes from the file name alone, so no typed reference sheet is needed.
    Pass ``out`` to also write a transcript CSV beside the WER result.
    """
    if model is None:
        model = load_model()
    pairs: list[tuple[str, str, str]] = []
    rows: list[dict[str, object]] = []
    actor_dirs = sorted(Path(folder).glob("Actor_*"))
    total = sum(
        min(n_per_actor, len(list(d.glob("*.wav")))) for d in actor_dirs
    )
    done = 0
    for actor_dir in actor_dirs:
        clips = sorted(actor_dir.glob("*.wav"))[:n_per_actor]
        for clip in clips:
            ref = ravdess_reference_text(clip.stem)
            if not ref:
                continue
            heard = transcribe(clip, language="en", model=model)
            pairs.append(("en", ref, heard.text))
            rows.append({"file_name": clip.name, "transcript": heard.text, "language": "en"})
            done += 1
            print(f"[{done}/{total}] {clip.name}", file=sys.stderr, flush=True)
    if out is not None:
        write_transcripts(rows, out)
    return wer_by_language(pairs)


# --- 6. command line ------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m groutx.asr")
    parser.add_argument("clip", nargs="?", help="a wav file to transcribe")
    parser.add_argument("--language", default="en", choices=LANGUAGES, help="the language of the clip")
    parser.add_argument("--offline", action="store_true", help="use the local copy only")
    parser.add_argument("--batch", action="store_true", help="every role-play clip of --language")
    parser.add_argument("--folder", default=str(ROLEPLAY), help="the clips for --batch")
    parser.add_argument("--out", help="the sheet for --batch; default data/asr/<language>_transcripts.csv")
    parser.add_argument("--wer", action="store_true", help="score the sheets against reference.csv")
    parser.add_argument("--template", action="store_true", help="write reference.csv with empty true lines")
    parser.add_argument("--ravdess", metavar="FOLDER", help="RAVDESS folder; compute English WER from file names and write wer.json")
    parser.add_argument("--ravdess-n", type=int, default=5, metavar="N", help="RAVDESS clips per actor (default 5)")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    if args.template:
        out_path = reference_path()
        rows = [
            {"file_name": clip.name, "reference_text": "", "language": language}
            for language in LANGUAGES
            for clip in clips_for(language)
        ]
        with open(out_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(REFERENCE_COLUMNS))
            writer.writeheader()
            writer.writerows(rows)
        print(json.dumps({"out": str(out_path), "rows": len(rows)}))
        return 0

    if args.ravdess:
        model = load_model(offline=args.offline)
        out = args.out or ravdess_transcript_path()
        scores = ravdess_wer(args.ravdess, n_per_actor=args.ravdess_n, model=model, out=out)
        print(json.dumps(scores, ensure_ascii=False))
        for line in markdown_rows(scores):
            print(line)
        if scores:
            print(json.dumps({"out": str(write_wer(scores, ASR_DIR / "wer.json"))}))
        return 0

    if args.wer:
        scores = wer_report(folder=ASR_DIR)
        print(json.dumps(scores, ensure_ascii=False))
        for line in markdown_rows(scores):
            print(line)
        if scores:
            print(json.dumps({"out": str(write_wer(scores, ASR_DIR / "wer.json"))}))
        return 0

    if args.batch:
        model = load_model(offline=args.offline)
        out = args.out or transcript_path(args.language)
        print(json.dumps(transcribe_clips(clips_for(args.language, args.folder), args.language, model, out)))
        return 0

    if not args.clip:
        parser.print_usage(sys.stderr)
        return 2

    model = load_model(offline=args.offline)
    print(json.dumps(transcribe(args.clip, language=args.language, model=model).as_dict(), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
