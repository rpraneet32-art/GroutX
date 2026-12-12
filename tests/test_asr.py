"""Tests for groutx.asr (C7). No model, no network, no audio.

The transcriber is passed in, so a fake model answers in microseconds. The word
error rate runs on fixed strings, so the expected number is exact.
"""

from __future__ import annotations

import csv
import json

import numpy as np
import pytest
import soundfile as sf

from groutx import asr


# --- text clean-up --------------------------------------------------------


def test_normalise_drops_punctuation_and_case():
    assert asr.normalise("I can't pay, not today.") == "i can t pay not today"
    assert asr.normalise("  two   spaces ") == "two spaces"


def test_normalise_keeps_hindi_letters():
    assert asr.normalise("मैं भर नहीं सकता") == "मैं भर नहीं सकता"


# --- word error rate ------------------------------------------------------


def test_perfect_transcript_scores_zero():
    assert asr.wer("I will pay tomorrow", "I will pay tomorrow") == 0.0


def test_case_and_punctuation_do_not_count():
    assert asr.wer("I will pay.", "i will pay") == 0.0


def test_one_wrong_word_in_three():
    assert asr.wer("I will pay", "I will play") == pytest.approx(1 / 3)


def test_empty_reference_with_empty_transcript_scores_zero():
    assert asr.wer("", "") == 0.0


def test_empty_reference_with_invented_words_scores_one():
    assert asr.wer("", "something") == 1.0


def test_wer_by_language_gives_one_number_per_language():
    pairs = [
        ("en", "I will pay", "I will pay"),
        ("en", "I cannot pay", "I cannot play"),
        ("hi", "मैं भर दूंगा", "मैं भर दूंगा"),
    ]
    scores = asr.wer_by_language(pairs)
    assert set(scores) == {"en", "hi"}
    assert scores["en"]["clips"] == 2
    assert scores["en"]["wer"] > 0.0
    assert scores["hi"]["wer"] == 0.0


def test_read_pairs_needs_all_three_columns(tmp_path):
    path = tmp_path / "pairs.csv"
    path.write_text("language,reference\nen,hello\n", encoding="utf-8")
    with pytest.raises(ValueError, match="hypothesis"):
        asr.read_pairs(path)


def test_read_pairs_returns_rows(tmp_path):
    path = tmp_path / "pairs.csv"
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(asr.WER_COLUMNS)
        writer.writerow(["en", "I will pay", "I will pay"])
    assert asr.read_pairs(path) == [("en", "I will pay", "I will pay")]


# --- transcription, with a fake model ------------------------------------


class _Segment:
    def __init__(self, text: str, end: float) -> None:
        self.text = text
        self.end = end


class _Info:
    language = "en"
    language_probability = 0.97


class _FakeModel:
    def __init__(self, segments):
        self._segments = segments
        self.calls: list[tuple[object, str | None, bool]] = []

    def transcribe(self, source, language=None, vad_filter=False):
        self.calls.append((source, language, vad_filter))
        return iter(self._segments), _Info()


def _write_tone(path, seconds: float = 2.0, sr: int = 8_000):
    t = np.arange(int(sr * seconds)) / sr
    sf.write(path, (0.1 * np.sin(2 * np.pi * 220 * t)).astype("float32"), sr)
    return path


def test_transcribe_joins_the_segments(tmp_path):
    model = _FakeModel([_Segment(" I cannot pay", 2.0), _Segment(" today.", 4.5)])
    clip = _write_tone(tmp_path / "clip.wav")
    out = asr.transcribe(clip, model=model)
    assert out.text == "I cannot pay today."
    assert out.language == "en"
    assert out.language_probability == pytest.approx(0.97)
    assert out.end_s == pytest.approx(4.5)
    assert out.n_segments == 2
    assert out.path == str(clip)


def test_transcribe_hands_the_model_16_khz_samples(tmp_path):
    model = _FakeModel([_Segment("hi", 1.0)])
    asr.transcribe(_write_tone(tmp_path / "clip.wav", seconds=2.0, sr=8_000), model=model)
    source = model.calls[0][0]
    assert isinstance(source, np.ndarray)
    assert source.dtype == np.float32
    assert source.size == pytest.approx(2.0 * asr.ASR_RATE, rel=0.01)


def test_transcribe_passes_the_language_through(tmp_path):
    model = _FakeModel([_Segment(" मैं भर दूंगा", 3.0)])
    asr.transcribe(_write_tone(tmp_path / "clip.wav"), model=model, language="hi")
    assert model.calls[0][1:] == ("hi", False)


def test_transcript_dict_has_no_row_column(tmp_path):
    out = asr.transcribe(_write_tone(tmp_path / "clip.wav"), model=_FakeModel([_Segment("hi", 1.0)]))
    keys = set(out.as_dict())
    assert "text" in keys
    assert keys.isdisjoint({"t", "arousal", "valence", "state", "d", "q", "u", "r"})


def test_cli_wer_mode_prints_one_line_per_language(tmp_path, capsys):
    path = tmp_path / "pairs.csv"
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(asr.WER_COLUMNS)
        writer.writerow(["en", "I will pay", "I will pay"])
    assert asr.main(["--wer", str(path)]) == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    assert lines == [{"language": "en", "wer": 0.0, "clips": 1.0}]
