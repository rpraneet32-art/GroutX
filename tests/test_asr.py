"""Tests for groutx.asr (C7). No model, no network, no audio.

The transcriber is passed in, so a fake model answers in microseconds. The word
error rate runs on fixed strings, so the expected number is exact.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import groutx
import groutx.schema
from groutx import asr


# --- text clean-up --------------------------------------------------------


def test_normalise_drops_punctuation_and_case():
    assert asr.normalise("I can't pay, not today.") == "i can not pay not today"


def test_normalise_writes_a_number_with_a_comma_as_digits():
    assert asr.normalise("I will pay 8,500 rupees.") == "i will pay 8500 rupees"


def test_normalise_of_nothing_is_nothing():
    assert asr.normalise("") == ""
    assert asr.normalise("   ") == ""


def test_normalise_keeps_hindi_letters():
    assert asr.normalise("मैं भर नहीं सकता, आज नहीं।", "hi") == "मैं भर नहीं सकता आज नहीं"


def test_hindi_normaliser_writes_the_digits_in_words():
    """A number said aloud and a number written as digits are one word."""
    assert asr.normalise("मैंने 8500 रुपये 15 तारीख को देंगे।", "hi") == (
        "मैंने आठ हज़ार पाँच सौ रुपये पंद्रह तारीख को देंगे"
    )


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


def test_a_clip_with_no_transcript_row_counts_as_missing():
    scores = asr.wer_by_language([("en", "I will pay", ""), ("en", "I can pay", "i can pay")])
    assert scores["en"]["missing"] == 1
    assert scores["en"]["wer"] > 0.0


def test_the_percent_is_the_rate_times_one_hundred():
    scores = asr.wer_by_language([("en", "I will pay", "I will play")])
    assert scores["en"]["wer_percent"] == pytest.approx(33.33, abs=0.01)


# --- the sheets -----------------------------------------------------------


def test_read_sheet_needs_all_three_columns(tmp_path):
    path = tmp_path / "pairs.csv"
    path.write_text("file_name,transcript\nclip.wav,hello\n", encoding="utf-8")
    with pytest.raises(ValueError, match="language"):
        asr.read_sheet(path, asr.TRANSCRIPT_COLUMNS)


def test_read_sheet_returns_rows(tmp_path):
    path = tmp_path / "t.csv"
    _write_rows(path, asr.TRANSCRIPT_COLUMNS, [["a.wav", "hello", "en"]])
    assert asr.read_sheet(path, asr.TRANSCRIPT_COLUMNS) == [
        {"file_name": "a.wav", "transcript": "hello", "language": "en"}
    ]


def test_pairs_from_joins_on_the_file_name():
    reference = [
        {"file_name": "a.wav", "reference_text": "I will pay", "language": "en"},
        {"file_name": "b.wav", "reference_text": "I cannot pay", "language": "en"},
    ]
    transcripts = [{"file_name": "a.wav", "transcript": "i will pay", "language": "en"}]
    pairs = asr.pairs_from(reference, transcripts)
    assert pairs == [("en", "I will pay", "i will pay"), ("en", "I cannot pay", "")]


def test_clips_for_takes_only_the_one_language(tmp_path):
    _write_tone(tmp_path / "rp_s01_en_calm_1.wav")
    _write_tone(tmp_path / "rp_s02_hi_calm_1.wav")
    _write_tone(tmp_path / "rp_s03_en_promise_1.wav")
    found = [path.name for path in asr.clips_for("en", tmp_path)]
    assert found == ["rp_s01_en_calm_1.wav", "rp_s03_en_promise_1.wav"]
    assert [path.name for path in asr.clips_for("hi", tmp_path)] == ["rp_s02_hi_calm_1.wav"]


def test_the_sheet_name_says_the_language(tmp_path):
    assert asr.transcript_path("hi", tmp_path).name == "hi_transcripts.csv"
    assert asr.transcript_path("en") == asr.ASR_DIR / "en_transcripts.csv"
    assert asr.reference_path().name == "reference.csv"
    assert asr.ravdess_transcript_path().name == "ravdess_en_transcripts.csv"


# --- transcription, with a fake model ------------------------------------


class _FakeModel:
    def __init__(self, text: str = " I cannot pay", language: str = "en") -> None:
        self._result = {"text": text, "language": language}
        self.calls: list[tuple[object, str, bool]] = []

    def transcribe(self, source, language="en", fp16=False, verbose=None):
        self.calls.append((source, language, fp16))
        return self._result


def _write_tone(path, seconds: float = 2.0, sr: int = 8_000):
    t = np.arange(int(sr * seconds)) / sr
    sf.write(path, (0.1 * np.sin(2 * np.pi * 220 * t)).astype("float32"), sr)
    return path


def _write_rows(path, columns, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(rows)
    return path


def test_transcribe_returns_the_text(tmp_path):
    clip = _write_tone(tmp_path / "clip.wav")
    out = asr.transcribe(clip, "en", model=_FakeModel())
    assert out.text == "I cannot pay"
    assert out.language == "en"
    assert out.path == str(clip)


def test_transcribe_hands_the_model_16_khz_samples(tmp_path):
    model = _FakeModel()
    asr.transcribe(_write_tone(tmp_path / "clip.wav", seconds=2.0, sr=8_000), "en", model=model)
    source = model.calls[0][0]
    assert isinstance(source, np.ndarray)
    assert source.dtype == np.float32
    assert source.size == pytest.approx(2.0 * asr.ASR_RATE, rel=0.01)


def test_transcribe_passes_the_language_through(tmp_path):
    model = _FakeModel(" मैं भर दूंगा", "hi")
    asr.transcribe(_write_tone(tmp_path / "clip.wav"), "hi", model=model)
    assert model.calls[0][1:] == ("hi", False)


def test_transcribe_squeezes_the_spaces_the_model_leaves(tmp_path):
    out = asr.transcribe(_write_tone(tmp_path / "c.wav"), "en", model=_FakeModel("  I  cannot  pay\n"))
    assert out.text == "I cannot pay"


def test_transcript_dict_is_the_sheet_row(tmp_path):
    out = asr.transcribe(_write_tone(tmp_path / "clip.wav"), "en", model=_FakeModel())
    assert set(out.as_dict()) == set(asr.TRANSCRIPT_COLUMNS)
    assert out.as_dict()["file_name"] == "clip.wav"


# --- the batch sheets -----------------------------------------------------


def test_a_batch_run_writes_one_row_for_each_clip(tmp_path):
    clips = [_write_tone(tmp_path / "rp_s01_en_calm_1.wav"), _write_tone(tmp_path / "rp_s01_en_angry_1.wav")]
    out = tmp_path / "data" / "en_transcripts.csv"
    report = asr.transcribe_clips(clips, "en", _FakeModel(), out)
    assert report["clips"] == 2
    assert report["empty"] == 0
    with open(out, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["file_name"] for row in rows] == ["rp_s01_en_calm_1.wav", "rp_s01_en_angry_1.wav"]
    assert rows[0]["transcript"] == "I cannot pay"
    assert tuple(rows[0]) == asr.TRANSCRIPT_COLUMNS
    assert all(row["language"] == "en" for row in rows)


def test_a_batch_run_counts_the_clips_with_no_words(tmp_path):
    clips = [_write_tone(tmp_path / "rp_s01_hi_calm_1.wav")]
    report = asr.transcribe_clips(clips, "hi", _FakeModel("", "hi"))
    assert report["empty"] == 1
    assert "out" not in report


def test_a_transcript_sheet_is_never_a_row_sheet():
    """The text stays in the audit log and the baseline. No row column holds it."""
    assert set(asr.TRANSCRIPT_COLUMNS).isdisjoint(groutx.schema.COLUMNS)
    assert set(asr.WER_COLUMNS).isdisjoint(groutx.schema.COLUMNS)


DECISION_MODULES = ("schema", "gate", "heads", "calibrate", "bands", "actions", "monitor", "buffer")


def test_no_module_on_the_decision_path_imports_this_one():
    """A transcript must not reach a decision. Check the import, not the words."""
    folder = Path(groutx.asr.__file__).parent
    for name in DECISION_MODULES:
        text = (folder / f"{name}.py").read_text(encoding="utf-8")
        assert "groutx.asr" not in text and "import asr" not in text, f"{name}.py imports asr"


# --- the score ------------------------------------------------------------

REFERENCE = [
    {"file_name": "rp_s01_en_calm_1.wav", "reference_text": "I will pay today", "language": "en"},
    {"file_name": "rp_s01_hi_calm_1.wav", "reference_text": "मैं आज भर दूंगा", "language": "hi"},
]


def _write_asr_folder(folder: Path) -> None:
    _write_rows(folder / "reference.csv", asr.REFERENCE_COLUMNS, [list(row.values()) for row in REFERENCE])
    _write_rows(folder / "en_transcripts.csv", asr.TRANSCRIPT_COLUMNS, [["rp_s01_en_calm_1.wav", "i will pay today", "en"]])
    _write_rows(folder / "hi_transcripts.csv", asr.TRANSCRIPT_COLUMNS, [["rp_s01_hi_calm_1.wav", "मैं आज भर दूंगा", "hi"]])


def test_wer_report_scores_each_language_from_the_sheets(tmp_path):
    _write_asr_folder(tmp_path)
    scores = asr.wer_report(folder=tmp_path)
    assert scores["en"]["wer"] == 0.0
    assert scores["hi"]["wer"] == 0.0
    assert scores["en"]["clips"] == 1


def test_wer_report_waits_with_no_sheet_and_counts_it(tmp_path):
    _write_rows(tmp_path / "reference.csv", asr.REFERENCE_COLUMNS, [list(row.values()) for row in REFERENCE])
    scores = asr.wer_report(folder=tmp_path)
    assert scores["en"]["missing"] == 1
    assert scores["en"]["wer"] == 1.0


def test_write_wer_saves_the_rows_for_c12(tmp_path):
    _write_asr_folder(tmp_path)
    out = asr.write_wer(asr.wer_report(folder=tmp_path), tmp_path / "wer.json")
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["languages"]["en"]["wer"] == 0.0
    assert payload["model"].startswith("openai-whisper")


def test_markdown_rows_are_ready_for_the_report():
    rows = asr.markdown_rows({"en": {"wer": 0.1, "wer_percent": 10.0, "clips": 32.0, "missing": 0.0}})
    assert rows == ["| EN | 0.1000 | 10.00 % | 32 |"]


def test_cli_wer_mode_prints_and_writes(tmp_path, capsys, monkeypatch):
    _write_asr_folder(tmp_path)
    monkeypatch.setattr(asr, "ASR_DIR", tmp_path)
    assert asr.main(["--wer"]) == 0
    printed = capsys.readouterr().out
    assert '"en"' in printed and "| EN |" in printed
    assert (tmp_path / "wer.json").exists()


# --- RAVDESS WER ----------------------------------------------------------


def _write_ravdess_actor(folder: Path, actor: str = "Actor_01", n: int = 2) -> list[Path]:
    actor_dir = folder / actor
    actor_dir.mkdir(parents=True, exist_ok=True)
    clips = []
    for stmt in ("01", "02")[:n]:
        clip = actor_dir / f"03-01-01-01-{stmt}-01-01.wav"
        _write_tone(clip)
        clips.append(clip)
    return clips


def test_ravdess_reference_text_statement_01():
    assert asr.ravdess_reference_text("03-01-01-01-01-01-01") == "kids are talking by the door"


def test_ravdess_reference_text_statement_02():
    assert asr.ravdess_reference_text("03-01-01-01-02-01-01") == "dogs are sitting by the door"


def test_ravdess_reference_text_unknown_statement_returns_empty():
    assert asr.ravdess_reference_text("03-01-01-01-09-01-01") == ""


def test_ravdess_reference_text_bad_stem_returns_empty():
    assert asr.ravdess_reference_text("not_a_ravdess_name") == ""


def test_ravdess_wer_uses_file_name_reference(tmp_path):
    _write_ravdess_actor(tmp_path, n=2)
    model = _FakeModel("kids are talking by the door")
    scores = asr.ravdess_wer(tmp_path, n_per_actor=5, model=model)
    assert "en" in scores
    assert int(scores["en"]["clips"]) == 2


def test_ravdess_wer_n_per_actor_limits_clips(tmp_path):
    actor_dir = tmp_path / "Actor_01"
    actor_dir.mkdir()
    for i in range(4):
        stmt = "01" if i % 2 == 0 else "02"
        _write_tone(actor_dir / f"03-01-01-01-{stmt}-01-{i+1:02d}.wav")
    scores = asr.ravdess_wer(tmp_path, n_per_actor=2, model=_FakeModel("kids are talking by the door"))
    assert int(scores["en"]["clips"]) == 2


def test_ravdess_wer_writes_transcript_sheet(tmp_path):
    _write_ravdess_actor(tmp_path, n=1)
    out = tmp_path / "ravdess_en.csv"
    asr.ravdess_wer(tmp_path, n_per_actor=5, model=_FakeModel("kids are talking by the door"), out=out)
    assert out.exists()
    with open(out, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["language"] == "en"


def test_path_helpers_read_asr_dir_at_call_time(tmp_path, monkeypatch):
    # A patched ASR_DIR must reach the helpers. Before the fix the defaults
    # held the real folder, which is what wrote the real data/asr sheet.
    monkeypatch.setattr(asr, "ASR_DIR", tmp_path)
    assert asr.ravdess_transcript_path() == tmp_path / "ravdess_en_transcripts.csv"
    assert asr.transcript_path("hi") == tmp_path / "hi_transcripts.csv"
    assert asr.reference_path() == tmp_path / "reference.csv"


def test_cli_ravdess_mode_prints_wer_and_writes_json(tmp_path, capsys, monkeypatch):
    _write_ravdess_actor(tmp_path, n=1)
    real_sheet = Path(asr.ASR_DIR) / "ravdess_en_transcripts.csv"
    before = real_sheet.read_bytes() if real_sheet.exists() else None
    monkeypatch.setattr(asr, "ASR_DIR", tmp_path)
    monkeypatch.setattr(asr, "load_model", lambda *a, **k: _FakeModel("kids are talking by the door"))
    assert asr.main(["--ravdess", str(tmp_path)]) == 0
    printed = capsys.readouterr().out
    assert '"en"' in printed and "| EN |" in printed
    assert (tmp_path / "wer.json").exists()
    # The run wrote its sheet into the patched folder, not the real one.
    assert (tmp_path / "ravdess_en_transcripts.csv").exists()
    after = real_sheet.read_bytes() if real_sheet.exists() else None
    assert after == before, "the test wrote the real data/asr/ravdess_en_transcripts.csv"


def test_load_model_offline_refuses_download_when_weights_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="offline whisper model missing"):
        asr.load_model(size="small", model_dir=tmp_path, offline=True)


def test_clips_for_reads_roleplay_at_call_time(tmp_path, monkeypatch):
    clip = tmp_path / "rp_s01_en_calm_1.wav"
    _write_tone(clip)
    monkeypatch.setattr(asr, "ROLEPLAY", tmp_path)
    assert asr.clips_for("en") == [clip]
