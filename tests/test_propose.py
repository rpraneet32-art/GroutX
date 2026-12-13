"""The proposal tool: three stretches, cut at the pauses, and never a real sheet."""

from __future__ import annotations

import csv
import math

import numpy as np
import pytest
import soundfile as sf

from groutx import labels, propose

SR = 8_000


def make_clip(path, plan):
    """Write a wav from a plan of (seconds, voiced) pairs. A 300 Hz tone is the voice."""
    parts = []
    for seconds, voiced in plan:
        n = int(seconds * SR)
        if voiced:
            parts.append(0.2 * np.sin(2 * math.pi * 300 * np.arange(n) / SR))
        else:
            parts.append(np.zeros(n))
    sf.write(str(path), np.concatenate(parts), SR)
    return path


THREE_PHRASES = [(2.0, True), (0.6, False), (2.0, True), (0.6, False), (2.0, True)]


def test_three_stretches_are_cut_at_the_pauses(tmp_path):
    clip = make_clip(tmp_path / "rp_s01_en_calm_1.wav", THREE_PHRASES)
    got = propose.stretches(clip)
    assert len(got) == 3
    assert 2.0 < got[0][1] < 2.6  # the first pause is near 2.3 s
    assert 4.6 < got[1][1] < 5.2  # the second pause is near 4.9 s


def test_the_stretches_touch_and_do_not_overlap(tmp_path):
    clip = make_clip(tmp_path / "rp_s01_en_calm_1.wav", THREE_PHRASES)
    got = propose.stretches(clip)
    for (_a, finish), (begin, _b) in zip(got, got[1:]):
        assert finish == begin


def test_the_trailing_static_is_not_a_stretch(tmp_path):
    clip = make_clip(tmp_path / "rp_s03_en_relative_1.wav", [(2.0, True), (0.6, False), (2.0, True), (3.0, False)])
    got = propose.stretches(clip)
    assert 4.5 < got[-1][1] < 5.0  # the speech stops near 4.6 s, the 3 s tail is dropped


def test_a_clip_without_a_pause_still_gives_three_stretches(tmp_path):
    clip = make_clip(tmp_path / "rp_s02_hi_angry_1.wav", [(6.0, True)])
    got = propose.stretches(clip)
    assert len(got) == 3
    assert got[0][0] < got[1][0] < got[2][0]
    assert got[-1][1] - got[0][0] > 5.5


def test_a_16_khz_clip_gives_times_in_its_own_seconds(tmp_path):
    """The clips are 16 kHz. The frame counter must not double the time."""
    path = tmp_path / "rp_s01_en_calm_1.wav"
    make_clip(path, THREE_PHRASES)
    data, rate = sf.read(str(path))
    sf.write(str(path), np.repeat(data, 2), rate * 2)  # the same clip at 16 kHz
    got = propose.stretches(path)
    assert len(got) == 3
    assert 2.0 < got[0][1] < 2.6
    assert 4.6 < got[1][1] < 5.2


def test_a_silent_clip_gives_no_stretch(tmp_path):
    clip = make_clip(tmp_path / "rp_s02_hi_calm_1.wav", [(3.0, False)])
    assert propose.stretches(clip) == []


def test_the_audacity_file_holds_the_times_and_a_placeholder(tmp_path):
    clip = make_clip(tmp_path / "rp_s01_en_calm_1.wav", THREE_PHRASES)
    report = propose.propose(tmp_path, tmp_path / "auto.csv", tmp_path / "conf", names=[clip.name])
    assert report["clips"] == 1
    assert report["rows"] == 3
    text = (tmp_path / "conf" / "rp_s01_en_calm_1.txt").read_text(encoding="utf-8")
    lines = [line.split("\t") for line in text.strip().splitlines()]
    assert len(lines) == 3
    assert all(len(parts) == 3 and parts[2] == "?" for parts in lines)
    # the placeholder is not a state, so the import tool refuses it until it is typed
    _rows, problems = labels.read_audacity(tmp_path / "conf" / "rp_s01_en_calm_1.txt")
    assert problems


class FakeSegment:
    """One Whisper segment: start, end and the words."""

    def __init__(self, start, end, text):
        self.start = start
        self.end = end
        self.text = text


class FakeModel:
    """Whisper, without the download and the minutes."""

    def __init__(self, segments):
        self.segments = segments

    def transcribe(self, samples, vad_filter=False):
        return self.segments, {}


def test_the_words_go_to_the_stretch_that_holds_them():
    spans = [(0.0, 10.0), (10.0, 20.0), (20.0, 30.0)]
    segments = [
        FakeSegment(0.5, 3.0, " hello there"),
        FakeSegment(9.0, 11.0, " this one crosses the cut"),
        FakeSegment(25.0, 26.0, " bye"),
    ]
    assert propose.transcript_words(segments, spans) == [
        "hello there",
        "this one crosses the cut",
        "bye",
    ]


def test_the_text_column_is_empty_without_the_option(tmp_path):
    clip = make_clip(tmp_path / "rp_s01_en_calm_1.wav", THREE_PHRASES)
    report = propose.propose(tmp_path, tmp_path / "auto.csv", None, names=[clip.name])
    assert report["transcript"] is False
    with open(tmp_path / "auto.csv", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["text"] for row in rows] == ["", "", ""]


def test_the_transcript_fills_the_text_column(tmp_path):
    clip = make_clip(tmp_path / "rp_s01_en_calm_1.wav", THREE_PHRASES)
    model = FakeModel([FakeSegment(0.5, 2.0, " main aap ko call kar raha hoon")])
    report = propose.propose(
        tmp_path, tmp_path / "auto.csv", None, names=[clip.name], transcript=True, model=model
    )
    assert report["transcript"] is True
    with open(tmp_path / "auto.csv", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["text"] == "main aap ko call kar raha hoon"
    assert rows[1]["text"] == ""


def test_the_csv_has_the_three_times_and_the_file_name(tmp_path):
    clip = make_clip(tmp_path / "rp_s01_en_calm_1.wav", THREE_PHRASES)
    dest = propose.write(
        tmp_path / "auto.csv",
        [{"file": "rp_s01_en_calm_1.wav", "start_s": "0.000", "end_s": "2.300"}],
    )
    with open(dest, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert list(rows[0]) == list(propose.AUTO_COLUMNS)
    assert rows[0]["file"] == "rp_s01_en_calm_1.wav"


@pytest.mark.parametrize("sheet", ["clips", "segments", "second"])
def test_the_tool_refuses_to_write_a_real_sheet(sheet, tmp_path):
    before = {name: getattr(labels, name).read_bytes() for name in ("CLIPS", "SEGMENTS") if getattr(labels, name).exists()}
    dest = {"clips": labels.CLIPS, "segments": labels.SEGMENTS, "second": propose.SECOND_SHEET}[sheet]
    with pytest.raises(ValueError):
        propose.write(dest, [{"file": "x.wav", "start_s": "0.000", "end_s": "1.000"}])
    after = {name: getattr(labels, name).read_bytes() for name in ("CLIPS", "SEGMENTS") if getattr(labels, name).exists()}
    assert before == after


def test_propose_writes_nothing_into_the_segment_sheet(tmp_path):
    clip = make_clip(tmp_path / "rp_s01_en_calm_1.wav", THREE_PHRASES)
    before = labels.SEGMENTS.read_bytes()
    report = propose.propose(tmp_path, tmp_path / "auto.csv", None, names=[clip.name])
    assert report["rows"] == 3
    assert labels.SEGMENTS.read_bytes() == before
