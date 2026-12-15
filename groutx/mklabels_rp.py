"""A8 input generator: build calibration.csv and final_test.csv from C4 sheets.

Reads:
  data/labels/roleplay_labels.csv    -- per-clip metadata (speaker, scenario, outcome)
  data/labels/roleplay_segments.csv  -- per-segment timing + state + distress flag

Writes:
  data/labels/calibration.csv  (speakers s01-s03, bad_line and relative excluded)
  data/labels/final_test.csv   (speakers s04-s06, bad_line and relative excluded)

Schema: path, t, arousal, valence, state, speaker
  t = integer seconds (0.0, 1.0, ...) on the 1-second embedding grid (HOP_S = 1.0)
  Labels are generated for every integer second that falls inside a scored segment.

Mapping (deterministic from C4 segment word + distress flag):
  calm          -> arousal -0.30, valence +0.40, state 4  (neutral)
  angry  d=0    -> arousal +0.50, valence -0.40, state 2  (anxious)
  angry  d=1    -> arousal +0.70, valence -0.50, state 2  (anxious, high intensity)
  distress d=0  -> arousal +0.40, valence -0.60, state 1  (resigned, strain not peaked)
  distress d=1  -> arousal +0.60, valence -0.80, state 0  (distressed, strain peaked)
  rising d=0    -> arousal +0.30, valence -0.30, state 2  (anxious onset)
  rising d=1    -> arousal +0.50, valence -0.60, state 0  (distressed, escalating)
  promise d=0   -> arousal  0.00, valence +0.20, state 3  (cooperative)
  promise d=1   -> arousal +0.30, valence -0.20, state 2  (anxious under pressure)
  bad_line      -> excluded entirely
  relative      -> excluded entirely

Usage:
  python -m groutx.mklabels_rp                          # write both CSVs
  python -m groutx.mklabels_rp --dry-run                # print stats, do not write
  python -m groutx.mklabels_rp --split calibration      # only calibration.csv
  python -m groutx.mklabels_rp --split final_test       # only final_test.csv
  python -m groutx.mklabels_rp --audio data/raw/roleplay  # use audio for exact n_windows

If --audio is given, soundfile.info is used to cap max_valid_t to the actual
number of embedding windows in each file (fast: metadata only, no decode).
This prevents out-of-bounds errors when segment annotations extend past the
true audio end (observed for rp_s01_en_angry_1.wav: segments end at 73.79s
but audio is 68.66s).
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

ROOT: Path = Path(__file__).resolve().parent.parent
LABELS_CSV: Path = ROOT / "data" / "labels" / "roleplay_labels.csv"
SEGMENTS_CSV: Path = ROOT / "data" / "labels" / "roleplay_segments.csv"
OUT_CAL: Path = ROOT / "data" / "labels" / "calibration.csv"
OUT_TEST: Path = ROOT / "data" / "labels" / "final_test.csv"

COLUMNS: tuple[str, ...] = ("path", "t", "arousal", "valence", "state", "speaker")

_SKIP_SCENARIOS: frozenset[str] = frozenset({"bad_line", "relative"})

# (segment_state, distress_flag) -> (arousal, valence, state_int)
_MAP: dict[tuple[str, int], tuple[float, float, int]] = {
    ("calm",     0): (-0.30,  0.40, 4),
    ("calm",     1): (-0.30,  0.40, 4),
    ("angry",    0): ( 0.50, -0.40, 2),
    ("angry",    1): ( 0.70, -0.50, 2),
    ("distress", 0): ( 0.40, -0.60, 1),
    ("distress", 1): ( 0.60, -0.80, 0),
    ("rising",   0): ( 0.30, -0.30, 2),
    ("rising",   1): ( 0.50, -0.60, 0),
    ("promise",  0): ( 0.00,  0.20, 3),
    ("promise",  1): ( 0.30, -0.20, 2),
}

_CALIBRATION_SPEAKERS: frozenset[str] = frozenset({"s01", "s02", "s03"})
_FINAL_TEST_SPEAKERS: frozenset[str] = frozenset({"s04", "s05", "s06"})


def _load_segments(path: Path) -> dict[str, list[dict]]:
    """Group segments by filename. Each row: start_s, end_s, state, distress."""
    grouped: dict[str, list[dict]] = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            fname = row["file"].strip()
            grouped.setdefault(fname, []).append({
                "start_s": float(row["start_s"]),
                "end_s":   float(row["end_s"]),
                "state":   row["state"].strip(),
                "distress": int(row["distress"]),
            })
    return grouped


def _load_labels(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _segment_at(t: int, segments: list[dict]) -> dict | None:
    """Return the segment that contains integer second t, or None."""
    for seg in segments:
        if seg["start_s"] <= t < seg["end_s"]:
            return seg
    return None


def _max_valid_t(segments: list[dict], audio_path: Path | None = None) -> int:
    """Last integer second safely within the clip's window grid.

    HOP_S = 1.0, WINDOW_S = 4.0: last window starts at floor(duration - 4).
    When audio_path is given, soundfile.info is used to get the exact clip
    duration (metadata only, no decode), which protects against annotations
    that extend past the true audio end.
    """
    if audio_path is not None and audio_path.exists():
        try:
            import soundfile as sf
            from groutx import audio as au
            info = sf.info(str(audio_path))
            n_8k = round(info.frames / info.samplerate * 8000)
            n_win = max(0, 1 + (n_8k - au.WINDOW_SAMPLES) // au.HOP_SAMPLES)
            return n_win - 1
        except Exception:
            pass
    max_end = max(seg["end_s"] for seg in segments)
    return max(0, math.floor(max_end) - 4)


def build_rows(
    clip_rows: list[dict],
    segments_by_file: dict[str, list[dict]],
    speakers: frozenset[str],
    audio_root: Path | None = None,
) -> list[dict]:
    """Build per-second label rows for all clips belonging to `speakers`."""
    rows: list[dict] = []
    for clip in clip_rows:
        fname   = clip["file"].strip()
        speaker = clip["speaker"].strip()
        scenario = clip["scenario"].strip()
        if speaker not in speakers:
            continue
        if scenario in _SKIP_SCENARIOS:
            continue
        segs = segments_by_file.get(fname)
        if not segs:
            continue
        audio_path = (audio_root / fname) if audio_root is not None else None
        max_t = _max_valid_t(segs, audio_path)
        for t in range(0, max_t + 1):
            seg = _segment_at(t, segs)
            if seg is None:
                continue
            key = (seg["state"], seg["distress"])
            if key not in _MAP:
                continue
            arousal, valence, state = _MAP[key]
            rows.append({
                "path":    fname,
                "t":       float(t),
                "arousal": arousal,
                "valence": valence,
                "state":   state,
                "speaker": speaker,
            })
    return rows


def write_csv(rows: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(COLUMNS))
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m groutx.mklabels_rp")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--split", choices=("calibration", "final_test", "both"), default="both"
    )
    parser.add_argument(
        "--audio", default="data/raw/roleplay",
        metavar="DIR",
        help="audio directory for exact window count (default: data/raw/roleplay)",
    )
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    segs = _load_segments(SEGMENTS_CSV)
    clips = _load_labels(LABELS_CSV)

    audio_root = Path(args.audio) if args.audio else None
    if audio_root is not None and not audio_root.is_dir():
        audio_root = None  # silently skip if dir missing (e.g. fresh checkout)

    targets: list[tuple[frozenset[str], Path, str]] = []
    if args.split in ("calibration", "both"):
        targets.append((_CALIBRATION_SPEAKERS, OUT_CAL, "calibration"))
    if args.split in ("final_test", "both"):
        targets.append((_FINAL_TEST_SPEAKERS, OUT_TEST, "final_test"))

    for speakers, out_path, name in targets:
        rows = build_rows(clips, segs, speakers, audio_root)
        clips_seen = len({r["path"] for r in rows})
        import collections
        state_counts = collections.Counter(r["state"] for r in rows)
        print(
            f"{name}: {len(rows)} rows, {clips_seen} clips, "
            f"states={dict(sorted(state_counts.items()))}"
        )
        if not args.dry_run:
            write_csv(rows, out_path)
            print(f"  -> {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
