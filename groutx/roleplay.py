"""Role-play intake (C3): take a folder of recordings and put them in place.

You record on a phone or a laptop and the files land anywhere, with any names.
This tool does the boring part:

    read the speaker and the script from the file or folder name
    convert the clip to 16 kHz mono WAV, so every clip has one shape
    write it as data/raw/roleplay/rp_<speaker>_<lang>_<script>_<take>.wav
    print one JSON line per clip, and say what it could not read

    python -m groutx.roleplay CALM_FOLDER              # dry run, writes nothing
    python -m groutx.roleplay CALM_FOLDER --write      # convert and copy

The names follow the recording guide, so a clip keeps the name the speaker gave
it: rp_s03_hi_distress_1.wav. Scripts 1-5 are calm, angry, rising, distress and
promise. The two extra clips are relative and bad_line.

CALM_FOLDER is the folder you downloaded from the team drive. It can hold
subfolders, one per speaker. Audio files are never committed: .gitignore blocks
them, and they stay on this machine and on the team drive.

The audio itself is not changed: no loudness, no filter, no trim. A clip
shorter than 30 s is written as it is. Add ``--pad`` to fill the rest of it
with a quiet hiss of static, up to 30 s, so the segment step has seconds to
work with. Add ``--write --pad`` together for that.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from groutx import audio

# --- The numbers the project fixed ---------------------------------------

RATE: int = 16_000  # the plan asks for 16 kHz or higher
MIN_S: float = 30.0  # a clip shorter than this is too short to act a call
MAX_S: float = 90.0
ROOT: Path = Path(__file__).resolve().parent.parent
OUT_DIR: Path = ROOT / "data" / "raw" / "roleplay"
AUDIO_SUFFIXES: tuple[str, ...] = (".wav", ".m4a", ".mp3", ".aac", ".ogg", ".flac", ".amr")
SPEAKERS: tuple[str, ...] = ("s01", "s02", "s03", "s04", "s05", "s06")

# Script number -> the word the guide puts in the file name.
SCRIPTS: dict[int, str] = {
    1: "calm",
    2: "angry",
    3: "rising",
    4: "distress",
    5: "promise",
}
NAMES: tuple[str, ...] = tuple(SCRIPTS.values())

# A clip that a human must listen to. The guide gives 3 and 4 a "yes".
NEEDS_HUMAN: frozenset[str] = frozenset({"rising", "distress"})

# The two extra clips: s03 only, English only, and never part of the 10.
EXTRAS: tuple[str, ...] = ("relative", "bad_line")
EXTRA_SPEAKERS: frozenset[str] = frozenset({"s03"})

# Script 5 has two versions, sincere and vague. The version is a label, not a
# name: the file still ends in _promise_1.wav. From the guide's speaker table.
PROMISE: dict[str, str] = {
    "s01": "sincere",
    "s02": "vague",
    "s03": "sincere",
    "s04": "vague",
    "s05": "sincere",
    "s06": "vague",
}
CLIPS_PER_SPEAKER: int = 10  # Scripts 1-5 and H1-H5

# The hiss that fills the rest of a short clip. Well under speech, so it reads
# as a phone line, not as a voice.
STATIC_DB: float = -55.0
STATIC_RAMP_S: float = 0.25  # the hiss fades in, or the start would click


# --- 1. read a name -------------------------------------------------------


def find_speaker(text: str) -> str | None:
    """Find s01..s06 in a file or folder name. ``Speaker 1`` and ``s1`` count."""
    patterns = (
        r"(?i)speaker[\s_-]*0*(\d{1,2})",
        r"(?i)(?:^|[^a-z0-9])s[\s_-]*0*(\d{1,2})(?:[^0-9]|$)",
    )
    for pattern in patterns:
        found = re.search(pattern, text)
        if found:
            number = int(found.group(1))
            return f"s{number:02d}" if 1 <= number <= 6 else None
    return None


def find_script(text: str) -> tuple[int, str] | None:
    """Find the script, as ``(number, language)``. ``H3`` is Hindi script 3.

    Hindi first: a name like ``H4`` must not be read as English script 4.
    """
    hindi = re.search(r"(?i)(?:^|[^a-z0-9])h[\s_-]*([1-5])(?:[^0-9]|$)", text)
    if hindi:
        return int(hindi.group(1)), "hi"
    if re.search(r"(?i)hinglish|hindi|(?<![a-z])hi(?![a-z])", text):
        spoken = re.search(r"(?i)(?:script|clip)[\s_-]*([1-5])(?:[^0-9]|$)", text)
        if spoken:
            return int(spoken.group(1)), "hi"
    english = re.search(r"(?i)(?:script|clip)[\s_-]*([1-5])(?:[^0-9]|$)", text)
    if english:
        return int(english.group(1)), "en"
    bare = re.search(r"(?:^|[^0-9])([1-5])(?:[^0-9]|$)", text)
    if bare:
        return int(bare.group(1)), "en"
    return None


def find_language(text: str, default: str = "en") -> str:
    """``hi`` or ``en`` from the name. A name with none counts as English."""
    if re.search(r"(?i)(?:^|[^a-z])(?:hi|hindi|hinglish)(?:[^a-z]|$)", text):
        return "hi"
    return default


def canonical(path: Path) -> tuple[str, str, str, int] | None:
    """Read ``rp_<speaker>_<lang>_<scenario>_<take>``. None if the name is not that."""
    found = re.match(r"^rp_(s0[1-6])_(en|hi)_([a-z_]+)_(\d+)$", path.stem.lower())
    if not found:
        return None
    scenario = found.group(3)
    if scenario not in NAMES + EXTRAS:
        return None
    return found.group(1), found.group(2), scenario, int(found.group(4))


def find_scenario(text: str) -> str | None:
    """Find the script word the guide puts in the name.

    ``bad_line`` comes first: a bad-line clip is Script 1 again, so its folder
    may also say "calm". "distressed" and "sincere promise" count too.
    """
    lowered = text.lower().replace("-", "_").replace(" ", "_")
    ordered = (
        ("bad_line", ("bad_line",)),
        ("relative", ("relative",)),
        ("promise", ("promise",)),
        ("distress", ("distress",)),
        ("rising", ("rising",)),
        ("angry", ("angry", "anger")),
        ("calm", ("calm",)),
    )
    for name, keys in ordered:
        if any(key in lowered for key in keys):
            return name
    return None


def scenario_for(number: int, speaker: str) -> str:
    """The name word for one script number."""
    return SCRIPTS.get(number, "promise")


def needs_human(scenario: str) -> str:
    """``yes`` or ``no``, from the guide's label on each script."""
    return "yes" if scenario in NEEDS_HUMAN else "no"


def allowed(speaker: str, scenario: str) -> bool:
    """A relative or a bad-line clip only comes from s03, and only in English."""
    if scenario in EXTRAS:
        return speaker in EXTRA_SPEAKERS
    return True


# --- 2. read the audio, whatever the format ------------------------------


def read_any(path: str | Path, rate: int = RATE) -> np.ndarray:
    """Read any common audio file as mono float samples at ``rate``.

    WAV, FLAC and OGG go through soundfile. Anything else, such as the .m4a a
    phone writes, goes through ``av``. The clip is resampled, not trimmed.
    """
    path = str(path)
    try:
        x, sr_in = audio.read_mono(path)
        return audio.resample(x, sr_in, rate)
    except Exception:
        pass  # not a soundfile format; the phone format needs av

    import av

    with av.open(path) as container:
        if not container.streams.audio:
            raise ValueError(f"{path}: no audio stream")
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="flt", layout="mono", rate=rate)
        chunks: list[np.ndarray] = []
        for frame in container.decode(stream):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray()[0])
        for out in resampler.resample(None):
            chunks.append(out.to_ndarray()[0])
    if not chunks:
        raise ValueError(f"{path}: no audio decoded")
    return audio.repair_clip(np.concatenate(chunks).astype(np.float64))


def static_fill(n: int, seed: int = 0, db: float = STATIC_DB) -> np.ndarray:
    """``n`` samples of quiet hiss. Same seed, same hiss."""
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(n) * (10.0 ** (db / 20.0))
    ramp = max(1, min(n, int(RATE * STATIC_RAMP_S)))
    noise[:ramp] *= np.linspace(0.0, 1.0, ramp)
    return noise


def pad_static(x: np.ndarray, min_s: float = MIN_S, seed: int = 0) -> np.ndarray:
    """Put quiet static after a short clip until it reaches ``min_s`` seconds.

    A clip that is long enough comes back unchanged.
    """
    clip = np.asarray(x, dtype=np.float64)
    want = int(round(min_s * RATE))
    if len(clip) >= want:
        return clip
    return np.concatenate([clip, static_fill(want - len(clip), seed)])


def seed_for(name: str) -> int:
    """A stable seed from a file name, so a re-run gives the same hiss."""
    return int(hashlib.sha1(name.encode("utf-8")).hexdigest()[:8], 16)


def write_wav(path: Path, x: np.ndarray, rate: int = RATE) -> None:
    """Write mono 16-bit WAV. 16-bit is what a phone call gives us anyway."""
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(x, dtype=np.float32), rate, subtype="PCM_16")


# --- 3. plan the names ---------------------------------------------------


@dataclass
class Planned:
    """One clip: where it is now, where it goes, and what we read from the name."""

    source: Path
    speaker: str
    language: str
    scenario: str
    needs_human: str
    take: int = 1
    promise: str = ""
    note: str = ""
    duration_s: float = 0.0

    @property
    def name(self) -> str:
        return f"rp_{self.speaker}_{self.language}_{self.scenario}_{self.take}.wav"

    def as_dict(self, wrote: str | None = None) -> dict[str, object]:
        out: dict[str, object] = {
            "source": str(self.source),
            "file": wrote or self.name,
            "speaker": self.speaker,
            "language": self.language,
            "scenario": self.scenario,
            "needs_human": self.needs_human,
            "duration_s": round(self.duration_s, 2),
        }
        if self.promise:
            out["promise"] = self.promise
        if self.note:
            out["note"] = self.note
        return out


def audio_files(folder: str | Path) -> list[Path]:
    """Every audio file under ``folder``, in a stable order."""
    root = Path(folder)
    found = [p for p in root.rglob("*") if p.suffix.lower() in AUDIO_SUFFIXES and p.is_file()]
    return sorted(found, key=lambda p: (str(p.parent).lower(), p.name.lower()))


def plan(folder: str | Path) -> tuple[list[Planned], list[str]]:
    """Work out the name for each file. Reads the audio for the duration only.

    Returns the clips to write, and a list of files that could not be placed.
    A file that already carries the right name keeps its take.
    """
    planned: list[Planned] = []
    unread: list[str] = []
    used: set[str] = set()

    for path in audio_files(folder):
        where = f"{path.parent.name} {path.stem}"  # folder and file, both can hold the id
        clean = canonical(path)
        if clean:
            # The file already follows the guide, so keep its name as it is.
            speaker, language, scenario, take = clean
        else:
            speaker = find_speaker(where)
            script = find_script(where)
            scenario = find_scenario(path.stem) or find_scenario(path.parent.name)
            if scenario is None and script is not None and speaker is not None:
                scenario = scenario_for(script[0], speaker)
            language = find_language(where, script[1] if script else "en")
            take = 0

        if speaker is None or scenario is None:
            reason = "no speaker" if speaker is None else "no script name or number"
            unread.append(f"{path}: {reason}")
            continue
        if not allowed(speaker, scenario):
            unread.append(f"{path}: {scenario} is s03 only")
            continue
        if scenario in EXTRAS and language != "en":
            unread.append(f"{path}: {scenario} is English only")
            continue
        if take == 0:
            take = 1
            while f"rp_{speaker}_{language}_{scenario}_{take}.wav" in used:
                take += 1
        used.add(f"rp_{speaker}_{language}_{scenario}_{take}.wav")

        clip = Planned(
            source=path,
            speaker=speaker,
            language=language,
            scenario=scenario,
            needs_human=needs_human(scenario),
            take=take,
            promise=PROMISE.get(speaker, "") if scenario == "promise" else "",
        )
        try:
            x = read_any(path)
            clip.duration_s = len(x) / RATE
            if clip.duration_s < MIN_S:
                clip.note = f"short: {clip.duration_s:.0f} s is under {MIN_S:.0f} s"
            elif clip.duration_s > MAX_S:
                clip.note = f"long: {clip.duration_s:.0f} s is over {MAX_S:.0f} s"
        except Exception as exc:  # a broken file must not stop the batch
            clip.note = f"cannot read: {exc}"
            unread.append(f"{path}: cannot read the audio")
        planned.append(clip)

    return planned, unread


def expected(speaker: str) -> list[tuple[str, str]]:
    """The (language, scenario) pairs one speaker must deliver, from the guide."""
    pairs = [(lang, name) for name in NAMES for lang in ("en", "hi")]
    if speaker in EXTRA_SPEAKERS:
        pairs += [("en", name) for name in EXTRAS]
    return pairs


def summary(planned: list[Planned]) -> dict[str, object]:
    """Counts per speaker, and whether each speaker delivered every script."""
    per_speaker: dict[str, dict[str, object]] = {}
    for clip in planned:
        entry = per_speaker.setdefault(clip.speaker, {"clips": 0, "pairs": set()})
        entry["clips"] = int(entry["clips"]) + 1
        entry["pairs"].add((clip.language, clip.scenario))  # type: ignore[union-attr]

    out: dict[str, object] = {}
    for speaker, entry in sorted(per_speaker.items()):
        pairs = entry["pairs"]  # type: ignore[assignment]
        want = expected(speaker)
        out[speaker] = {
            "clips": entry["clips"],
            "wanted": len(want),
            "complete": all(pair in pairs for pair in want),
        }
    return {"total": len(planned), "expected_per_speaker": CLIPS_PER_SPEAKER, "speakers": out}


def missing(planned: list[Planned], speakers: tuple[str, ...] = SPEAKERS) -> list[str]:
    """The clips that no file in this batch covers, as ``s01 en rising``.

    Extra clips count only for s03, so s01 never shows a missing bad_line.
    """
    have = {(clip.speaker, clip.language, clip.scenario) for clip in planned}
    return [
        f"{speaker} {lang} {scenario}"
        for speaker in speakers
        for lang, scenario in expected(speaker)
        if (speaker, lang, scenario) not in have
    ]


# --- 4. command line -----------------------------------------------------


def run(
    folder: str | Path, out_dir: Path = OUT_DIR, write: bool = False, pad: bool = False
) -> int:
    planned, unread = plan(folder)
    wrote: list[str] = []
    for clip in planned:
        target = Path(out_dir) / clip.name
        if write:
            try:
                x = read_any(clip.source)
                if pad and len(x) < MIN_S * RATE:
                    short_s = len(x) / RATE
                    x = pad_static(x, MIN_S, seed=seed_for(clip.name))
                    clip.note = (
                        f"padded: {short_s:.0f} s clip + {(len(x) / RATE) - short_s:.1f} s of static"
                    )
                    clip.duration_s = len(x) / RATE
                write_wav(target, x)
                wrote.append(str(target))
            except Exception as exc:
                unread.append(f"{clip.source}: {exc}")
                print(json.dumps(clip.as_dict()), flush=True)
                continue
        print(json.dumps(clip.as_dict(wrote=str(target) if write else None)), flush=True)

    print(json.dumps({"summary": summary(planned)}, ensure_ascii=False))
    gaps = missing(planned)
    if gaps:
        print(json.dumps({"missing": gaps}, ensure_ascii=False))
    if unread:
        print(json.dumps({"unread": unread}, ensure_ascii=False))
    if write:
        print(json.dumps({"wrote": len(wrote), "folder": str(out_dir)}))
    else:
        print(json.dumps({"dry_run": True, "hint": "add --write to convert and copy"}))
    return 0 if planned else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m groutx.roleplay")
    parser.add_argument("folder", help="the folder you downloaded from the team drive")
    parser.add_argument("--write", action="store_true", help="convert and copy the clips")
    parser.add_argument("--out", default=str(OUT_DIR), help=f"where to write (default {OUT_DIR})")
    parser.add_argument(
        "--pad",
        action="store_true",
        help=f"fill a clip under {MIN_S:.0f} s with quiet static, up to {MIN_S:.0f} s",
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    return run(args.folder, out_dir=Path(args.out), write=args.write, pad=args.pad)


if __name__ == "__main__":
    raise SystemExit(main())
