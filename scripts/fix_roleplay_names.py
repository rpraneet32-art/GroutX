"""One-off: make the downloaded role-play names follow the recording guide.

Fixes only names. The audio is not touched. Run with --write to rename.

    python scripts/fix_roleplay_names.py FOLDER            # dry run
    python scripts/fix_roleplay_names.py FOLDER --write
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

NAMES = ("calm", "angry", "rising", "distress", "promise")
EXTRAS = ("relative", "bad_line")
FIX_WORD = {"distres": "distress", "clam": "calm"}

# rp_<speaker>_<lang>_<script>_<take>, with a possible doubled .wav
PATTERN = re.compile(r"^rp_(s\d{2})_(en|eng|hi)_([a-z_]+)_(\d+)(?:\.wav)*$", re.IGNORECASE)


def clean_name(path: Path) -> str | None:
    found = PATTERN.match(path.name)
    if not found:
        return None
    speaker, lang, scenario, take = found.groups()
    speaker = speaker.lower()
    lang = "en" if lang.lower() == "eng" else lang.lower()
    scenario = FIX_WORD.get(scenario.lower(), scenario.lower())
    if scenario not in NAMES + EXTRAS:
        return None  # e.g. "vague": a second take, wait for a human
    return f"rp_{speaker}_{lang}_{scenario}_1.wav"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    root = Path(args.folder)
    moves = 0
    for path in sorted(root.rglob("*.wav")):
        new = clean_name(path)
        if new is None or new == path.name:
            continue
        target = path.with_name(new)
        if target.exists():
            print(f"SKIP  {path} -> {new} (target exists)")
            continue
        print(f"{'MOVE ' if args.write else 'PLAN '} {path.relative_to(root)} -> {new}")
        if args.write:
            path.rename(target)
        moves += 1
    print(f"{moves} rename(s){'' if args.write else ' planned; add --write'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
