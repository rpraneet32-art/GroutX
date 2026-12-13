"""One-off: put two late clips in the guide's name form, and set every take to 1.

    python scripts/normalize_takes.py            # show the plan
    python scripts/normalize_takes.py --write    # rename the files

Two changes:
    rp_s03_en_badline_1.wav -> rp_s03_en_bad_line_1.wav   (the guide's word has a _)
    rp_s05_*_5.wav          -> rp_s05_*_1.wav             (one take per script)
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "recordings" / "GroutX-20261213T111106Z-1-001" / "GroutX"


def changes() -> list[tuple[Path, Path]]:
    out: list[tuple[Path, Path]] = []
    for path in sorted(SRC.rglob("*.wav")):
        stem = path.stem
        new = stem.replace("_badline_", "_bad_line_")
        found = re.match(r"^(rp_s\d\d_(?:en|hi)_[a-z_]+)_\d+$", new)
        if found:
            new = f"{found.group(1)}_1"
        if new != stem:
            out.append((path, path.with_name(new + path.suffix)))
    return out


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    write = "--write" in args
    plan = changes()
    for src, dst in plan:
        print(f"{src.relative_to(ROOT)} -> {dst.name}")
        if write:
            if dst.exists():
                print(f"  skip: {dst.name} is there already")
                continue
            src.rename(dst)
    print(f"{len(plan)} renames" + (" done" if write else " planned; add --write"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
