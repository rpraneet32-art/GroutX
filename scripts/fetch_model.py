"""Put the XLS-R 300M weights in `models/xlsr/` (work unit A1).

`models/` is ignored by git, so a fresh clone has no weights. Run this once:

    python scripts/fetch_model.py             # copy from the local cache
    python scripts/fetch_model.py --download  # use the network if the cache is empty

The model name, the folder and the file names come from `groutx.encoder`, so
this script and the encoder cannot disagree. The encoder reads the folder with
the network off, so the venue needs no cache and no Wi-Fi. A test skips while
the folder is empty and says to run this script.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from groutx.encoder import MODEL_DIR, MODEL_FILES, MODEL_ID, WEIGHT_FILES

TARGET = MODEL_DIR
PATTERNS = MODEL_FILES
WEIGHTS = WEIGHT_FILES


def has_weights(folder: Path) -> bool:
    """True when the folder holds a config and at least one weight file."""
    if not (folder / "config.json").is_file():
        return False
    return any(any(folder.glob(pattern)) for pattern in WEIGHTS)


def copy_files(snapshot: Path, target: Path) -> int:
    """Copy the named files from one snapshot folder. Return how many."""
    target.mkdir(parents=True, exist_ok=True)
    copied = 0
    for pattern in PATTERNS:
        for src in snapshot.glob(pattern):
            if src.is_file():
                shutil.copy2(src.resolve(), target / src.name)
                copied += 1
    return copied


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Copy XLS-R 300M into models/xlsr/")
    parser.add_argument(
        "--download",
        action="store_true",
        help="use the network when the local cache does not have the model",
    )
    args = parser.parse_args(argv)

    if has_weights(TARGET):
        print(f"already there: {TARGET}")
        return 0

    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        snapshot = Path(
            snapshot_download(MODEL_ID, allow_patterns=PATTERNS, local_files_only=True)
        )
    except LocalEntryNotFoundError:
        if not args.download:
            print(
                f"{MODEL_ID} is not in the local cache.\n"
                f"Run this again with --download when you have internet.",
                file=sys.stderr,
            )
            return 1
        print(f"downloading {MODEL_ID} (about 1.3 GB) ...")
        snapshot = Path(
            snapshot_download(MODEL_ID, allow_patterns=PATTERNS, local_files_only=False)
        )

    print(f"copying from {snapshot}")
    copy_files(snapshot, TARGET)

    if not has_weights(TARGET):
        print(f"copy finished but {TARGET} has no weights", file=sys.stderr)
        return 1

    size = sum(p.stat().st_size for p in TARGET.rglob("*") if p.is_file())
    print(f"ready: {TARGET} ({size / 1e9:.2f} GB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
