"""C2 entry point named by the plan: build data/manifest.csv.

The real code lives in ``groutx/manifest.py``, so the tests can import it.
This file only calls it.

    python eval/build_manifest.py            # write the table and print counts
    python eval/build_manifest.py --dry-run  # print the counts only
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from groutx.manifest import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
