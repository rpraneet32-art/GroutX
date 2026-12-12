"""Test settings for the whole repo (task B1, step 4).

    pytest                 # fake rows from groutx.stub (the default)
    pytest --rows real     # rows from A's trained model, groutx.heads.RealRows

Any test that asks for the ``row_source`` fixture runs on whichever is chosen.
Both offer the same method, ``rows_from_file(path)``.
"""

import sys
from pathlib import Path

import pytest

# Put the repository root on sys.path so `import groutx` works from tests.
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def pytest_addoption(parser):
    parser.addoption(
        "--rows",
        default="stub",
        choices=["stub", "real"],
        help="where rows come from: stub (fake rows) or real (A's model)",
    )


@pytest.fixture
def row_source(request):
    if request.config.getoption("--rows") == "real":
        try:
            from groutx.heads import RealRows
        except ImportError as exc:
            pytest.fail(f"--rows real needs groutx.heads.RealRows (task A, module 2.2): {exc}")
        # Tests that score must say so; without CONFIRMED there are zero rows.
        return RealRows(consent_response="CONFIRMED")
    from groutx.stub import StubRows

    return StubRows()
