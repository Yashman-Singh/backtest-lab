"""Hygiene rule (spec.md §6.1 #1): no shuffling in train/test splits.

This test grep-asserts that nothing under `app/` reaches for a shuffled
split. It catches the most common footgun (`train_test_split(shuffle=True)`)
and the bare `np.random.shuffle` on a price series.

Walk-forward optimisation lands in Phase 4; this guardrail ships in Phase 1
so that any later code that introduces a shuffle has to actively edit the
list of allowed exceptions, making the choice visible in a PR diff.
"""

from __future__ import annotations

import re
from pathlib import Path

FORBIDDEN_PATTERNS = (
    re.compile(r"shuffle\s*=\s*True"),
    re.compile(r"\bnp\.random\.shuffle\b"),
    re.compile(r"\brandom\.shuffle\b"),
    re.compile(r"DataFrame\.sample\([^)]*frac\s*=\s*1"),
)


def _iter_python_files(root: Path) -> list[Path]:
    return [
        p for p in root.rglob("*.py") if "__pycache__" not in p.parts and ".venv" not in p.parts
    ]


def test_no_shuffled_splits_in_app_code(repo_root: str) -> None:
    app_dir = Path(repo_root) / "app"
    offenders: list[str] = []
    for path in _iter_python_files(app_dir):
        text = path.read_text()
        for pattern in FORBIDDEN_PATTERNS:
            if pattern.search(text):
                offenders.append(f"{path}: {pattern.pattern}")
    assert not offenders, (
        "Time-aware splits only — found shuffle-style patterns:\n  " + "\n  ".join(offenders)
    )
