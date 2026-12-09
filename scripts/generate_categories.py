"""Backward-compatible wrapper for the two-stage generation + validation pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import generate_categories
import validate_categories


def main() -> int:
    gen_rc = generate_categories.main(["--generate-new"])
    if gen_rc != 0:
        return gen_rc
    return validate_categories.main(["--merge-generated", "--report"])


if __name__ == "__main__":
    raise SystemExit(main())
