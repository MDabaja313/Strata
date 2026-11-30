"""Entry point so explicit commands run as ``python -m strata``."""

from __future__ import annotations

from strata.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
