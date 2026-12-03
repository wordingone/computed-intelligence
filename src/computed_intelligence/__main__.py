"""Allow `python -m computed_intelligence` execution."""

import sys

from computed_intelligence.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
