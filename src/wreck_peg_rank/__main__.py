"""Module entrypoint for `python3 -m wreck_peg_rank`."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
