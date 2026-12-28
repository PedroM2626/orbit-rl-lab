"""Rebuild one validated private level copy without running a search or training."""
import argparse
from pathlib import Path

from fit_transfer_physics import export_profile


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report_path", type=Path)
    parser.add_argument("level", type=Path)
    parser.add_argument("output", type=Path)
    export_profile(**vars(parser.parse_args()))
