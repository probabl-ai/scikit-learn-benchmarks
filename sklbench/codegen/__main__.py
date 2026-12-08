"""Writes the stand-alone scripts of the cases of a config.

    python -m sklbench.codegen --config configs/all_models.py -o scripts/
"""

import argparse
from pathlib import Path
import sys

from ..config import load_cases_from_script
from ..orchestrator.implementation import _case_basename
from .render import case_facts, render


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m sklbench.codegen")
    parser.add_argument("--config", type=Path, required=True, help="config script to render all the cases of")
    parser.add_argument("-o", "--output", type=Path, required=True, help="directory to write to")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    for case in load_cases_from_script(args.config):
        name = _case_basename(case).rsplit("_", 1)[0]
        (args.output / f"{name}.py").write_text(render(case, case_facts(case)), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
