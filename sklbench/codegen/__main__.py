"""Writes the stand-alone script of benchmark cases.

    python -m sklbench.codegen --record results/records/NAME.json
    python -m sklbench.codegen --config configs/all_models.py -o scripts/
"""

import argparse
import json
from pathlib import Path
import sys

from ..config import EstimatorCase, load_cases_from_script, validate_case
from ..orchestrator.implementation import _case_basename
from .render import case_facts, render


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m sklbench.codegen")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--record", type=Path, help="result record to render the script of")
    source.add_argument("--config", type=Path, help="config script to render all the cases of")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="file (--record, default: stdout) or directory (--config) to write to",
    )
    args = parser.parse_args()

    if args.record is not None:
        record = json.loads(args.record.read_text(encoding="utf-8"))
        case = validate_case(record["case"])
        # Records from before the scripts have no facts: resolved here, which
        # takes the case's library in the current environment.
        facts = (record.get("script") or {}).get("facts") or case_facts(case)
        script = render(case, facts)
        if args.output is None:
            sys.stdout.write(script)
        else:
            args.output.write_text(script, encoding="utf-8")
        return 0

    if args.output is None:
        parser.error("--config needs an output directory (-o)")
    args.output.mkdir(parents=True, exist_ok=True)
    for case in load_cases_from_script(args.config):
        if not isinstance(case, EstimatorCase):
            continue
        name = _case_basename(case).rsplit("_", 1)[0]
        (args.output / f"{name}.py").write_text(render(case, case_facts(case)), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
