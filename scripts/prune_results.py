"""Lists the files of `results/` that no record refers to anymore: saved
scripts, software and hardware environments. Deletes them with `--delete`.

    pixi run -e reporting python scripts/prune_results.py
    pixi run -e reporting python scripts/prune_results.py --delete

The records must be fetched from Git LFS (`git lfs pull`).
"""

import argparse
import json
from pathlib import Path

from sklbench.reporting.matching import HARDWARE_HASH_ALIASES


def dangling_files(results_dir: Path) -> list[Path]:
    used = {"scripts": set(), "software-envs": set(), "hardware-envs": set()}
    for record_path in (results_dir / "records").glob("*.json"):
        content = record_path.read_text(encoding="utf-8")
        if content.startswith("version https://git-lfs.github.com/spec/"):
            raise SystemExit(f"{record_path} is an unfetched Git LFS pointer: run `git lfs pull`.")
        record = json.loads(content)
        used["software-envs"].add(record["software_hash"])
        used["hardware-envs"].add(record["hardware_hash"])
        if record.get("script"):
            used["scripts"].add(record["script"]["sha256"])
    # The dashboards read the environment an alias points to.
    used["hardware-envs"].update(
        target for alias, target in HARDWARE_HASH_ALIASES.items() if alias in used["hardware-envs"]
    )
    if not used["software-envs"]:
        raise SystemExit(f"No record in {results_dir / 'records'}.")
    return sorted(
        path
        for directory, names in used.items()
        for path in (results_dir / directory).glob("*.*")
        if path.stem not in names
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--delete", action="store_true", help="delete the files listed")
    args = parser.parse_args()

    paths = dangling_files(args.results_dir)
    for path in paths:
        print(path)
        if args.delete:
            path.unlink()
    print(f"{len(paths)} files {'deleted' if args.delete else 'to delete (pass --delete)'}")


if __name__ == "__main__":
    main()
