from pathlib import Path
import shutil
import sys


def main() -> int:
    project_root = Path(__file__).resolve().parent
    results_dir = project_root / "original-datasets"

    try:
        if results_dir.is_symlink() or results_dir.resolve() != results_dir:
            raise ValueError("The results folder points to a different location.")

        if not results_dir.exists():
            print("No Layer 0 results folder found.")
            return 0

        if not results_dir.is_dir():
            raise ValueError("The results path is not a folder.")

        shutil.rmtree(results_dir)
        print(f"Deleted Layer 0 results: {results_dir}")
        return 0
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
