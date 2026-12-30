from pathlib import Path
import os
import shutil
import sys


def remove_generated_folder(project_root: Path, folder: Path) -> None:
    resolved = folder.resolve()
    if folder.is_symlink() or resolved != folder or not resolved.is_relative_to(project_root) or resolved == project_root:
        raise ValueError(f"Generated folder points to an unsafe location: {folder}")
    if not folder.exists():
        return
    if not folder.is_dir():
        raise ValueError(f"Expected a generated folder: {folder}")
    shutil.rmtree(folder)
    print(f"Deleted: {folder}")


def find_python_caches(project_root: Path):
    excluded = {".git", ".venv", "venv", ".agents", ".codex", "original-datasets"}
    for directory, subdirectories, _ in os.walk(project_root, followlinks=False):
        current = Path(directory)
        for name in subdirectories[:]:
            folder = current / name
            if name in excluded or folder.is_symlink() or folder.resolve() != folder or (folder / "pyvenv.cfg").is_file():
                subdirectories.remove(name)
            elif name == "__pycache__":
                subdirectories.remove(name)
                yield folder


def main() -> int:
    project_root = Path(__file__).resolve().parent
    # Includes all layer results and layer1/pipeline_runs execution logs.
    # Add new generated result locations here as future layers are implemented.
    results_folders = [project_root / "original-datasets"]
    failed = False
    for folder in [*results_folders, *find_python_caches(project_root)]:
        try:
            remove_generated_folder(project_root, folder)
        except (OSError, ValueError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            failed = True
    if not failed:
        print("Generated results and Python caches cleaned up.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
