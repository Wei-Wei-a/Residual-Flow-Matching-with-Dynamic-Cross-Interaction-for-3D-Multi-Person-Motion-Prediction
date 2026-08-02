"""Run the 3DPW-only source tree without renaming it to ``src``.

Example:

    python src_final/run_experiment.py \\
        baseline_3dpw_new_arch.train_rc \\
        --data-root /path/to/3dpw-data \\
        --test-tensor /path/to/3dpw-test.pt \\
        --device cuda:0
"""

from pathlib import Path
import importlib
import runpy
import sys


def main():
    if len(sys.argv) < 2:
        raise SystemExit(
            "usage: run_experiment.py <module-under-src_final> [args...]"
        )
    tree_name = Path(__file__).resolve().parent.name
    repo_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repo_root))
    source_package = importlib.import_module(tree_name)
    sys.modules["src"] = source_package
    module = f"{tree_name}.{sys.argv[1]}"
    sys.argv = [module, *sys.argv[2:]]
    runpy.run_module(module, run_name="__main__")


if __name__ == "__main__":
    main()
