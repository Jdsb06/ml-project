"""Execute each notebook top to bottom in a fresh kernel from this Python environment."""

import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
KERNEL = "morpheus-audit"


def kernel_command():
    """Use the project's interpreter and avoid host-specific IPython startup hooks."""
    return [sys.executable, "-m", "ipykernel_launcher",
            "--IPKernelApp.kernel_class=ipykernel.ipkernel.IPythonKernel",
            "--IPKernelApp.extensions=[]", "--IPKernelApp.extra_extensions=[]",
            "--IPKernelApp.exec_files=[]", "--IPKernelApp.exec_lines=[]", "-f", "{connection_file}"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebooks", type=Path, nargs="+")
    parser.add_argument("--timeout", type=int, default=20_000, help="Per-cell timeout, in seconds")
    parser.add_argument("--inplace", action="store_true", help="Replace the input notebook with the executed copy")
    parser.add_argument("--out", type=Path, default=ROOT / ".benchmark_runs/executed")
    args = parser.parse_args()

    with TemporaryDirectory(prefix="morpheus-kernel-") as location:
        isolation = Path(location)
        spec = isolation / "kernels" / KERNEL
        spec.mkdir(parents=True)
        (spec / "kernel.json").write_text(json.dumps({
            "argv": kernel_command(),
            "display_name": "Morpheus pinned Python", "language": "python",
        }), encoding="utf-8")
        environment = {
            **os.environ, "JUPYTER_CONFIG_DIR": str(isolation / "config"),
            "JUPYTER_PATH": str(isolation), "JUPYTER_RUNTIME_DIR": str(isolation / "runtime"),
            "IPYTHONDIR": str(isolation / "ipython"),
        }
        for name in ("JUPYTER_CONFIG_DIR", "JUPYTER_RUNTIME_DIR", "IPYTHONDIR"):
            Path(environment[name]).mkdir()
        os.environ.update(environment)

        for path in args.notebooks:
            path = path.resolve()
            target = path if args.inplace else args.out / path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            notebook = nbformat.read(path, as_version=4)
            print(f"Executing {path.name} in {sys.executable}", flush=True)
            NotebookClient(notebook, timeout=args.timeout, kernel_name=KERNEL,
                           resources={"metadata": {"path": str(path.parent)}}).execute()
            nbformat.write(notebook, target)
            print(f"Completed {target}", flush=True)


if __name__ == "__main__":
    main()
