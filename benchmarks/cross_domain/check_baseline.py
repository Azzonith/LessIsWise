"""Run the historical regression suite against the isolated v0.4.0 benchmark wheel."""

import io
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from lessiswise import __version__

from .run import ROOT

BASELINE = "20bbdb20a833a517daa9555b2f3f9edc59080deb"


def main():
    if __version__ != "0.4.0":
        raise SystemExit("Set PYTHONPATH to the isolated v0.4.0 install first.")
    snapshot = subprocess.check_output(
        [
            "git",
            "archive",
            "--format=zip",
            BASELINE,
            "tests",
            "benchmarks",
            "examples",
            "local/qa-reader-profile.json",
        ],
        cwd=ROOT,
    )
    with tempfile.TemporaryDirectory() as work:
        with zipfile.ZipFile(io.BytesIO(snapshot)) as archive:
            archive.extractall(work)
        # Import historical benchmark helpers alongside the tests. Do not copy src.
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(
            str(Path(entry).resolve())
            for entry in env.get("PYTHONPATH", "").split(os.pathsep)
            if entry
        )
        subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "tests"], cwd=work, env=env, check=True
        )


if __name__ == "__main__":
    main()
