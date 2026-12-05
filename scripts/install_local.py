"""Install pinned portable Windows llama.cpp and a Qwen-based decision model."""

import argparse
import hashlib
import json
import os
import stat
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / ".tools"


def contained_path(relative: str) -> Path:
    path = (ROOT / relative).resolve()
    if not path.is_relative_to(TOOLS.resolve()):
        raise ValueError("Runtime files must stay inside this project's .tools directory.")
    return path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, destination: Path, digest: str, size: int) -> None:
    if destination.exists() and destination.stat().st_size == size:
        if sha256_file(destination) == digest:
            print(f"Verified existing {destination.name}", flush=True)
            return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".part")
    if not temporary.resolve().is_relative_to(TOOLS.resolve()):
        raise ValueError("Temporary file is outside the installation directory.")
    print(f"Downloading {destination.name} ({size / 1024**2:.1f} MiB)", flush=True)
    request = urllib.request.Request(url, headers={"User-Agent": "LessIsWise-local-setup/0.1"})
    digest_state = hashlib.sha256()
    count = 0
    next_progress = 64 * 1024 * 1024
    with urllib.request.urlopen(request, timeout=45) as response, temporary.open("wb") as stream:
        while chunk := response.read(4 * 1024 * 1024):
            count += len(chunk)
            if count > size:
                raise ValueError("Download exceeds the pinned size.")
            stream.write(chunk)
            digest_state.update(chunk)
            if count >= next_progress:
                print(f"  {count / 1024**2:.0f} / {size / 1024**2:.0f} MiB", flush=True)
                next_progress += 64 * 1024 * 1024
    if count != size or digest_state.hexdigest() != digest:
        raise ValueError("Download does not match the pinned size and SHA-256.")
    temporary.replace(destination)
    print(f"Verified {destination.name}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=ROOT / "local/qa-reader-profile.json")
    args = parser.parse_args()
    if os.name != "nt":
        raise SystemExit("This pinned runtime profile targets Windows x64.")
    profile = json.loads(args.profile.read_text(encoding="utf-8"))
    runtime, model = profile["runtime"], profile["model"]
    archive_path = contained_path(".tools/downloads/llama-b11669-vulkan-x64.zip")
    download(runtime["url"], archive_path, runtime["sha256"], runtime["size"])
    runtime_directory = contained_path(runtime["directory"])
    runtime_directory.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        for item in archive.infolist():
            output = (runtime_directory / item.filename).resolve()
            if not output.is_relative_to(runtime_directory.resolve()) or stat.S_ISLNK(
                item.external_attr >> 16
            ):
                raise ValueError("Archive contains an unsafe extraction path.")
        for item in archive.infolist():
            output = (runtime_directory / item.filename).resolve()
            if output.is_file() and output.stat().st_size == item.file_size:
                with archive.open(item) as contents:
                    expected = hashlib.file_digest(contents, "sha256").hexdigest()
                if sha256_file(output) == expected:
                    continue
            try:
                archive.extract(item, runtime_directory)
            except PermissionError:
                raise SystemExit(
                    "Stop the local server before replacing runtime files: "
                    "powershell -File scripts/local-server.ps1 -Action Stop"
                ) from None
    print(f"Installed runtime in {runtime_directory}", flush=True)
    download(model["url"], contained_path(model["path"]), model["sha256"], model["size"])
    print("Portable runtime and decision model installation complete.", flush=True)


if __name__ == "__main__":
    main()
