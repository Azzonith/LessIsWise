"""Install the pinned native Flash v1.3 checkpoint for isolated scoring."""

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

from scripts.install_local import download

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_V13 = ROOT / ".tools/model-reference/pplx-flash-v1.3"
BASE_V13 = "perplexity-ai/pplx-decider-flash-v1.3/resolve/3df8d577c17facbdc995536bfb65785f1582a1e6"


def fetch_reference(base: str, directory: Path, files: list[str]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(base + "release-manifest.json", timeout=30) as response:
        manifest = json.load(response)
    for name in files:
        expected = manifest["files"][name]
        target = directory / name
        if (
            target.exists()
            and hashlib.sha256(target.read_bytes()).hexdigest() == expected["sha256"]
        ):
            continue
        with urllib.request.urlopen(base + name, timeout=45) as response:
            data = response.read(expected["bytes"] + 1)
        if len(data) != expected["bytes"] or hashlib.sha256(data).hexdigest() != expected["sha256"]:
            raise ValueError(f"Published checksum mismatch for {name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


def setup_v13_isolated() -> None:
    base = f"https://huggingface.co/{BASE_V13}/"
    fetch_reference(
        base,
        REFERENCE_V13,
        [
            "chat_template.jinja",
            "config.json",
            "decision_config.json",
            "joint_config.json",
            "model.safetensors.index.json",
            "processor_config.json",
            "readout.safetensors",
            "tokenizer_config.json",
            *[
                f"source/src/pplx_decider/{name}.py"
                for name in ("__init__", "fast", "locate", "model", "protocol", "types")
            ],
        ],
    )
    # The Hub revision fixed the tokenizer after calculating the manifest hashes.
    files = [
        (
            "tokenizer.json",
            "a5cd9732badce41de57e6efce8302930ded1c1188c5f81feb2bd6c24c4a1941f",
            19989339,
        ),
        (
            "model-00001-of-00002.safetensors",
            "0048d1ddf2c5754fc05540fccdbc4ac50407e5cf14a35326be01cac0756b4de6",
            4972946624,
        ),
        (
            "model-00002-of-00002.safetensors",
            "40e0c0ccb3248a59db0724ffd1ad1c81fc935d9f474e6fd52e9df32af4690608",
            4105669472,
        ),
    ]
    for name, digest, size in files:
        download(base + name, REFERENCE_V13 / name, digest, size)
    print("Verified the native Flash v1.3 checkpoint for isolated scoring.")


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    setup_v13_isolated()


if __name__ == "__main__":
    main()
