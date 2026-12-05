"""Install the pinned Flash v1.3 checkpoint or a historical GGUF benchmark control.

Flash v1.2 uses the existing b11669 runtime and gguf-tools metadata extraction.
Flash v1.3 uses Perplexity's native checkpoint in isolated mode. The separate
GGUF control installs its b12359 runtime independently.
"""

import argparse
import hashlib
import json
import subprocess
import urllib.request
import zipfile
from pathlib import Path

from scripts.install_local import download

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_V13 = ROOT / ".tools/model-reference/pplx-flash-v1.3"
REPOSITORY = "perplexity-ai/pplx-decider-flash-gguf-v1.2"
REVISION = "2514d5f0b7fbbe1ee1bfec9ffb5801a60289b4cc"
BASE_REVISION = "9ff7cf9838e59df461c276b7699d56b244d2af58"
SHA256 = "ffb27ade8976765b0e6943a0b7f5f3fd0f7042d45ad90256a76d608bcd3942c2"
GGUF_V13 = "vblanco/pplx-decider-flash-v1.3-GGUF/resolve/27e8d8ea49ae1fe8400b379ee3c5e6552a53e954"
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


def setup_v13_gguf() -> None:
    from .pplx_flash_v13 import MODEL_V13, FlashV13Native

    runtime = FlashV13Native.runtime
    archive_name = f"llama-{runtime.name}-bin-win-vulkan-x64.zip"
    archive_path = ROOT / ".tools/downloads" / archive_name
    download(
        f"https://github.com/ggml-org/llama.cpp/releases/download/{runtime.name}/{archive_name}",
        archive_path,
        "e8d18c6e4210cca87e7307c2ea78363ac8d158e4e1397358ec96ab70b53a0d5e",
        38090643,
    )
    if not (runtime / "llama.dll").is_file() or not (runtime / "ggml-vulkan.dll").is_file():
        with zipfile.ZipFile(archive_path) as archive:
            archive.extractall(runtime)
    download(
        f"https://huggingface.co/{GGUF_V13}/{MODEL_V13.name}",
        MODEL_V13,
        "a0c9fcc1b65fdc0fb3c8c24a674b4d53f817554862673c640c7c56e2369d3293",
        5157833856,
    )
    fetch_reference(
        f"https://huggingface.co/{BASE_V13}/",
        REFERENCE_V13,
        ["joint_config.json", "decision_config.json", "tokenizer_config.json"],
    )
    print("Flash v1.3 Q8 GGUF and Vulkan runtime verified.")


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=["1.2", "1.3"], default="1.3")
    parser.add_argument("--separate-gguf", action="store_true")
    parser.add_argument(
        "--gguf-python", type=Path, default=ROOT / ".tools/gguf-tools/Scripts/python.exe"
    )
    args = parser.parse_args()
    if args.version == "1.3":
        setup = setup_v13_gguf if args.separate_gguf else setup_v13_isolated
        setup()
        return
    if args.separate_gguf:
        parser.error("The separate GGUF control is for Flash v1.3.")
    from .pplx_flash import MODEL, REFERENCE

    if not args.gguf_python.is_file():
        parser.error("Provide an isolated Python interpreter with gguf==0.19.0 installed.")
    if not (ROOT / ".tools/llama.cpp/b11669/llama.dll").is_file():
        parser.error("Install the pinned local llama.cpp runtime first.")
    download(
        f"https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/{MODEL.name}?download=true",
        MODEL,
        SHA256,
        5157837472,
    )
    fetch_reference(
        f"https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.2/resolve/{BASE_REVISION}/",
        REFERENCE,
        [
            "decision_config.json",
            "joint_config.json",
            "chat_template.jinja",
            "tokenizer_config.json",
            "tokenizer.json",
            "readout.safetensors",
        ],
    )
    script = (
        "import gguf,json,sys; from pathlib import Path; "
        "reader=gguf.GGUFReader(sys.argv[1]); "
        "data={k:f.contents() for k,f in reader.fields.items() "
        "if k.startswith('pplx_decider.') or k=='qwen35.attention.causal'}; "
        "Path(sys.argv[2]).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')"
    )
    subprocess.run(
        [str(args.gguf_python), "-c", script, str(MODEL), str(REFERENCE / "gguf-metadata.json")],
        check=True,
    )
    (REFERENCE / "provenance.json").write_text(
        json.dumps(
            {
                "repository": REPOSITORY,
                "revision": REVISION,
                "sha256": SHA256,
                "base_revision": BASE_REVISION,
                "runtime": "llama.cpp b11669",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("Official PPLX Flash Q8 GGUF verified; benchmark setup complete.")


if __name__ == "__main__":
    main()
