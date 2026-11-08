"""Install the official pinned PPLX GGUF for the isolated Windows GPU benchmark.

Uses the existing b11669 runtime. GGUF metadata extraction uses the repository's
separate gguf-tools interpreter; it does not add dependencies to the application.
"""

import argparse
import hashlib
import json
import subprocess
import urllib.request
from pathlib import Path

from scripts.install_local import download

from .pplx_flash import MODEL, REFERENCE, ROOT

REPOSITORY = "perplexity-ai/pplx-decider-flash-gguf-v1.2"
REVISION = "2514d5f0b7fbbe1ee1bfec9ffb5801a60289b4cc"
BASE_REVISION = "9ff7cf9838e59df461c276b7699d56b244d2af58"
SHA256 = "ffb27ade8976765b0e6943a0b7f5f3fd0f7042d45ad90256a76d608bcd3942c2"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gguf-python", type=Path, default=ROOT / ".tools/gguf-tools/Scripts/python.exe"
    )
    args = parser.parse_args()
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
    REFERENCE.mkdir(parents=True, exist_ok=True)
    base = (
        "https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.2/resolve/"
        + BASE_REVISION
        + "/"
    )
    with urllib.request.urlopen(base + "release-manifest.json", timeout=30) as response:
        manifest = json.load(response)
    files = [
        "decision_config.json",
        "joint_config.json",
        "chat_template.jinja",
        "tokenizer_config.json",
        "tokenizer.json",
        "readout.safetensors",
    ]
    for name in files:
        expected = manifest["files"][name]
        target = REFERENCE / name
        if (
            target.exists()
            and hashlib.sha256(target.read_bytes()).hexdigest() == expected["sha256"]
        ):
            continue
        with urllib.request.urlopen(base + name, timeout=45) as response:
            data = response.read(expected["bytes"] + 1)
        if len(data) != expected["bytes"] or hashlib.sha256(data).hexdigest() != expected["sha256"]:
            raise ValueError(f"Published checksum mismatch for {name}")
        target.write_bytes(data)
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
