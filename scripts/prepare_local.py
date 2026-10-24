# /// script
# requires-python = ">=3.14"
# dependencies = ["gguf==0.19.0"]
# ///
"""Add a Decider prompt to a copy of the GGUF; verify every tensor is unchanged."""

import hashlib
import json
from pathlib import Path

import gguf
from gguf.scripts.gguf_new_metadata import MetadataDetails, copy_with_new_metadata

ROOT = Path(__file__).resolve().parents[1]


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    profile = json.loads((ROOT / "local/llama-profile.json").read_text(encoding="utf-8"))
    model = profile["model"]
    source = (ROOT / model["path"]).resolve()
    destination = (ROOT / model["prepared_path"]).resolve()
    tools = (ROOT / ".tools").resolve()
    if not source.is_relative_to(tools) or not destination.is_relative_to(tools):
        raise ValueError("Model files must stay within .tools.")
    if source == destination:
        raise ValueError("The upstream model must remain separate from the prepared copy.")
    if file_hash(source) != model["sha256"]:
        raise ValueError("Source model does not match the pinned checksum.")
    template = (ROOT / "local/decider-noul.jinja").read_text(encoding="utf-8")
    record_path = destination.with_suffix(".json")
    recipe = {
        "source_sha256": model["sha256"],
        "template_sha256": hashlib.sha256(template.encode()).hexdigest(),
        "readout_temperature": model["readout_temperature"],
        "gguf_version": "0.19.0",
    }
    if destination.exists() and record_path.exists():
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if all(record.get(key) == value for key, value in recipe.items()):
            if file_hash(destination) == record.get("prepared_sha256"):
                print("Verified prepared decision model.")
                return

    reader = gguf.GGUFReader(source)
    architecture = reader.get_field("general.architecture").contents()
    if architecture != "qwen35":
        raise ValueError(f"Unexpected architecture: {architecture}")
    writer = gguf.GGUFWriter(destination, arch=architecture, endianess=reader.endianess)
    metadata = {
        # This selects llama.cpp's letter-logit readout, with our Decider template.
        # The weights remain Mapika Decider, not OpenJev weights.
        "qwen35.decision.type": MetadataDetails(gguf.GGUFValueType.STRING, "openjev"),
        "qwen35.decision.temperature.noul": MetadataDetails(
            gguf.GGUFValueType.FLOAT32, model["readout_temperature"]
        ),
        "tokenizer.chat_template": MetadataDetails(
            gguf.GGUFValueType.STRING, [{"name": "systemone", "template": template}]
        ),
    }
    print("Preparing native noul readout (metadata only).", flush=True)
    copy_with_new_metadata(reader, writer, metadata, [])
    prepared = gguf.GGUFReader(destination)
    if len(reader.tensors) != len(prepared.tensors):
        raise ValueError("Prepared model has a different tensor count.")
    tensor_digest = hashlib.sha256()
    for original, copied in zip(reader.tensors, prepared.tensors, strict=True):
        if (
            original.name != copied.name
            or original.tensor_type != copied.tensor_type
            or original.data.shape != copied.data.shape
            or hashlib.sha256(original.data).digest() != hashlib.sha256(copied.data).digest()
        ):
            raise ValueError(f"Tensor changed during metadata preparation: {original.name}")
        tensor_digest.update(copied.data)
    record_path.write_text(
        json.dumps(
            recipe
            | {
                "prepared_sha256": file_hash(destination),
                "tensor_sha256": tensor_digest.hexdigest(),
                "verified_identical_tensors": len(reader.tensors),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Verified {len(reader.tensors)} unchanged tensors: {destination}")


if __name__ == "__main__":
    main()
