"""Serve the local LessIsWise UI with Flash v1.3 BF16 isolated inference."""

import argparse
import json
import os
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--device", help="Override the PyTorch device in the profile")
    parser.add_argument("--encoding", default=os.getenv("LESSISWISE_ENCODING"))
    args = parser.parse_args()
    profile = json.loads(args.profile.read_text(encoding="utf-8-sig"))
    runtime = profile["runtime"]
    server = profile["server"]
    if server["host"] != "127.0.0.1":
        parser.error("The Flash UI binds to 127.0.0.1.")

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    import torch
    import uvicorn

    from lessiswise import TargetProfile, TiktokenCounter
    from lessiswise.api import create_app

    device = args.device or runtime["device"]
    properties = torch.cuda.get_device_properties(device)
    if getattr(properties, "gcnArchName", "").split(":", 1)[0] == "gfx1201":
        # Reuse a measured L2-normalization configuration across input lengths.
        os.environ.setdefault("FLA_CONFIG_DIR", str(root / "local/flash-fla-gfx1201"))
        os.environ.setdefault("FLA_CACHE_MODE", "default")
    checkpoint_index = root / profile["model"]["path"]
    app = create_app(
        backend="flash",
        checkpoint=checkpoint_index.parent,
        device=device,
        api_token=os.getenv("LESSISWISE_API_TOKEN"),
        demo_port=server["port"],
        guard_batch_tokens=runtime.get("guard_batch_tokens"),
        target=TargetProfile(TiktokenCounter(args.encoding)) if args.encoding else None,
    )
    uvicorn.run(app, host=server["host"], port=server["port"], workers=1, access_log=False)


if __name__ == "__main__":
    main()
