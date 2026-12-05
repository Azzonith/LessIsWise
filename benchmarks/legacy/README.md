# Historical local-model comparisons

These profiles and adapters reproduce Decider 4B and llama.cpp comparison runs. The wheel ships the Flash v1.3 runtime for local inference. Published results and benchmark datasets live alongside the current Flash regression suite.

To reproduce the shared 4B comparison on Windows, install the pinned profile from the repository root and start its benchmark worker.

~~~powershell
uv run python scripts/install_local.py --profile benchmarks/legacy/decider-4b-shared-profile.json
powershell -NoProfile -ExecutionPolicy Bypass -File benchmarks/legacy/native-server.ps1
~~~

The single-prompt and GGUF comparison tools are also benchmark-only. The Jev adapter remains available through `benchmarks.run --provider jev` for comparisons. See the [historical native scheduling](../../docs/NATIVE_GROUPS.md) and [model results](../MODEL_COMPARISON.md).
