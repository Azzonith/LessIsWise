"""Download public data into a local cache. Never execute dataset code."""

import gzip
import hashlib
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

DIRECTORY = Path(__file__).resolve().parents[2] / "benchmark-results" / "cross-domain"
LOCK = Path(__file__).with_name("sources.json")
SOURCES = json.loads(LOCK.read_bytes())
PAGES = {
    k: v
    for k, v in SOURCES.items()
    if urlsplit(v["url"]).hostname == "datasets-server.huggingface.co"
}


def fetch(url):
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=100) as response:
                data = response.read()
                if response.headers.get("Content-Encoding") == "gzip":
                    data = gzip.decompress(data)
                return data
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt == 4 or getattr(exc, "code", None) in (401, 403, 404):
                raise
            time.sleep(2**attempt * 3)
    raise RuntimeError(url)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def download(name, url):
    data = fetch(url)
    if name in PAGES or urlsplit(url).hostname == "datasets-server.huggingface.co":
        rows = json.loads(data)["rows"]
        params = parse_qs(urlsplit(url).query)
        offset, n = int(params["offset"][0]), int(params["length"][0])
        if [r["row_idx"] for r in rows] != list(range(offset, offset + n)):
            raise ValueError(f"{name}: mismatched row indices")
        if any(r["truncated_cells"] for r in rows):
            raise ValueError(f"{name}: truncated dataset page")
        return canonical([r["row"] for r in rows])
    if name.startswith("support"):
        items = json.loads(data)["items"]
        return canonical(
            sorted(
                [
                    {
                        k: r[k]
                        for k in ("question_id", "answer_id", "accepted_answer_id", "body", "title")
                        if k in r
                    }
                    for r in items
                ],
                key=lambda r: (r["question_id"], r.get("answer_id", 0)),
            )
        )
    return data


def prepare(directory, sources=None):
    root = directory / "raw"
    root.mkdir(exist_ok=True, parents=True)
    for name, item in (SOURCES if sources is None else sources).items():
        path = root / name
        data = path.read_bytes() if path.exists() else download(name, item["url"])
        if digest(data) != item["sha256"]:
            raise ValueError(f"{name}: source changed, refusing an unpaired run")
        if not path.exists():
            path.write_bytes(data)
    return root
