"""Loopback worker for the pinned multi-slot native engine; no text generation."""

import argparse
import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from lessiswise.errors import LessIsWiseError

from .native_slots import NativeSlots


def validate_payload(data: Any, model: str, max_slots: int) -> tuple[str, list[dict[str, Any]]]:
    if not isinstance(data, dict) or data.get("model") != model:
        raise ValueError("Model mismatch.")
    context, questions = data.get("context"), data.get("questions")
    if not isinstance(context, str) or not isinstance(questions, list):
        raise ValueError("Context and questions are required.")
    if not 1 <= len(questions) <= max_slots:
        raise ValueError("Slot limit exceeded.")
    ids = set()
    for q in questions:
        if not isinstance(q, dict) or not isinstance(q.get("id"), str) or q["id"] in ids:
            raise ValueError("Invalid question ID.")
        ids.add(q["id"])
        options, temperature = q.get("options"), q.get("temperature")
        if (
            not isinstance(q.get("instructions"), str)
            or not isinstance(options, list)
            or not 2 <= len(options) <= 26
            or any(not isinstance(v, str) or not v.strip() for v in options)
            or len(set(options)) != len(options)
            or not isinstance(temperature, int | float)
            or isinstance(temperature, bool)
            or not math.isfinite(temperature)
            or temperature <= 0
        ):
            raise ValueError("Invalid question schema.")
    return context, questions


class SlotServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port: int, engine: NativeSlots, model: str, api_key: str | None) -> None:
        self.engine, self.model, self.api_key = engine, model, api_key
        self.running = threading.Lock()
        super().__init__(("127.0.0.1", port), SlotHandler)


class SlotHandler(BaseHTTPRequestHandler):
    server: SlotServer

    def handle(self) -> None:
        try:
            super().handle()
        except ConnectionResetError, BrokenPipeError, TimeoutError:
            pass  # A closed health-check/client socket is not a worker failure.

    def log_message(self, format: str, *args: Any) -> None:
        pass  # Input and question text never go into HTTP logs.

    def reply(self, status: int, value: dict[str, Any]) -> None:
        body = json.dumps(value, ensure_ascii=True, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def trusted(self) -> bool:
        if self.headers.get("Origin") is not None or (
            self.server.api_key is not None
            and self.headers.get("Authorization") != "Bearer " + self.server.api_key
        ):
            self.reply(403, {"error": "Forbidden."})
            return False
        return True

    def do_GET(self) -> None:
        if not self.trusted():
            return
        if self.path == "/health":
            self.reply(200, {"status": "ok"})
        elif self.path == "/props":
            self.reply(
                200,
                {
                    "model_alias": self.server.model,
                    "backend": "native-slots-isolated-b11669",
                    "max_slots": self.server.engine.max_slots,
                    "parallel_questions": self.server.engine.parallel_questions,
                    "default_generation_settings": {"n_ctx": self.server.engine.context_size},
                },
            )
        else:
            self.reply(404, {"error": "Not found."})

    def do_POST(self) -> None:
        if not self.trusted():
            return
        if self.path != "/score":
            self.reply(404, {"error": "Not found."})
            return
        if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
            self.reply(415, {"error": "JSON required."})
            return
        acquired = False
        try:
            size = int(self.headers.get("Content-Length", "-1"))
            if not 0 <= size <= 4_000_000:
                raise ValueError("Body limit exceeded.")
            self.connection.settimeout(15)
            data = json.loads(self.rfile.read(size))
            context, questions = validate_payload(
                data, self.server.model, self.server.engine.max_slots
            )
            acquired = self.server.running.acquire(blocking=False)
            if not acquired:
                self.reply(503, {"error": "Native engine is busy."})
                return
            answers, tokens, evaluations = self.server.engine.score(context, questions)
            self.reply(
                200,
                {
                    "model": self.server.model,
                    "answers": {q["id"]: p for q, p in zip(questions, answers, strict=True)},
                    "timings": self.server.engine.last_profile,
                    "usage": {
                        "input_tokens": tokens,
                        "output_tokens": 0,
                        "model_evaluations": evaluations,
                        "decision_slots": len(questions),
                    },
                },
            )
        except ValueError, UnicodeError, LessIsWiseError:
            self.reply(400, {"error": "Invalid shared scoring request or native context limit."})
        finally:
            if acquired:
                self.server.running.release()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    args = parser.parse_args()
    profile = json.loads(args.profile.read_text(encoding="utf-8"))
    if (
        profile["runtime"]["version"] != "b11669"
        or profile["server"].get("backend") != "native-slots-v1"
    ):
        parser.error("This worker requires the pinned native-slots b11669 profile.")
    if profile["server"]["host"] != "127.0.0.1":
        parser.error("The native worker is loopback-only.")
    engine = NativeSlots(
        Path(profile["runtime"]["directory"]),
        Path(profile["model"]["path"]),
        context_size=profile["server"]["context_size"],
        max_slots=profile["server"].get("max_slots", 256),
        parallel_questions=profile["server"].get("parallel_questions", 8),
    )
    try:
        with SlotServer(
            profile["server"]["port"],
            engine,
            profile["server"]["alias"],
            profile["server"].get("api_key"),
        ) as server:
            print("Native slot worker ready.", flush=True)
            server.serve_forever()
    finally:
        engine.close()


if __name__ == "__main__":
    main()
