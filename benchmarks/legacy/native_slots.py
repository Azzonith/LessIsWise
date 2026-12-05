"""Multi-slot Decider readout using the pinned llama.cpp b11669 C ABI.

Header: https://github.com/ggml-org/llama.cpp/blob/b11669/include/llama.h
Keep this binding versioned: passing a different struct layout can crash a process.
The HTTP worker owns the native model; normal library imports load no DLLs.
"""

import ctypes as C
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

from lessiswise.errors import ConfigurationError, ResponseError


class ModelParams(C.Structure):
    _fields_ = [
        ("devices", C.c_void_p),
        ("tensor_buft_overrides", C.c_void_p),
        ("n_gpu_layers", C.c_int32),
        ("split_mode", C.c_int),
        ("load_mode", C.c_int),
        ("lazy_mode", C.c_int),
        ("main_gpu", C.c_int32),
        ("tensor_split", C.c_void_p),
        ("progress_callback", C.c_void_p),
        ("progress_callback_user_data", C.c_void_p),
        ("kv_overrides", C.c_void_p),
        ("vocab_only", C.c_bool),
        ("check_tensors", C.c_bool),
        ("use_extra_bufts", C.c_bool),
        ("no_host", C.c_bool),
        ("no_alloc", C.c_bool),
        ("load_mtp", C.c_bool),
    ]


class ContextParams(C.Structure):
    _fields_ = [
        *[
            (name, C.c_uint32)
            for name in (
                "n_ctx",
                "n_batch",
                "n_ubatch",
                "n_seq_max",
                "n_rs_seq",
                "n_outputs_max",
                "n_outputs_max_per_seq",
            )
        ],
        *[(name, C.c_int32) for name in ("n_threads", "n_threads_batch")],
        *[
            (name, C.c_int)
            for name in (
                "ctx_type",
                "rope_scaling_type",
                "pooling_type",
                "attention_type",
                "flash_attn_type",
            )
        ],
        *[
            (name, C.c_float)
            for name in (
                "rope_freq_base",
                "rope_freq_scale",
                "yarn_ext_factor",
                "yarn_attn_factor",
                "yarn_beta_fast",
                "yarn_beta_slow",
            )
        ],
        ("yarn_orig_ctx", C.c_uint32),
        ("defrag_thold", C.c_float),
        ("cb_eval", C.c_void_p),
        ("cb_eval_user_data", C.c_void_p),
        ("type_k", C.c_int),
        ("type_v", C.c_int),
        ("moe_cache_size", C.c_size_t),
        ("abort_callback", C.c_void_p),
        ("abort_callback_data", C.c_void_p),
        *[
            (name, C.c_bool)
            for name in (
                "embeddings",
                "offload_kqv",
                "no_perf",
                "op_offload",
                "swa_full",
                "kv_unified",
            )
        ],
        ("samplers", C.c_void_p),
        ("n_samplers", C.c_size_t),
        ("ctx_other", C.c_void_p),
    ]


class Batch(C.Structure):
    _fields_ = [
        ("n_tokens", C.c_int32),
        ("token", C.POINTER(C.c_int32)),
        ("embd", C.POINTER(C.c_float)),
        ("pos", C.POINTER(C.c_int32)),
        ("n_seq_id", C.POINTER(C.c_int32)),
        ("seq_id", C.POINTER(C.POINTER(C.c_int32))),
        ("logits", C.POINTER(C.c_int8)),
    ]


class NativeSlots:
    """Shared document prefix with isolated question sequences; no generation."""

    def __init__(
        self,
        runtime: Path,
        model: Path,
        *,
        context_size: int = 8192,
        max_slots: int = 256,
        parallel_questions: int = 8,
        device: str = "Vulkan0",
    ) -> None:
        if (
            type(context_size) is not int
            or not 512 <= context_size <= 32768
            or type(max_slots) is not int
            or not 1 <= max_slots <= 256
            or type(parallel_questions) is not int
            or not 1 <= parallel_questions <= 32
        ):
            raise ConfigurationError("Invalid native context, slot or parallel-question limits.")
        if os.name != "nt" or runtime.name != "b11669" or C.sizeof(C.c_void_p) != 8:
            raise ConfigurationError("Native slots currently require Windows x64 and b11669.")
        self.context_size, self.max_slots = context_size, max_slots
        self.parallel_questions = min(parallel_questions, max_slots)
        self.last_profile: dict[str, float | int] = {}
        add_dll_directory = getattr(os, "add_dll_directory", None)
        if add_dll_directory is None:
            raise ConfigurationError("The Windows DLL search-path API is unavailable.")
        self._dll_directory = add_dll_directory(str(runtime.resolve()))
        self.lib = C.CDLL(str(runtime / "llama.dll"))
        self.ggml = C.CDLL(str(runtime / "ggml.dll"))
        self.model: Any = None
        self.ctx: Any = None
        self.batch: Any = None
        self._bind()
        callback_type = C.CFUNCTYPE(None, C.c_int, C.c_char_p, C.c_void_p)
        self._log_callback = callback_type(
            lambda level, message, _: (
                sys.stderr.write(message.decode(errors="replace")) if level == 4 else None
            )
        )
        self.lib.llama_log_set.argtypes = [callback_type, C.c_void_p]
        self.lib.llama_log_set(self._log_callback, None)
        self.ggml.ggml_backend_load_all_from_path(os.fsencode(runtime))
        self.lib.llama_backend_init()
        mp = self.lib.llama_model_default_params()
        mp.n_gpu_layers = 99 if device != "CPU" else 0
        dev = self.ggml.ggml_backend_dev_by_name(device.encode())
        if not dev:
            raise ConfigurationError("The configured native GPU/CPU device is unavailable.")
        self._devices = (C.c_void_p * 2)(dev, None)
        mp.devices = C.cast(self._devices, C.c_void_p)
        self.model = self.lib.llama_model_load_from_file(os.fsencode(model), mp)
        if not self.model:
            raise ConfigurationError("Native model could not load.")
        try:
            cp = self.lib.llama_context_default_params()
            cp.n_ctx = cp.n_batch = context_size
            cp.n_ubatch = min(2048, context_size)
            cp.n_seq_max = self.parallel_questions + 1
            cp.n_rs_seq = 0
            cp.kv_unified = True
            cp.n_outputs_max = max_slots
            cp.n_outputs_max_per_seq = 1
            cp.n_threads = cp.n_threads_batch = min(8, os.cpu_count() or 4)
            self.ctx = self.lib.llama_init_from_model(self.model, cp)
            if not self.ctx:
                raise ConfigurationError("Native context could not load.")
            self.vocab = self.lib.llama_model_get_vocab(self.model)
            self.batch = self.lib.llama_batch_init(context_size, 0, 1)
            self.letters = []
            prefix = self.tokenize("Answer: (")
            for label in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
                ids = self.tokenize(label)
                if len(ids) != 1 or self.tokenize("Answer: (" + label) != prefix + ids:
                    raise ConfigurationError("Native option labels do not match the tokenizer.")
                self.letters.append(ids[0])
        except BaseException:
            self.close()
            raise

    def _bind(self) -> None:
        def bind(lib: Any, name: str, result: Any, *args: Any) -> None:
            fn = getattr(lib, name)
            fn.restype, fn.argtypes = result, list(args)

        bind(self.ggml, "ggml_backend_load_all_from_path", None, C.c_char_p)
        bind(self.ggml, "ggml_backend_dev_by_name", C.c_void_p, C.c_char_p)
        bind(self.lib, "llama_backend_init", None)
        bind(self.lib, "llama_model_default_params", ModelParams)
        bind(self.lib, "llama_context_default_params", ContextParams)
        bind(self.lib, "llama_model_load_from_file", C.c_void_p, C.c_char_p, ModelParams)
        bind(self.lib, "llama_init_from_model", C.c_void_p, C.c_void_p, ContextParams)
        bind(self.lib, "llama_model_get_vocab", C.c_void_p, C.c_void_p)
        bind(self.lib, "llama_batch_init", Batch, C.c_int32, C.c_int32, C.c_int32)
        bind(self.lib, "llama_batch_free", None, Batch)
        bind(
            self.lib,
            "llama_tokenize",
            C.c_int32,
            C.c_void_p,
            C.c_char_p,
            C.c_int32,
            C.POINTER(C.c_int32),
            C.c_int32,
            C.c_bool,
            C.c_bool,
        )
        bind(self.lib, "llama_get_memory", C.c_void_p, C.c_void_p)
        bind(self.lib, "llama_memory_clear", None, C.c_void_p, C.c_bool)
        bind(
            self.lib,
            "llama_memory_seq_cp",
            None,
            C.c_void_p,
            C.c_int32,
            C.c_int32,
            C.c_int32,
            C.c_int32,
        )
        bind(self.lib, "llama_memory_seq_rm", C.c_bool, C.c_void_p, C.c_int32, C.c_int32, C.c_int32)
        bind(self.lib, "llama_decode", C.c_int32, C.c_void_p, Batch)
        bind(self.lib, "llama_get_logits_ith", C.POINTER(C.c_float), C.c_void_p, C.c_int32)
        bind(self.lib, "llama_free", None, C.c_void_p)
        bind(self.lib, "llama_model_free", None, C.c_void_p)

    def tokenize(self, value: str) -> list[int]:
        data = value.encode("utf-8")
        buf = (C.c_int32 * (len(data) + 32))()
        count = self.lib.llama_tokenize(self.vocab, data, len(data), buf, len(buf), False, True)
        if count < 0:
            raise ResponseError("Native tokenizer capacity exceeded.")
        return list(buf[:count])

    def score(
        self, context: str, questions: list[dict[str, Any]]
    ) -> tuple[list[list[float]], int, int]:
        started = time.perf_counter()
        self.last_profile = {}
        if not 1 <= len(questions) <= self.max_slots:
            raise ConfigurationError("Native slot count exceeded.")
        prefix = self.tokenize("Context:\n" + context)
        suffixes = []
        for question in questions:
            options = "".join(
                f"\n({chr(65 + j)}) {value}" for j, value in enumerate(question["options"])
            )
            suffixes.append(
                self.tokenize(
                    f"\n\nQuestion: {question['instructions']}\nOptions:" + options + "\nAnswer: ("
                )
            )
        input_tokens = len(prefix) + sum(map(len, suffixes))
        if input_tokens > self.context_size:
            raise ConfigurationError("Native context limit exceeded; input was not truncated.")
        tokenization_seconds = time.perf_counter() - started
        b = self.batch
        memory = self.lib.llama_get_memory(self.ctx)
        self.lib.llama_memory_clear(memory, True)
        for i, token in enumerate(prefix):
            b.token[i], b.pos[i], b.n_seq_id[i] = token, i, 1
            b.seq_id[i][0], b.logits[i] = 0, False
        b.n_tokens = len(prefix)
        decode_started = time.perf_counter()
        if self.lib.llama_decode(self.ctx, b) != 0:
            raise ResponseError("Native prefix evaluation failed.")
        prefix_seconds = time.perf_counter() - decode_started
        result = []
        evaluations = 1
        question_seconds = readout_seconds = 0.0
        for first in range(0, len(questions), self.parallel_questions):
            for sequence in range(1, self.parallel_questions + 1):
                if not self.lib.llama_memory_seq_rm(memory, sequence, 0, -1):
                    raise ResponseError("Could not reset an isolated question sequence.")
            group = suffixes[first : first + self.parallel_questions]
            offset = 0
            slots = []
            for sequence, tokens in enumerate(group, 1):
                self.lib.llama_memory_seq_cp(memory, 0, sequence, 0, -1)
                for position, token in enumerate(tokens):
                    index = offset + position
                    b.token[index], b.pos[index], b.n_seq_id[index] = (
                        token,
                        len(prefix) + position,
                        1,
                    )
                    b.seq_id[index][0], b.logits[index] = sequence, position == len(tokens) - 1
                offset += len(tokens)
                slots.append(offset - 1)
            b.n_tokens = offset
            decode_started = time.perf_counter()
            if self.lib.llama_decode(self.ctx, b) != 0:
                raise ResponseError("Native isolated question evaluation failed.")
            question_seconds += time.perf_counter() - decode_started
            evaluations += 1
            readout_started = time.perf_counter()
            for question, slot in zip(questions[first : first + len(group)], slots, strict=True):
                logits = self.lib.llama_get_logits_ith(self.ctx, slot)
                if not logits:
                    raise ResponseError("Native answer-slot logits are missing.")
                values = [
                    float(logits[label]) for label in self.letters[: len(question["options"])]
                ]
                if any(not math.isfinite(value) for value in values):
                    raise ResponseError("Native logits are not finite.")
                high = max(values)
                weights = [math.exp((value - high) / question["temperature"]) for value in values]
                total = sum(weights)
                result.append([value / total for value in weights])
            readout_seconds += time.perf_counter() - readout_started
        total_seconds = time.perf_counter() - started
        self.last_profile = {
            "total_seconds": total_seconds,
            "tokenization_seconds": tokenization_seconds,
            "prefix_decode_seconds": prefix_seconds,
            "question_decode_seconds": question_seconds,
            "readout_seconds": readout_seconds,
            "orchestration_seconds": max(
                0.0,
                total_seconds
                - tokenization_seconds
                - prefix_seconds
                - question_seconds
                - readout_seconds,
            ),
            "prefix_tokens": len(prefix),
            "question_tokens": sum(map(len, suffixes)),
            "question_groups": evaluations - 1,
            "parallel_questions": self.parallel_questions,
        }
        return result, input_tokens, evaluations

    def close(self) -> None:
        if self.batch is not None:
            self.lib.llama_batch_free(self.batch)
            self.batch = None
        if self.ctx:
            self.lib.llama_free(self.ctx)
            self.ctx = None
        if self.model:
            self.lib.llama_model_free(self.model)
            self.model = None
