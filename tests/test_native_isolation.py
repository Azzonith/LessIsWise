"""C-ABI orchestration contracts without loading a DLL or claiming model quality."""

import ctypes as C

from lesswise.native_slots import Batch, NativeSlots


def test_questions_share_only_the_prefix_and_report_all_decode_batches():
    count = 4096
    tokens = (C.c_int32 * count)()
    positions = (C.c_int32 * count)()
    sizes = (C.c_int32 * count)()
    sequences = [(C.c_int32 * 1)() for _ in range(count)]
    pointers = (C.POINTER(C.c_int32) * count)(*sequences)
    logits = (C.c_int8 * count)()
    batch = Batch(0, tokens, None, positions, sizes, pointers, logits)

    class Library:
        def __init__(self):
            self.batches = []
            self.copies = []
            self.removals = []

        def llama_get_memory(self, ctx):
            return "memory"

        def llama_memory_clear(self, memory, clear):
            assert memory == "memory" and clear

        def llama_memory_seq_rm(self, memory, seq, start, end):
            self.removals.append((seq, start, end))
            return True

        def llama_memory_seq_cp(self, memory, source, target, start, end):
            self.copies.append((source, target, start, end))

        def llama_decode(self, ctx, supplied):
            self.batches.append(
                [
                    (supplied.token[i], supplied.pos[i], supplied.seq_id[i][0], supplied.logits[i])
                    for i in range(supplied.n_tokens)
                ]
            )
            return 0

        def llama_get_logits_ith(self, ctx, index):
            return [0.0, 1.0]

    engine = NativeSlots.__new__(NativeSlots)
    engine.context_size, engine.max_slots, engine.parallel_questions = count, 8, 2
    engine.batch, engine.ctx, engine.letters, engine.lib = batch, "context", [0, 1], Library()
    engine.tokenize = lambda value: list(value.encode())
    questions = [
        {"instructions": value, "options": ["no", "yes"], "temperature": 1}
        for value in ("first?", "second?", "third?")
    ]
    answers, usage, evaluations = engine.score("source", questions)
    prefix = len("Context:\nsource")
    assert evaluations == len(engine.lib.batches) == 3
    assert usage == sum(len(part) for part in engine.lib.batches)
    assert len(answers) == 3
    assert engine.last_profile["prefix_tokens"] == prefix
    assert engine.last_profile["question_tokens"] == usage - prefix
    assert engine.last_profile["question_groups"] == evaluations - 1
    parts = [value for name, value in engine.last_profile.items() if name.endswith("seconds")]
    assert all(value >= 0 for value in parts)
    assert engine.lib.copies == [(0, 1, 0, -1), (0, 2, 0, -1), (0, 1, 0, -1)]
    assert all(seq == 0 and not output for _, _, seq, output in engine.lib.batches[0])
    for part in engine.lib.batches[1:]:
        for seq in {item[2] for item in part}:
            branch = [item for item in part if item[2] == seq]
            assert [item[1] for item in branch] == list(range(prefix, prefix + len(branch)))
            assert sum(bool(item[3]) for item in branch) == 1
            text = bytes(item[0] for item in branch).decode()
            assert "\n\nQuestion: " in text and "\nAnswer: (" in text
            assert "Question 1" not in text
