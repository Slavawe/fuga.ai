#!/usr/bin/env python3
"""Кэш скрытых состояний учителя mamba2-130m на последнем байте каждого спана.

Учитель `state-spaces/mamba2-130m` не имеет ни tokenizer-файлов, ни HF-конфига:
конфиг восстанавливается из его config.json, веса - из pytorch_model.bin
(единственное расхождение с HF Mamba2ForCausalLM: backbone.embedding.weight ->
backbone.embeddings.weight). Токенизатора у учителя нет, поэтому берётся
GPT-NeoX fast-токенизатор (vocab учителя 50277 совпадает с GPT-NeoX).
Текст - latin-1 декодирование байтов, значит offsets токенов = байтовые offsets,
а спан токена = его байтовый диапазон.

Цель - hidden state последнего слоя учителя для токена, привязанный к
ПОСЛЕДНЕМУ байту его спана.

Формат кэша (little-endian)::

    uint32 header_len
    header_len байт JSON-заголовка (поля + offsets массивов)
    uint8   span_mask[L]    1 для байта, покрытого токеном
    int32   target_idx[L]   индекс токена-цели для последнего байта спана, иначе -1
    float16 teacher_vecs[N, d_model]  hidden state последнего слоя для каждого токена

Массивы читаются np.memmap по offsets из заголовка.
"""
import argparse
import hashlib
import json
import os
import struct
import sys
import time

import numpy as np
import torch

TEACHER = "state-spaces/mamba2-130m"
TOKENIZER = "EleutherAI/gpt-neox-20b"
EXPECTED_D_MODEL = 768
DEFAULT_WINDOW = 2048  # токенов на один forward
HEADER_MAX = 65536     # резерв под JSON-заголовок
ALIGN = 16


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--input", required=True, help="исходный .bin с байтами")
    p.add_argument("--bytes", type=int, required=True, help="сколько байт взять с начала")
    p.add_argument("--out-dir", default="data/teacher_cache")
    p.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    return p.parse_args()


def align(n, a=ALIGN):
    return (n + a - 1) // a * a


def load_teacher():
    """Собрать Mamba2ForCausalLM из state-spaces чекпойнта (HF-имена ключей)."""
    from huggingface_hub import hf_hub_download
    from transformers import Mamba2Config, Mamba2ForCausalLM

    cfg = Mamba2Config(
        hidden_size=768, num_hidden_layers=24, vocab_size=50288,
        num_heads=24, head_dim=64, state_size=128, expand=2, n_groups=1,
        conv_kernel=4, intermediate_size=0, tie_word_embeddings=False,
    )
    model = Mamba2ForCausalLM(cfg)
    state = torch.load(hf_hub_download(TEACHER, "pytorch_model.bin"),
                       map_location="cpu", weights_only=True)
    state = {(k.replace("backbone.embedding.", "backbone.embeddings.") if
              k.startswith("backbone.embedding.") else k): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    del state
    return model


def main():
    args = parse_args()
    t0 = time.time()

    with open(args.input, "rb") as f:
        data = f.read(args.bytes)
    if len(data) != args.bytes:
        sys.exit(f"input shorter than requested: {len(data)} < {args.bytes}")
    L = len(data)
    text = data.decode("latin-1")  # 1 символ = 1 байт, offsets остаются байтовыми
    input_sha256 = hashlib.sha256(data).hexdigest()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    if not tok.is_fast:
        sys.exit("tokenizer is not fast: offset mapping is unavailable")
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    ids = np.asarray(enc["input_ids"], dtype=np.int64)
    offsets = np.asarray(enc["offset_mapping"], dtype=np.int64).reshape(-1, 2)
    N = len(ids)
    if N == 0:
        sys.exit("tokenizer produced no tokens")

    span_mask = np.zeros(L, dtype=np.uint8)
    target_idx = np.full(L, -1, dtype=np.int32)
    for i, (s, e) in enumerate(offsets):
        if e > s:
            span_mask[s:e] = 1
            target_idx[e - 1] = i

    model = load_teacher().to("cuda").eval()
    d_model = int(model.config.hidden_size)
    vocab = int(model.config.vocab_size)
    if d_model != EXPECTED_D_MODEL:
        sys.exit(f"d_model={d_model} != {EXPECTED_D_MODEL}: refusing to substitute the teacher")

    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f"teacher_mamba2-130m_{L}.cache")

    data_start = 4 + HEADER_MAX
    off_mask = data_start
    off_target = align(off_mask + L)
    off_vecs = align(off_target + 4 * L)
    total = off_vecs + N * d_model * 2

    torch.cuda.reset_peak_memory_stats()
    ce_sum = 0.0
    ce_tokens = 0
    with open(path, "wb") as f:
        f.write(b"\0" * data_start)
        f.write(span_mask.tobytes())
        f.write(b"\0" * (off_target - f.tell()))
        f.write(target_idx.tobytes())
        f.write(b"\0" * (off_vecs - f.tell()))
        for start in range(0, N, args.window):
            chunk = torch.from_numpy(ids[start:start + args.window]).cuda()
            with torch.no_grad():
                out = model(input_ids=chunk.unsqueeze(0), labels=chunk.unsqueeze(0),
                            output_hidden_states=True, use_cache=False)
            hidden = out.hidden_states[-1][0].to(torch.float16).cpu().numpy()
            f.write(hidden.tobytes())
            n = int(chunk.numel())
            if n > 1:
                ce_sum += float(out.loss.double()) * (n - 1)
                ce_tokens += n - 1
            del out, hidden, chunk
        assert f.tell() == total, (f.tell(), total)
        torch.cuda.synchronize()
        peak_vram_mib = torch.cuda.max_memory_allocated() / 2**20
        ce_loss = ce_sum / ce_tokens if ce_tokens else float("nan")
        elapsed = time.time() - t0
        header = {
            "format": "fuga.teacher_cache",
            "version": 1,
            "teacher": TEACHER,
            "teacher_dtype": "float16",
            "tokenizer": TOKENIZER,
            "input": args.input,
            "input_bytes": L,
            "input_sha256": input_sha256,
            "d_model": d_model,
            "vocab_size": vocab,
            "n_tokens": N,
            "window": args.window,
            "span_definition": "token offsets; target = hidden state at last byte of the span",
            "byte_coverage": float(span_mask.mean()),
            "arrays": {
                "span_mask": {"dtype": "uint8", "shape": [L], "offset": off_mask},
                "target_idx": {"dtype": "int32", "shape": [L], "offset": off_target},
                "teacher_vecs": {"dtype": "float16", "shape": [N, d_model], "offset": off_vecs},
            },
            "sanity": {"ce_loss_nats_per_token": ce_loss},
            "timing_s": elapsed,
            "peak_vram_mib": peak_vram_mib,
        }
        header_bytes = json.dumps(header, ensure_ascii=False).encode()
        if 4 + len(header_bytes) > data_start:
            sys.exit(f"header too large: {len(header_bytes)} bytes")
        f.seek(0)
        f.write(struct.pack("<I", len(header_bytes)))
        f.write(header_bytes)

    summary = {
        "cache": path, "cache_bytes": total, "input_bytes": L, "n_tokens": N,
        "d_model": d_model, "vocab_size": vocab, "ce_loss": ce_loss,
        "peak_vram_mib": round(peak_vram_mib, 1), "elapsed_s": round(elapsed, 2),
    }
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
