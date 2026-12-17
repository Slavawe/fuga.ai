"""generate: байтовое сэмплирование поверх UnifiedStack без обновления весов.

Forward-only путь: _encode_prefixes -> _project_sequence -> _loop_forward ->
_norm_forward -> byte_head_logits (lr=0 в ядре: W и моменты не меняются,
новых CUDA-выделений нет - все буферы - части готовой арены).

Окно всегда длины L: контекст выравнивается вправо, слева - нулевой паддинг
(тот же приём, что в пилоте OWM). Каждый сгенерированный байт дописывается
в контекст и отбрасывается с левого края при переполнении.

UTF-8: на каждом шаге маскируются байты, после которых префикс перестаёт
быть валидным UTF-8-префиксом; незакрытый многобайтовый символ на границе
max_bytes отбрасывается, а не обрывается.
"""
from __future__ import annotations

import array
import math
import random

import numpy as np

NEG_INF = float("-inf")


def _is_valid_prefix(data: bytes) -> bool:
    """data - валидный UTF-8-префикс (возможно, с незакрытым хвостом символа)."""
    try:
        data.decode("utf-8")
        return True
    except UnicodeDecodeError as exc:
        return exc.reason == "unexpected end of data" and exc.end == len(data)


def allowed_bytes(prefix: bytes, ascii_only: bool = False) -> list[int]:
    """Байты, допустимые следующим: UTF-8-префикс (и ASCII, если нужно).

    Для любого валидного префикса продолжение существует, поэтому список
    никогда не пуст.
    """
    return [b for b in range(0x80 if ascii_only else 256)
            if _is_valid_prefix(prefix + bytes([b]))]


def trim_partial_utf8(data: bytes) -> bytes:
    """Отбросить незакрытый многобайтовый символ в конце."""
    return data.decode("utf-8", "ignore").encode("utf-8")


def _apply_repetition_penalty(logits, recent, penalty: float):
    """CTRL-style штраф: у недавно встречавшихся байтов логиты делятся (penalty>1)."""
    if penalty == 1.0:
        return logits
    out = list(logits)
    for b in recent:
        v = out[b]
        out[b] = v / penalty if v > 0 else v * penalty
    return out


def _softmax_sample(logits, temperature: float, top_k: int, top_p: float, rng):
    """Байт из логитов: argmax при temperature=0, иначе top_k/top_p + сэмплинг."""
    if temperature <= 0.0:
        return max(range(len(logits)), key=logits.__getitem__)
    scores = [v / temperature for v in logits]
    order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
    if top_k > 0:
        order = order[:top_k]
    mx = scores[order[0]]
    probs = {b: math.exp(scores[b] - mx) for b in order}
    total = sum(probs.values())
    if top_p < 1.0:  # нуклеус: копим вероятности до top_p
        kept, acc = [], 0.0
        for b in order:
            kept.append(b)
            acc += probs[b] / total
            if acc >= top_p:
                break
        order = kept
        total = sum(probs[b] for b in order)
    r = (rng or random).random() * total
    acc = 0.0
    for b in order:
        acc += probs[b]
        if r <= acc:
            return b
    return order[-1]


def generate(stack, context: bytes, max_bytes: int = 64, temperature: float = 0.0,
             top_k: int = 0, top_p: float = 1.0, stops=(), rng=None,
             utf8: bool = True, ascii_only: bool = False,
             repetition_penalty: float = 1.0, repetition_window: int = 16):
    """Продолжить context байтами; returns (context + generated, generated).

    stack - UnifiedStack с загруженным чекпойнтом (L = его длина окна).
    stops - последовательности, на которых генерация останавливается
    (байты стопа в результат не входят). rng - random.Random или None.
    utf8 - маскировать невалидные UTF-8-продолжения и не рвать символы.
    ascii_only - разрешать только ASCII (код без кириллицы/спецсимволов).
    repetition_penalty - штраф за байты из последних repetition_window
    сгенерированных (1.0 - выключен); лечит залипание в пробелы и циклы.
    """
    L = stack.L
    ctx = bytes(context)
    out = bytearray()
    for s in stops:  # стоп уже в конце промпта - не генерировать
        if ctx.endswith(s.encode()):
            return ctx, b""
    for _ in range(max_bytes):
        window = (b"\x00" * L + ctx)[-L:]
        # байты окна: нужны стеку при context_mode='hourglass' (SpaceByte-маска
        # строится из текущего окна и обязана сдвигаться вместе с ним)
        if getattr(stack, "context_mode", "mamba") == "hourglass":
            stack._window = np.frombuffer(window, dtype=np.uint8)
        prefix_bits, _, _ = stack._encode_prefixes(window)
        m_in = stack._project_sequence(prefix_bits)
        out_np = stack._loop_forward(m_in)
        if stack.hnet is not None:
            out_np, _ = stack.hnet.forward(out_np)
        ctx_n = stack._norm_forward(out_np[-1].copy())
        logits = stack.ws.byte_head_logits(array.array("f", ctx_n.tobytes()))
        # маски - пересечение: ascii_only не может ослабить UTF-8-ограничение
        if utf8:
            allowed = set(allowed_bytes(bytes(out), ascii_only))
        elif ascii_only:
            allowed = set(range(0x80))
        else:
            allowed = None
        if allowed is not None:
            logits = [v if b in allowed else NEG_INF for b, v in enumerate(logits)]
        logits = _apply_repetition_penalty(logits, set(out[-repetition_window:]),
                                          repetition_penalty)
        b = _softmax_sample(logits, temperature, top_k, top_p, rng)
        ctx += bytes([b])
        out.append(b)
        for s in stops:
            sb = s.encode()
            if ctx.endswith(sb):
                return ctx[:-len(sb)], bytes(out[:-len(sb)])
    if utf8:
        clean = trim_partial_utf8(bytes(out))
        return ctx[:len(ctx) - (len(out) - len(clean))], clean
    return ctx, bytes(out)
