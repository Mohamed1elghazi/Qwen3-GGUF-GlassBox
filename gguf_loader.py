"""
Lädt eine Qwen3-GGUF-Datei OHNE llama-cpp.

Wir benutzen nur die Low-Level-Bibliothek `gguf`, um die rohen Bytes aus der
Datei zu lesen und die quantisierten Gewichte (Q4_K, Q6_K, ...) in normale
float32-Arrays zu "entpacken" (dequantize). Das ist reines Datei-Parsing,
keine Inferenz-Engine - die eigentliche Modell-Architektur (Attention, FFN,
...) bauen wir danach selbst in model.py nach.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass, field

import gguf
import numpy as np


def _field_strings(reader: gguf.GGUFReader, key: str) -> list[str]:
    """Liest ein String-Array-Feld (z.B. Tokenliste) als Liste von Python-Strings."""
    f = reader.fields[key]
    out = []
    for idx in f.data:
        part = f.parts[idx]
        out.append(bytes(part).decode("utf-8", errors="replace"))
    return out


def _field_scalar(reader: gguf.GGUFReader, key: str, default=None):
    if key not in reader.fields:
        return default
    f = reader.fields[key]
    part = f.parts[f.data[0]]
    if f.types and f.types[0] == gguf.GGUFValueType.STRING:
        return bytes(part).decode("utf-8", errors="replace")
    return part[0].item()


@dataclass
class Qwen3Config:
    architecture: str
    n_layers: int
    hidden_size: int
    ffn_size: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    context_length: int
    rope_freq_base: float
    rms_eps: float
    vocab_size: int
    eos_token_id: int


@dataclass
class Qwen3Weights:
    config: Qwen3Config
    tensors: dict  # name -> np.ndarray (float32)
    tokens: list   # vocab_size strings (bpe tokens, byte-level encoded)
    merges: list   # bpe merge rules, "a b" per entry
    token_type: np.ndarray  # per-token type (1=normal, 3=control, ...)


@functools.lru_cache(maxsize=1)
def load(path: str) -> Qwen3Weights:
    reader = gguf.GGUFReader(path)

    arch = _field_scalar(reader, "general.architecture", "unknown")
    if arch != "qwen3":
        raise ValueError(
            f"Diese Datei hat architecture='{arch}', nicht 'qwen3'. Der Forward-Pass in "
            "model.py (Tensor-Namen, RoPE-Variante, QK-Norm, ...) ist speziell für "
            "Qwen3-GGUFs geschrieben - andere Architekturen (llama, mistral, phi, gemma, "
            "...) haben andere Layer-Aufbauten und würden falsche/fehlerhafte Ergebnisse "
            "liefern. Bitte eine Qwen3-GGUF-Datei in models/ legen."
        )

    cfg = Qwen3Config(
        architecture=_field_scalar(reader, "general.architecture", "unknown"),
        n_layers=_field_scalar(reader, "qwen3.block_count"),
        hidden_size=_field_scalar(reader, "qwen3.embedding_length"),
        ffn_size=_field_scalar(reader, "qwen3.feed_forward_length"),
        n_heads=_field_scalar(reader, "qwen3.attention.head_count"),
        n_kv_heads=_field_scalar(reader, "qwen3.attention.head_count_kv"),
        head_dim=_field_scalar(reader, "qwen3.attention.key_length"),
        context_length=_field_scalar(reader, "qwen3.context_length"),
        rope_freq_base=_field_scalar(reader, "qwen3.rope.freq_base"),
        rms_eps=_field_scalar(reader, "qwen3.attention.layer_norm_rms_epsilon"),
        vocab_size=len(reader.fields["tokenizer.ggml.tokens"].data),
        eos_token_id=int(_field_scalar(reader, "tokenizer.ggml.eos_token_id", 151645)),
    )

    # Wir speichern die Gewichte als float16 (statt float32), um auf
    # speicherbeschränkten Rechnern/Containern zu bleiben - für ein 0.6B-Modell
    # macht das beim Lesen/Verstehen keinen inhaltlichen Unterschied, halbiert
    # aber den RAM-Bedarf. Gerechnet wird trotzdem in float32 (siehe model.py).
    tensors = {}
    for t in reader.tensors:
        deq = gguf.quants.dequantize(t.data, t.tensor_type)
        tensors[t.name] = np.ascontiguousarray(deq.reshape(t.shape[::-1]), dtype=np.float16)
        del deq

    tokens = _field_strings(reader, "tokenizer.ggml.tokens")
    merges = _field_strings(reader, "tokenizer.ggml.merges")
    tt_field = reader.fields.get("tokenizer.ggml.token_type")
    if tt_field is not None:
        token_type = np.array([tt_field.parts[i][0] for i in tt_field.data], dtype=np.int32)
    else:
        token_type = np.ones(len(tokens), dtype=np.int32)
    del reader

    return Qwen3Weights(config=cfg, tensors=tensors, tokens=tokens, merges=merges, token_type=token_type)
