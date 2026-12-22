"""
Qwen3 Vorwärtsdurchlauf - Schritt für Schritt in reinem NumPy, ohne jede
Inferenz-Bibliothek. Jede Funktion hier entspricht genau einem Baustein aus
der Transformer-Architektur und kann einzeln aufgerufen/visualisiert werden.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from gguf_loader import Qwen3Weights


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    """Root-Mean-Square-Normalisierung: skaliert jeden Vektor auf eine feste
    "Energie" (statt wie LayerNorm zusätzlich den Mittelwert abzuziehen)."""
    variance = np.mean(x.astype(np.float32) ** 2, axis=-1, keepdims=True)
    normed = x / np.sqrt(variance + eps)
    return normed * weight


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def softmax(x: np.ndarray, axis=-1) -> np.ndarray:
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def rope_cos_sin(seq_len: int, head_dim: int, base: float):
    """Berechnet für jede Position & jedes Frequenzpaar den Rotationswinkel
    (Rotary Positional Embedding): je höher die Frequenz, desto schneller
    dreht sich der zugehörige Unterraum von Position zu Position."""
    inv_freq = 1.0 / (base ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
    positions = np.arange(seq_len, dtype=np.float32)
    freqs = np.outer(positions, inv_freq)  # (seq, head_dim/2)
    emb = np.concatenate([freqs, freqs], axis=-1)  # (seq, head_dim)
    return np.cos(emb), np.sin(emb)


def apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """x: (seq, n_heads, head_dim). "rotate_half"-Stil wie bei Llama/Qwen."""
    d = x.shape[-1]
    x1, x2 = x[..., : d // 2], x[..., d // 2 :]
    rotated = np.concatenate([-x2, x1], axis=-1)
    return x * cos[:, None, :] + rotated * sin[:, None, :]


@dataclass
class LayerTrace:
    layer: int
    attn_scores: np.ndarray | None = None  # (n_heads, seq, seq) nach softmax, nur letzter Layer gespeichert
    x_after_attn: np.ndarray | None = None
    x_after_ffn: np.ndarray | None = None


@dataclass
class ForwardTrace:
    token_ids: list
    embeddings: np.ndarray | None = None
    layers: list = field(default_factory=list)
    logits: np.ndarray | None = None
    probs: np.ndarray | None = None
    topk: list = field(default_factory=list)  # [(token_str, prob), ...] für letzte Position


class Qwen3Model:
    def __init__(self, weights: Qwen3Weights):
        self.w = weights
        self.cfg = weights.config

    def _lin(self, x: np.ndarray, name: str) -> np.ndarray:
        W = self.w.tensors[name]  # (out, in)
        return x @ W.T

    def forward(self, token_ids: list[int], capture_attn_layer: int | None = None) -> ForwardTrace:
        cfg = self.cfg
        trace = ForwardTrace(token_ids=token_ids)

        embd = self.w.tensors["token_embd.weight"]
        x = embd[token_ids].astype(np.float32)  # (seq, hidden)
        trace.embeddings = x.copy()

        seq_len = len(token_ids)
        n_rep = cfg.n_heads // cfg.n_kv_heads
        cos, sin = rope_cos_sin(seq_len, cfg.head_dim, cfg.rope_freq_base)
        causal_mask = np.triu(np.full((seq_len, seq_len), -np.inf, dtype=np.float32), k=1)

        for layer in range(cfg.n_layers):
            p = f"blk.{layer}."
            lt = LayerTrace(layer=layer)

            # ---- Self-Attention ----
            h = rms_norm(x, self.w.tensors[p + "attn_norm.weight"], cfg.rms_eps)

            q = self._lin(h, p + "attn_q.weight").reshape(seq_len, cfg.n_heads, cfg.head_dim)
            k = self._lin(h, p + "attn_k.weight").reshape(seq_len, cfg.n_kv_heads, cfg.head_dim)
            v = self._lin(h, p + "attn_v.weight").reshape(seq_len, cfg.n_kv_heads, cfg.head_dim)

            # Qwen3-Besonderheit: eigene RMSNorm pro Kopf auf Q und K vor dem RoPE
            q = rms_norm(q, self.w.tensors[p + "attn_q_norm.weight"], cfg.rms_eps)
            k = rms_norm(k, self.w.tensors[p + "attn_k_norm.weight"], cfg.rms_eps)

            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)

            k_rep = np.repeat(k, n_rep, axis=1)  # Grouped-Query-Attention: KV-Köpfe teilen
            v_rep = np.repeat(v, n_rep, axis=1)

            # (heads, seq, head_dim)
            qh = q.transpose(1, 0, 2)
            kh = k_rep.transpose(1, 0, 2)
            vh = v_rep.transpose(1, 0, 2)

            scores = (qh @ kh.transpose(0, 2, 1)) / np.sqrt(cfg.head_dim)
            scores = scores + causal_mask[None, :, :]
            probs = softmax(scores, axis=-1)  # (heads, seq, seq)
            attn_out = probs @ vh  # (heads, seq, head_dim)
            attn_out = attn_out.transpose(1, 0, 2).reshape(seq_len, cfg.n_heads * cfg.head_dim)

            attn_out = self._lin(attn_out, p + "attn_output.weight")
            x = x + attn_out
            lt.x_after_attn = x.copy()
            if capture_attn_layer == layer:
                lt.attn_scores = probs.copy()

            # ---- Feed-Forward (SwiGLU) ----
            h2 = rms_norm(x, self.w.tensors[p + "ffn_norm.weight"], cfg.rms_eps)
            gate = self._lin(h2, p + "ffn_gate.weight")
            up = self._lin(h2, p + "ffn_up.weight")
            ffn_out = self._lin(silu(gate) * up, p + "ffn_down.weight")
            x = x + ffn_out
            lt.x_after_ffn = x.copy()

            trace.layers.append(lt)

        x = rms_norm(x, self.w.tensors["output_norm.weight"], cfg.rms_eps)
        logits = x @ embd.T  # tied embeddings: gleiche Matrix für Input & Output
        trace.logits = logits
        trace.probs = softmax(logits[-1])
        top_idx = np.argsort(-trace.probs)[:10]
        trace.topk = [(self.w.tokens[i], float(trace.probs[i])) for i in top_idx]
        return trace

    def generate(self, token_ids: list[int], max_new_tokens: int = 40, temperature: float = 0.7, top_k: int = 40):
        ids = list(token_ids)
        for _ in range(max_new_tokens):
            trace = self.forward(ids)
            logits = trace.logits[-1] / max(temperature, 1e-5)
            top_idx = np.argsort(-logits)[:top_k]
            probs = softmax(logits[top_idx])
            next_id = int(np.random.choice(top_idx, p=probs))
            ids.append(next_id)
            if next_id == self.cfg.eos_token_id:
                break
            yield next_id
