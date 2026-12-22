"""
Byte-Level BPE Tokenizer - von Hand nachgebaut (wie bei GPT-2 / Qwen).

Die Grundidee, Schritt für Schritt:
1. Jedes Byte (0-255) eines UTF-8-Strings wird auf ein "sichtbares" Unicode-
   Zeichen abgebildet (z.B. Leerzeichen -> 'Ġ'). So kann man mit ganz normalen
   Text-Tokens arbeiten, auch für rohe Bytes.
2. Der Text wird zunächst in einzelne "sichtbare Zeichen" zerlegt.
3. Dann werden wiederholt die zwei benachbarten Symbole verschmolzen, deren
   Paar in der Merge-Liste am weitesten oben steht (= am häufigsten beim
   Training vorkam), bis keine Verschmelzung mehr möglich ist.
4. Jedes resultierende Symbol wird über die Vokabular-Liste in eine Token-ID
   übersetzt.
"""
from __future__ import annotations

import re
from functools import lru_cache


@lru_cache()
def _byte_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


_PRETOKENIZE_PATTERN = (
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)


class BPETokenizer:
    def __init__(self, tokens: list[str], merges: list[str], token_type=None):
        self.id_to_token = tokens
        self.token_to_id = {t: i for i, t in enumerate(tokens)}
        self.bpe_ranks = {}
        for rank, merge in enumerate(merges):
            a, b = merge.split(" ")
            self.bpe_ranks[(a, b)] = rank
        self.byte_encoder = _byte_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        self._cache: dict[str, list[str]] = {}
        # einfache Vorzerlegung (fällt auf Wort/Zahl/Interpunktion/Whitespace zurück,
        # falls das optionale `regex`-Paket mit \p{...}-Unterstützung fehlt)
        try:
            import regex

            self._pat = regex.compile(_PRETOKENIZE_PATTERN)
        except ImportError:
            self._pat = re.compile(r" ?\w+| ?[^\s\w]+|\s+")

    # ---- Byte-Pair-Encoding für ein einzelnes "Wort" ----
    def _bpe(self, word: str) -> list[str]:
        if word in self._cache:
            return self._cache[word]
        symbols = list(word)
        while len(symbols) > 1:
            pairs = [(symbols[i], symbols[i + 1]) for i in range(len(symbols) - 1)]
            ranked = [(self.bpe_ranks[p], i) for i, p in enumerate(pairs) if p in self.bpe_ranks]
            if not ranked:
                break
            _, best_i = min(ranked)
            symbols = symbols[:best_i] + [symbols[best_i] + symbols[best_i + 1]] + symbols[best_i + 2 :]
        self._cache[word] = symbols
        return symbols

    def encode(self, text: str, add_steps: bool = False):
        """Gibt Token-IDs zurück. Mit add_steps=True zusätzlich die Zwischenschritte
        (für die Tutorial-Visualisierung): Rohtext-Chunks, Byte-Darstellung, BPE-Merges."""
        steps = []
        ids: list[int] = []
        for raw_word in self._pat.findall(text):
            byte_repr = "".join(self.byte_encoder[b] for b in raw_word.encode("utf-8"))
            pieces = self._bpe(byte_repr)
            piece_ids = [self.token_to_id.get(p, self.token_to_id.get("<unk>", 0)) for p in pieces]
            ids.extend(piece_ids)
            if add_steps:
                steps.append({"text": raw_word, "byte_repr": byte_repr, "pieces": pieces, "ids": piece_ids})
        if add_steps:
            return ids, steps
        return ids

    def encode_with_specials(self, text: str, specials: list[str]) -> list[int]:
        """Wie encode(), aber Zeichenketten aus `specials` (z.B. '<|im_end|>') werden
        NICHT durch BPE zerlegt, sondern direkt als ihr eigenes Vokabular-Token
        übernommen - genau wie es Chat-Vorlagen (ChatML) brauchen."""
        if not specials:
            return self.encode(text)
        pattern = "(" + "|".join(re.escape(s) for s in specials) + ")"
        ids: list[int] = []
        for part in re.split(pattern, text):
            if not part:
                continue
            if part in specials:
                ids.append(self.token_to_id[part])
            else:
                ids.extend(self.encode(part))
        return ids

    def decode(self, ids: list[int]) -> str:
        text = "".join(self.id_to_token[i] for i in ids if 0 <= i < len(self.id_to_token))
        raw = bytearray(self.byte_decoder.get(ch, ord(ch)) for ch in text)
        return raw.decode("utf-8", errors="replace")
