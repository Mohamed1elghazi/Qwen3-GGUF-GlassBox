"""Leichtgewichtiger GGUF-Datei-Inspektor für den Lab-Tab.

Liest NUR Header, Metadaten und Tensor-Infos (Name/Shape/Typ) - OHNE die
Gewichte zu dequantisieren. Das macht diese Ansicht auch bei großen Dateien
sofort verfügbar, unabhängig vom (langsameren) vollen Modell-Laden in
load_model.py.
"""
from __future__ import annotations

import streamlit as st
import gguf


def _field_value_preview(reader: gguf.GGUFReader, key: str, max_items: int = 5):
    f = reader.fields[key]
    n = len(f.data)
    out = []
    for idx in f.data[:max_items]:
        part = f.parts[idx]
        if part.dtype.kind in "US":
            out.append(bytes(part).decode("utf-8", errors="replace"))
        else:
            out.append(part[0].item() if part.size == 1 else part.tolist())
    suffix = f" ... (+{n - max_items} weitere)" if n > max_items else ""
    return out, suffix, n


@st.cache_data(show_spinner="Lese GGUF-Header & Metadaten ...")
def inspect_file(path_str: str):
    reader = gguf.GGUFReader(path_str)

    metadata_rows = []
    for key in sorted(reader.fields.keys()):
        vals, suffix, n = _field_value_preview(reader, key)
        preview = ", ".join(str(v) for v in vals) + suffix
        metadata_rows.append({"Schlüssel": key, "Anzahl Werte": n, "Vorschau": preview})

    tensor_rows = []
    total_bytes = 0
    for t in reader.tensors:
        shape = list(t.shape)
        n_elements = 1
        for s in shape:
            n_elements *= int(s)
        total_bytes += t.n_bytes
        tensor_rows.append(
            {
                "Name": t.name,
                "Shape": " x ".join(str(int(s)) for s in shape[::-1]),
                "Quantisierung": t.tensor_type.name,
                "Elemente": n_elements,
                "Bytes (quantisiert)": t.n_bytes,
            }
        )

    return {
        "metadata_rows": metadata_rows,
        "tensor_rows": tensor_rows,
        "n_tensors": len(reader.tensors),
        "total_bytes": total_bytes,
    }
