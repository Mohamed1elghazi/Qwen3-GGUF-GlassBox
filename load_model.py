"""Gemeinsames Laden von Modell + Tokenizer für Chat- und Lab-Tab.

Lege eine oder mehrere .gguf-Dateien in `models/` ab (neben main.py) - sie
werden automatisch gefunden. Bei genau einer Datei wird sie direkt geladen,
bei mehreren erscheint eine Auswahl in der Sidebar. Beide Tabs teilen sich
denselben @st.cache_resource-Cache, das Modell wird also nur einmal geladen,
auch wenn man zwischen Chat und Lab wechselt.
"""
from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

import gguf_loader
import model as model_mod
import tokenizer as tokenizer_mod

HERE = Path(__file__).resolve().parent
MODELS_DIR = HERE / "models"


def _available_gguf_files() -> list[Path]:
    if not MODELS_DIR.is_dir():
        return []
    return sorted(MODELS_DIR.glob("*.gguf"))


def resolve_model_path() -> Path | None:
    """Ermittelt den zu ladenden .gguf-Pfad - strikt aus `models/*.gguf` (keine
    Unterordner, das ist nur für die Qwen3-Tutorial-Dateien gedacht; der Zoo-Chat
    durchsucht auch Unterordner, siehe chat_zoo_page.py).

    WICHTIG: diese Funktion darf pro Skript-Lauf nur EINMAL aufgerufen werden
    (sie rendert ggf. ein Sidebar-Widget mit festem key - ein zweiter Aufruf im
    selben Lauf würde Streamlit als Duplikat ablehnen). get_model() ruft sie
    genau einmal auf und merkt sich das Ergebnis in st.session_state unter
    `_active_gguf_path` - wer den Pfad später nochmal braucht (z.B. die
    GGUF-Anhang-Seite), liest diesen Wert, statt resolve_model_path() erneut
    aufzurufen.

    Dropdown ist IMMER sichtbar (nicht nur beim ersten Aufruf), damit man die
    Modellgröße jederzeit wechseln kann. Default = kleinste Datei (lädt am
    schnellsten); jede einmal geladene Größe bleibt dank st.cache_resource in
    _load_cached() separat gecacht."""
    env_path = os.environ.get("QWEN3_GGUF_PATH")
    if env_path and Path(env_path).exists():
        return Path(env_path)

    files = _available_gguf_files()
    if not files:
        return None
    if len(files) == 1:
        return files[0]

    files_by_size = sorted(files, key=lambda f: f.stat().st_size)
    names = [f.name for f in files_by_size]
    if "gguf_choice" not in st.session_state or st.session_state["gguf_choice"] not in names:
        st.session_state["gguf_choice"] = names[0]  # kleinste Datei zuerst

    choice = st.sidebar.selectbox(
        "Qwen3-Modell (models/*.gguf)",
        names,
        key="gguf_choice",
        help="Wechselt sofort - jede Größe bleibt separat gecacht, ein erneutes "
        "Laden ist also nur beim allerersten Wechsel zu einer bestimmten Datei nötig.",
    )
    return MODELS_DIR / choice


@st.cache_resource(show_spinner="Lade GGUF-Gewichte und entpacke die Quantisierung ...")
def _load_cached(path_str: str):
    weights = gguf_loader.load(path_str)
    tok = tokenizer_mod.BPETokenizer(weights.tokens, weights.merges)
    m = model_mod.Qwen3Model(weights)
    return weights, tok, m


def get_model():
    path = resolve_model_path()
    st.session_state["_active_gguf_path"] = path  # für Seiten, die den Pfad kennen müssen
    if path is None:
        return None, None, None
    try:
        return _load_cached(str(path))
    except ValueError as exc:
        st.error(str(exc))
        st.stop()


def require_model():
    weights, tok, m = get_model()
    if weights is None:
        st.warning(
            "Keine .gguf-Datei gefunden. Lege eine in "
            f"`{MODELS_DIR}` ab, setze `QWEN3_GGUF_PATH`, oder lade hier direkt eine hoch:"
        )
        uploaded = st.file_uploader(
            "GGUF-Datei hochladen",
            type=["gguf"],
            help="Die Datei wird nach models/ kopiert und danach automatisch geladen.",
        )
        if uploaded is not None:
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            dest = MODELS_DIR / uploaded.name
            with st.spinner(f"Speichere {uploaded.name} ..."):
                dest.write_bytes(uploaded.getbuffer())
            st.session_state.pop("gguf_choice", None)  # Auswahl neu bestimmen (inkl. neuer Datei)
            st.success(f"{uploaded.name} gespeichert. Lade ...")
            st.rerun()
        st.stop()
    return weights, tok, m
