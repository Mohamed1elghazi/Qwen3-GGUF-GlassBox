"""Praktischer Chat-Modus für JEDES GGUF-Modell unter models/ (und eine Ebene
Unterordner) - im Unterschied zum Chat/Lab-Tab, der nur Qwen3 über den selbst
geschriebenen NumPy-Forward-Pass versteht (model.py prüft explizit auf
architecture == 'qwen3' und bricht sonst ab). Hier läuft echtes llama.cpp
(über llama-cpp-python), das praktisch jede GGUF-Architektur unterstützt -
das ist bewusst ein eigener, "unmathematischer" Werkzeug-Modus, kein Ersatz
für die Lehr-Seiten."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Zoo-Chat", page_icon="🗂️", layout="wide")
st.title("🗂️ Zoo-Chat")
st.caption(
    "Chat mit JEDEM GGUF-Modell unter `models/` - über echtes llama.cpp, nicht den "
    "selbstgebauten NumPy-Code. Praktisches Werkzeug; für die Architektur-Erklärungen "
    "siehe die Tabs **Chat**/**Lab** (dort nur Qwen3, dafür komplett selbst nachgebaut)."
)

try:
    from llama_cpp import Llama
except ImportError:
    st.error(
        "`llama-cpp-python` ist nicht installiert. Es steht in `requirements.txt` - "
        "starte die App einmal neu (siehe `bootstrap.py`, das fehlende Pakete automatisch "
        "nachinstalliert) oder installiere manuell mit `pip install llama-cpp-python`."
    )
    st.stop()

HERE = Path(__file__).resolve().parent
MODELS_DIR = HERE / "models"


def _is_companion_file(name: str) -> bool:
    """Filtert Dateien raus, die kein eigenständiges Chat-Modell sind - z.B.
    Vision-Projektoren wie 'mmproj-...gguf', die nur ZUSAMMEN mit einem
    Hauptmodell benutzt werden und allein nicht ladbar sind."""
    return "mmproj" in name.lower()


def _available_zoo_files() -> list[Path]:
    """Sucht .gguf-Dateien in models/ UND eine Ebene Unterordner (nicht tiefer,
    damit die Auswahl überschaubar bleibt). Der Qwen3-Picker im Lab/Chat-Tab
    bleibt bewusst getrennt und strikt auf models/*.gguf beschränkt."""
    if not MODELS_DIR.is_dir():
        return []
    root = list(MODELS_DIR.glob("*.gguf"))
    one_level_down = list(MODELS_DIR.glob("*/*.gguf"))
    files = sorted(root + one_level_down, key=lambda f: f.relative_to(MODELS_DIR).as_posix().lower())
    return [f for f in files if not _is_companion_file(f.name)]


files = _available_zoo_files()
if not files:
    st.warning(f"Keine (eigenständigen) .gguf-Dateien unter `{MODELS_DIR}` gefunden - auch nicht in Unterordnern.")
    st.stop()

labels = [f.relative_to(MODELS_DIR).as_posix() for f in files]

with st.sidebar:
    st.subheader("Modell")
    if "zoo_choice" not in st.session_state or st.session_state["zoo_choice"] not in labels:
        st.session_state["zoo_choice"] = labels[0]
    choice = st.selectbox(
        "Datei (models/, auch Unterordner)", labels, key="zoo_choice",
        help="Durchsucht models/ und eine Ebene Unterordner. Projektor-Dateien (mmproj-*) "
        "werden automatisch rausgefiltert, die gehören zu einem Hauptmodell dazu.",
    )
    model_path = MODELS_DIR / choice

    st.subheader("Einstellungen")
    n_ctx = st.slider("Kontextlänge (n_ctx)", 512, 8192, 2048, step=512)
    n_gpu_layers = st.slider(
        "GPU-Layer (0 = reine CPU)", 0, 100, 0,
        help="Nur erhöhen, wenn dein llama-cpp-python mit GPU-Unterstützung (CUDA/Metal) gebaut wurde - "
        "sonst bleibt es bei 0 (CPU-only).",
    )
    system_prompt = st.text_area("System-Prompt", value="Du bist ein hilfreicher Assistent.", height=80)
    temperature = st.slider("Temperatur", 0.0, 1.5, 0.7, 0.05)
    top_p = st.slider("Top-p", 0.1, 1.0, 0.95, 0.05)
    max_tokens = st.slider("Max. neue Tokens", 16, 1024, 256, 16)
    if st.button("🗑️ Verlauf löschen"):
        st.session_state.zoo_history = []
        st.rerun()


@st.cache_resource(show_spinner="Lade Modell über llama.cpp ...")
def _load_llm(path_str: str, n_ctx: int, n_gpu_layers: int) -> "Llama":
    return Llama(model_path=path_str, n_ctx=n_ctx, n_gpu_layers=n_gpu_layers, verbose=False)


llm = _load_llm(str(model_path), n_ctx, n_gpu_layers)

if "zoo_history" not in st.session_state:
    st.session_state.zoo_history = []  # list of (role, content)

for role, content in st.session_state.zoo_history:
    with st.chat_message(role):
        st.write(content)

user_input = st.chat_input("Schreib etwas ...")
if user_input:
    st.session_state.zoo_history.append(("user", user_input))
    with st.chat_message("user"):
        st.write(user_input)

    messages = [{"role": "system", "content": system_prompt}]
    for role, content in st.session_state.zoo_history:
        messages.append({"role": role, "content": content})

    def _stream_chunks():
        for chunk in llm.create_chat_completion(
            messages=messages, temperature=temperature, top_p=top_p, max_tokens=max_tokens, stream=True,
        ):
            delta = chunk["choices"][0]["delta"].get("content")
            if delta:
                yield delta

    with st.chat_message("assistant"):
        reply = st.write_stream(_stream_chunks())
    st.session_state.zoo_history.append(("assistant", reply))
