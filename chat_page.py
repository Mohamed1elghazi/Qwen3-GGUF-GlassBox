import threading
import time

import streamlit as st

from load_model import require_model

st.set_page_config(page_title="Qwen3 GGUF – Chat", page_icon="💬", layout="wide")
st.title("💬 Chat")
st.caption(
    "Spricht direkt mit deinem GGUF-Modell – über unseren eigenen Tokenizer/Forward-Pass "
    "(model.py), nicht über llama-cpp. Reines NumPy, daher bewusst langsam (~1 Token/s)."
)

weights, tok, m = require_model()
cfg = weights.config
SPECIALS = ["<|im_start|>", "<|im_end|>"]

with st.sidebar:
    st.subheader("Einstellungen")
    system_prompt = st.text_area(
        "System-Prompt", value="Du bist ein hilfreicher Assistent.", height=80,
        help="Wird vor jeder Konversation als <|im_start|>system-Block vorangestellt.",
    )
    temperature = st.slider(
        "Temperatur", 0.1, 1.5, 0.7, 0.05,
        help="Höher = zufälliger/kreativer, niedriger = vorhersagbarer. Skaliert die Logits vor dem Softmax.",
    )
    top_k = st.slider(
        "Top-k", 1, 100, 40,
        help="Nur aus den k wahrscheinlichsten Tokens wird gezogen - verhindert unwahrscheinliche Ausreißer.",
    )
    max_new_tokens = st.slider(
        "Max. neue Tokens pro Antwort", 10, 200, 60,
        help="Bei reinem NumPy (~1 Token/s) kann das Maximum mehrere Minuten dauern - "
        "jederzeit mit ⏹ Stop abbrechbar.",
    )
    if st.button("🗑️ Verlauf löschen"):
        st.session_state.chat_history = []
        st.session_state.gen = None
        st.rerun()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of (role, content)
if "gen" not in st.session_state:
    st.session_state.gen = None  # active generation state dict, or None while idle


def build_prompt(history: list[tuple[str, str]], system: str) -> str:
    parts = []
    if system.strip():
        parts.append(f"<|im_start|>system\n{system.strip()}<|im_end|>\n")
    for role, content in history:
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def _generate_worker(model, token_ids, max_new_tokens, temperature, top_k, state):
    """Läuft in einem eigenen Thread. Streamlit kann Widget-Klicks (den ⏹-Button)
    erst verarbeiten, wenn das Hauptskript nicht mehr blockiert ist - läuft die
    Generierung also im Hauptthread, ist 'Stop' bis zum Ende wirkungslos. Hier
    läuft nur das reine NumPy-Rechnen separat; auf Streamlit-APIs greift dieser
    Thread nirgends zu, nur auf das gemeinsame `state`-dict."""
    try:
        for next_id in model.generate(
            token_ids, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k
        ):
            if state["stop"].is_set():
                break
            state["ids"].append(next_id)
    finally:
        state["done"] = True


for role, content in st.session_state.chat_history:
    with st.chat_message(role):
        st.write(content)

is_generating = st.session_state.gen is not None

user_input = st.chat_input(
    "Schreib etwas ..." if not is_generating else "Warte, bis die Antwort fertig ist ...",
    disabled=is_generating,
)
if user_input:
    st.session_state.chat_history.append(("user", user_input))

    prompt = build_prompt(st.session_state.chat_history, system_prompt)
    prompt_ids = tok.encode_with_specials(prompt, SPECIALS)

    state = {"ids": [], "done": False, "stop": threading.Event(), "started": time.time()}
    st.session_state.gen = state
    threading.Thread(
        target=_generate_worker,
        args=(m, prompt_ids, max_new_tokens, temperature, top_k, state),
        daemon=True,
    ).start()
    st.rerun()

if st.session_state.gen is not None:

    @st.fragment(run_every=0.2)
    def render_active_generation():
        state = st.session_state.gen
        if state is None:
            return
        with st.chat_message("assistant"):
            placeholder = st.empty()
            text = tok.decode(state["ids"])
            elapsed = time.time() - state["started"]
            n_tok = len(state["ids"])
            rate = n_tok / elapsed if elapsed > 0 else 0.0

            if state["done"]:
                reply = text.strip()
                placeholder.write(reply or "_(keine Antwort generiert, ggf. mit Stop abgebrochen)_")
                st.caption(f"{n_tok} Tokens in {elapsed:.1f}s ({rate:.2f} Token/s)")
                st.session_state.chat_history.append(("assistant", reply))
                st.session_state.gen = None
                st.rerun()
            else:
                placeholder.write(text + " ▌")
                c1, c2 = st.columns([3, 1])
                c1.caption(f"{n_tok} Tokens generiert · {rate:.2f} Token/s")
                if c2.button("⏹ Stop", key="stop_gen", help="Bricht die Generierung sofort ab."):
                    state["stop"].set()

    render_active_generation()
