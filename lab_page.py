import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import model as model_mod
import tokenizer as tokenizer_mod
from explain_utils import show_bmatrix, show_rope_rotation, show_source
from gguf_inspect import inspect_file
from load_model import require_model

st.set_page_config(page_title="Qwen3 GGUF – Lab", page_icon="🔬", layout="wide")
st.title("🔬 Lab: Qwen3 von Grund auf")
st.caption(
    "Formel (LaTeX) + echter Code (live aus den Modulen gelesen) + Live-Zahlen aus deinem "
    "GGUF-Modell. Keine Blackbox, kein llama-cpp."
)

weights, tok, m = require_model()
cfg = weights.config
d = cfg.hidden_size

SECTIONS = [
    "Überblick",
    "Tokenizer",
    "Embedding",
    "Attention",
    "FFN",
    "Stacking Layers",
    "Output Head",
    "Sampling",
    "Anhang: GGUF-Datei",
]
section = st.sidebar.radio("Abschnitt", SECTIONS)


@st.cache_data(show_spinner="Rechne Vorwärtsdurchlauf (reines NumPy) ...")
def _cached_forward(_model, ids: tuple[int, ...], capture_attn_layer: int):
    """Forward-Pass, gecacht nach (Token-IDs, Layer). Ein Slider, der NICHT Teil
    dieses Schlüssels ist (z.B. 'Kopf', 'K' oder 'Eck-Breite'), löst also KEINE
    neue (teure) NumPy-Berechnung aus - nur ein schnelles Neuzeichnen."""
    return _model.forward(list(ids), capture_attn_layer=capture_attn_layer)


def _shared_inputs(need_layer: bool = True, text_help: str = "Löst einen neuen Vorwärtsdurchlauf aus."):
    """Gemeinsame Eingaben (Prompt, K, Eck-Breite, ggf. Layer) für alle Zahlen-Seiten.
    Gleiche session_state-Keys überall => der Prompt bleibt erhalten, wenn man
    zwischen Embedding/Attention/FFN/... wechselt, ohne ihn neu einzutippen."""
    text = st.text_input("Prompt:", value="Der Hund bellt", key="concrete_text", help=text_help)
    cols = st.columns(3 if need_layer else 2)
    K = cols[0].slider(
        "Anzeige-Dimensionen (K)", 4, min(50, d), min(20, d), key="concrete_k",
        help="Nur Anzeige - gerechnet wird immer mit allen Dimensionen, kein Neurechnen nötig.",
    )
    corner = cols[1].slider(
        "bmatrix-Eckbreite", 1, 4, 2, key="concrete_corner",
        help="Wie viele Zeilen/Spalten an JEDEM Rand der expliziten Matrix gezeigt werden, "
        "Rest wird als ⋯/⋮/⋱ zusammengefasst. Nur Anzeige, kein Neurechnen.",
    )
    layer = None
    if need_layer:
        layer = cols[2].slider(
            "Layer", 0, cfg.n_layers - 1, 0, key="concrete_layer",
            help="Welche Schicht gezeigt wird. Löst ebenfalls einen neuen Vorwärtsdurchlauf aus "
            "(gecacht - ein Wechsel von K/Eckbreite rechnet nicht neu).",
        )
    return text, K, corner, layer


def _slice_df(arr2d: np.ndarray, row_labels, col_prefix: str, k: int) -> pd.DataFrame:
    k = min(k, arr2d.shape[1])
    cols = [f"{col_prefix}{i}" for i in range(k)]
    return pd.DataFrame(np.round(arr2d[:, :k], 3), index=row_labels, columns=cols)


def _step(step_no: str, title: str, shape_before: str, op: str, shape_after: str):
    st.markdown(f"#### {step_no}. {title}")
    c1, c2, c3 = st.columns([1, 2, 1])
    c1.code(shape_before, language="text")
    c2.markdown(f"<div style='text-align:center; padding-top:6px;'>→ <b>{op}</b> →</div>", unsafe_allow_html=True)
    c3.code(shape_after, language="text")


def _prepared(need_layer: bool = True, warn_long: bool = False, text_help: str | None = None):
    """Holt Prompt+Einstellungen, encodiert, rechnet (gecacht) und gibt alles zurück,
    was die Zahlen-Seiten gemeinsam brauchen. Gibt None zurück, wenn (noch) kein
    Prompt eingegeben wurde - die aufrufende Seite sollte dann einfach returnen."""
    kwargs = {"need_layer": need_layer}
    if text_help is not None:
        kwargs["text_help"] = text_help
    text, K, corner, layer = _shared_inputs(**kwargs)
    if not text:
        return None
    ids = tuple(tok.encode(text))
    labels = [f"{tok.id_to_token[i]!r}" for i in ids]
    n = len(ids)
    if warn_long and n > 8:
        st.warning("Für die Lesbarkeit der Tabellen/Plots empfehlen sich max. ~8 Tokens.")
    trace = _cached_forward(m, ids, layer if layer is not None else 0)
    return {"text": text, "K": K, "corner": corner, "layer": layer, "ids": ids, "labels": labels, "n": n, "trace": trace}


# ----------------------------------------------------------------- Überblick
def render_overview():
    st.subheader("0. Die Grundidee in einem Bild")
    st.markdown(
        """
Stell dir vor, du bekommst den Satz *"Die Hauptstadt von Frankreich ist"* und sollst
ein einziges Wort ergänzen. Qwen3 macht genau das, nur rein rechnerisch:

> **Text rein → Zahlen → viele kleine Rechenschritte → Wahrscheinlichkeit für jedes
> mögliche nächste Wort raus.**
"""
    )
    st.subheader("1. Der Weg durch dieses Lab")
    st.markdown(
        """
Die Abschnitte links sind bewusst in der Reihenfolge, in der die Daten tatsächlich
fließen - jeder baut auf dem vorherigen auf, nichts wird doppelt erklärt:

1. **Tokenizer** – Text → Teilstücke → Zahlen (IDs).
2. **Embedding** – jede ID → ein Vektor (die "Bedeutung" im Modell).
3. **Attention** – Tokens schauen sich gegenseitig an (RMSNorm, Q/K/V, RoPE, GQA, Softmax).
4. **FFN** – pro Token eine unabhängige kleine Verarbeitung (SwiGLU).
5. **Stacking Layers** – Attention+FFN wiederholen sich 28×, mit Residual-Verbindungen dazwischen.
6. **Output Head** – letzter Vektor → ein Logit pro möglichem nächsten Token.
7. **Sampling** – Logits → Wahrscheinlichkeiten → ein konkretes nächstes Token.

Die **GGUF-Datei** selbst (wie das Modell auf der Festplatte gespeichert ist) ist als
Anhang ganz unten - interessant fürs Verständnis, aber kein Teil der eigentlichen Mathematik.
"""
    )
    st.subheader("2. Die konkreten Zahlen dieses Modells")
    c1, c2, c3 = st.columns(3)
    c1.metric("Schichten (Layer)", cfg.n_layers)
    c1.metric("Hidden Size", cfg.hidden_size)
    c2.metric("Attention-Köpfe (Q)", cfg.n_heads)
    c2.metric("Attention-Köpfe (K/V)", cfg.n_kv_heads)
    c3.metric("Vokabulargröße", f"{cfg.vocab_size:,}".replace(",", "."))
    c3.metric("Kontextlänge", f"{cfg.context_length:,}".replace(",", "."))


# ----------------------------------------------------------------- Tokenizer
def render_tokenizer():
    st.subheader("Warum überhaupt Byte-Level BPE?")
    st.markdown(
        r"""
Das Embedding ist eine Tabelle $E \in \mathbb{R}^{V \times d}$ mit fester Zeilenzahl $V$.
**Byte-Pair-Encoding (BPE)** startet bei einzelnen Bytes (256 mögliche Werte, *jede*
Zeichenkette darstellbar) und verschmilzt beim Training häufige Byte-Paare zu neuen
Tokens - häufige Wörter werden so zu einem einzigen Token, seltene fallen auf kleinere
Bausteine zurück.
"""
    )
    text = st.text_input("Satz:", value="Hallo, wie funktioniert Qwen3?", key="tok_text")
    if not text:
        return
    ids, steps = tok.encode(text, add_steps=True)

    st.subheader("Schritt A — Byte-Darstellung")
    st.latex(r"\text{byte\_repr}(w) = \text{byte\_to\_unicode}(b_1)\,\Vert\,\text{byte\_to\_unicode}(b_2)\,\Vert\,\cdots")
    st.dataframe(
        pd.DataFrame([{"Wort": s["text"], "Byte-Darstellung": s["byte_repr"]} for s in steps]),
        width="stretch", hide_index=True,
    )
    show_source(tokenizer_mod._byte_to_unicode)

    st.subheader("Schritt B — BPE-Merges")
    st.latex(
        r"i^\* = \underset{i}{\arg\min}\; \text{rank}(s_i, s_{i+1}), \qquad "
        r"s \leftarrow s_{1:i^\*} \,\Vert\, (s_{i^\*}{+}s_{i^\*+1}) \,\Vert\, s_{i^\*+2:}"
    )
    st.caption(
        "`Ġ` ist kein Tippfehler - so stellt der Byte-Encoder ein Leerzeichen dar "
        "(sichtbares Unicode-Zeichen statt eines unsichtbaren Bytes, siehe Schritt A)."
    )
    any_merge_shown = False
    for s in steps:
        if len(s["pieces"]) > 1:
            any_merge_shown = True
            st.write(f"`{s['byte_repr']}` → " + " + ".join(f"`{p}`" for p in s["pieces"]))
    if not any_merge_shown:
        st.info("Bei diesem Satz blieb jedes Wort ein einziges Token - keine Merges nötig. Probier ein längeres/selteneres Wort.")
    show_source(tokenizer_mod.BPETokenizer._bpe)

    st.subheader("Schritt C — IDs & Decoding")
    st.dataframe(
        pd.DataFrame([{"Token-ID": i, "Token-Text": tok.id_to_token[i]} for i in ids]),
        width="stretch", hide_index=True,
    )
    st.success(tok.decode(ids))
    show_source(tokenizer_mod.BPETokenizer.encode)

    with st.expander("Vorschau: was macht Embedding mit diesen IDs?"):
        st.caption(
            "Nur ein kurzer Blick auf die Verbindung zum nächsten Abschnitt - die vollständige "
            "Erklärung (Formel + Matrix) gibt es im Abschnitt **Embedding**."
        )
        embd = weights.tensors["token_embd.weight"]
        example_id = ids[0]
        row = embd[example_id].astype(np.float32)
        st.code(
            f"E[{example_id}]  # Token {tok.id_to_token[example_id]!r}\n"
            f"= [{', '.join(f'{v:.3f}' for v in row[:6])}, ... ]  # insgesamt {d} Zahlen",
            language="text",
        )


# ------------------------------------------------------------------ Embedding
def render_embedding():
    st.subheader("1. Von Token-IDs zu Vektoren")
    st.latex(r"X = E[\,\text{ids}\,] \in \mathbb{R}^{n \times d}")
    st.markdown(
        "Jede Token-ID ist nur ein Zeilenindex in eine große Tabelle $E$ (die Embedding-Matrix) - "
        "reines Nachschlagen, keine Multiplikation, keine Rechnung."
    )
    prep = _prepared(need_layer=False)
    if prep is None:
        return
    n, labels, K, corner, trace = prep["n"], prep["labels"], prep["K"], prep["corner"], prep["trace"]

    _step("1", "Embedding-Lookup", f"({n},) IDs", "X = E[ids]", f"({n}, {d})")
    st.latex(
        r"X_{i,j} = E_{\text{ids}_i,\, j}, \qquad i=0,\dots," + f"{n-1}" + r",\; j=0,\dots," + f"{d-1}"
    )
    x = trace.embeddings
    show_bmatrix(x, "X", corner)
    st.dataframe(_slice_df(x, labels, "dim", K), width="stretch")
    show_source(model_mod.Qwen3Model.forward)


# ------------------------------------------------------------------ Attention
def render_attention():
    st.subheader("2–11. Self-Attention: Tokens schauen sich gegenseitig an")
    prep = _prepared(need_layer=True)
    if prep is None:
        return
    n, labels, K, corner, layer, trace = prep["n"], prep["labels"], prep["K"], prep["corner"], prep["layer"], prep["trace"]
    x = trace.embeddings

    # ---- 2. RMSNorm ----------------------------------------------------
    _step("2", f"RMSNorm (attn_norm, Layer {layer})", f"({n}, {d})", "RMSNorm", f"({n}, {d})")
    st.latex(
        r"h_{i,j} = \frac{X_{i,j}}{\sqrt{\frac{1}{d}\sum_{k=0}^{d-1} X_{i,k}^2 + \epsilon}} \cdot \gamma_j,"
        r"\qquad \epsilon=" + f"{cfg.rms_eps:.1e}"
    )
    h = model_mod.rms_norm(x, weights.tensors[f"blk.{layer}.attn_norm.weight"], cfg.rms_eps)
    show_bmatrix(h, "h", corner)
    st.dataframe(_slice_df(h, labels, "dim", K), width="stretch")
    show_source(model_mod.rms_norm)

    # ---- 3. Q/K/V-Projektion -------------------------------------------
    Wq = weights.tensors[f"blk.{layer}.attn_q.weight"]
    _step("3", "Q/K/V-Projektion", f"h:({n}, {d})", "h × W_Qᵀ (analog K, V)", f"Q_roh:({n}, {cfg.n_heads * cfg.head_dim})")
    st.latex(
        r"Q_{\text{roh}\,i,p} = \sum_{j=0}^{d-1} h_{i,j} \cdot W_{Q\,[p,j]}, \qquad p=0,\dots,"
        f"{cfg.n_heads * cfg.head_dim - 1}"
        r" \quad (\text{analog } K_{\text{roh}}, V_{\text{roh}} \text{ mit } W_K, W_V)"
    )
    n_show = 4
    formula = " + ".join(f"({h[0, j]:.2f}×{float(Wq[0, j]):.2f})" for j in range(n_show))
    total = float((h[0, :].astype(np.float32) * Wq[0, :].astype(np.float32)).sum())
    st.caption(f"Eingesetzt für EINE konkrete Zahl (Token {labels[0]}, p=0), erste {n_show} von {d} Termen gezeigt:")
    st.code(f"Q_roh[{labels[0]}, 0] = {formula} + ... ({d - n_show} weitere Terme) = {total:.4f}", language="text")
    show_source(model_mod.Qwen3Model._lin)

    q_raw = m._lin(h, f"blk.{layer}.attn_q.weight").reshape(n, cfg.n_heads, cfg.head_dim)
    k_raw = m._lin(h, f"blk.{layer}.attn_k.weight").reshape(n, cfg.n_kv_heads, cfg.head_dim)
    v_raw = m._lin(h, f"blk.{layer}.attn_v.weight").reshape(n, cfg.n_kv_heads, cfg.head_dim)
    st.caption(f"Q_roh, Kopf 0 (von {cfg.n_heads}), nach Reshape in ({n}, Kopf, {cfg.head_dim}):")
    show_bmatrix(q_raw[:, 0, :], "Q^{(0)}_{\\text{roh}}", corner)
    st.dataframe(_slice_df(q_raw[:, 0, :], labels, "d", K), width="stretch")

    # ---- 4. QK-Norm ------------------------------------------------------
    _step("4", "QK-Norm (eigene RMSNorm pro Kopf, Qwen3-spezifisch)", "Q_roh, K_roh", "RMSNorm pro Kopf", "gleiche Shape")
    st.latex(
        r"Q_{i,h_{\text{idx}},p} = \frac{Q_{\text{roh}\,i,h_{\text{idx}},p}}"
        r"{\sqrt{\frac{1}{d_k}\sum_{q=0}^{d_k-1} Q_{\text{roh}\,i,h_{\text{idx}},q}^2 + \epsilon}} \cdot \gamma_p"
        r"\quad\text{(gleiche Formel wie Schritt 2, aber separat PRO KOPF statt über ganz } d\text{)}"
    )
    q_normed = model_mod.rms_norm(q_raw, weights.tensors[f"blk.{layer}.attn_q_norm.weight"], cfg.rms_eps)
    k_normed = model_mod.rms_norm(k_raw, weights.tensors[f"blk.{layer}.attn_k_norm.weight"], cfg.rms_eps)
    cq, ck = st.columns(2)
    with cq:
        st.caption("Q nach QK-Norm, Kopf 0:")
        show_bmatrix(q_normed[:, 0, :], "Q^{(0)}", corner)
        st.dataframe(_slice_df(q_normed[:, 0, :], labels, "d", K), width="stretch")
    with ck:
        st.caption("K nach QK-Norm, KV-Kopf 0 (wird gleich per GQA auf mehrere Q-Köpfe verteilt):")
        show_bmatrix(k_normed[:, 0, :], "K^{(0)}", corner)
        st.dataframe(_slice_df(k_normed[:, 0, :], labels, "d", K), width="stretch")

    # ---- 5. RoPE ----------------------------------------------------------
    _step("5", "RoPE (Rotation nach Position)", "Q, K wie oben", "Rotary Positional Embedding", "gleiche Shape")
    st.latex(
        r"\theta_k = \text{base}^{-2k/d_k},\quad k=0,\dots,\tfrac{d_k}{2}-1, \qquad \text{base}="
        f"{cfg.rope_freq_base:.0e}"
    )
    st.latex(
        r"""\begin{bmatrix} Q_{i,h,p} \\ Q_{i,h,p+d_k/2} \end{bmatrix}_{\text{neu}} =
        \begin{bmatrix} \cos(i\,\theta_p) & -\sin(i\,\theta_p) \\ \sin(i\,\theta_p) & \cos(i\,\theta_p) \end{bmatrix}
        \begin{bmatrix} Q_{i,h,p} \\ Q_{i,h,p+d_k/2} \end{bmatrix}"""
    )
    st.caption(
        "Genau eine 2D-Rotationsmatrix aus der linearen Algebra, einmal pro Frequenzpaar $k$ - "
        "niedrige $k$ drehen sich langsam über die Positionen, hohe $k$ schnell:"
    )
    cos, sin = model_mod.rope_cos_sin(n, cfg.head_dim, cfg.rope_freq_base)
    show_rope_rotation(cos, sin)
    q = model_mod.apply_rope(q_normed, cos, sin)
    st.caption("Q nach RoPE, Kopf 0 - vergleiche mit der Tabelle aus Schritt 4, die Werte haben sich gedreht:")
    show_bmatrix(q[:, 0, :], "Q^{(0)}_{\\text{rope}}", corner)
    st.dataframe(_slice_df(q[:, 0, :], labels, "d", K), width="stretch")
    show_source(model_mod.apply_rope)

    # ---- 6. GQA-Repeat ------------------------------------------------
    n_rep = cfg.n_heads // cfg.n_kv_heads
    _step("6", "Grouped-Query-Attention: K/V wiederholen", f"K,V:({n}, {cfg.n_kv_heads}, {cfg.head_dim})", f"repeat ×{n_rep}", f"K,V:({n}, {cfg.n_heads}, {cfg.head_dim})")
    st.latex(
        r"K_{\text{rep}}[:, h_{\text{idx}}, :] = K\!\left[:, \left\lfloor h_{\text{idx}} / r \right\rfloor, :\right],"
        r"\quad h_{\text{idx}}=0,\dots,H-1,\; r=H/H_{kv}=" + f"{n_rep}"
        r"\quad\text{(Spalte wird NICHT neu berechnet, nur dupliziert)}"
    )
    v_rep = np.repeat(v_raw, n_rep, axis=1)
    st.caption(
        f"Jeder der {cfg.n_heads} Query-Köpfe bekommt nun sein (ggf. mehrfach geteiltes) K/V-Paar: "
        f"Kopf 0..{n_rep - 1} teilen sich K/V-Kopf 0, Kopf {n_rep}..{2*n_rep-1} teilen sich K/V-Kopf 1, usw."
    )

    # ---- 7+8. Scores + Softmax -----------------------------------------
    _step("7+8", "Attention-Scores & Softmax (Kopf 0)", "Q, K_rep", "softmax(QKᵀ/√d_k + Maske)", f"({n}, {n})")
    st.latex(
        r"s_{i,j} = \frac{\sum_{p=0}^{d_k-1} Q_{i,0,p}\, K_{\text{rep}\,j,0,p}}{\sqrt{d_k}} + "
        r"\begin{cases} 0 & j \le i \\ -\infty & j > i \end{cases}"
        r"\qquad\qquad A_{i,j} = \frac{e^{s_{i,j}}}{\sum_{l=0}^{" + f"{n-1}" + r"} e^{s_{i,l}}}"
    )
    head = st.slider("Welcher Attention-Kopf fürs Diagramm?", 0, cfg.n_heads - 1, 0, key="attn_head_display")
    probs_head = trace.layers[layer].attn_scores[head]
    show_bmatrix(probs_head, "A^{(" + str(head) + ")}", corner)
    st.dataframe(pd.DataFrame(np.round(probs_head, 3), index=labels, columns=labels), width="stretch")
    # Heatmap: Größe hängt von n ab (klein bei wenigen Tokens), statt immer riesig/grell zu sein.
    side = float(np.clip(0.8 * n, 3.0, 6.0))
    fig, ax = plt.subplots(figsize=(side, side))
    im = ax.imshow(probs_head, cmap="viridis", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(n)); ax.set_xticklabels(labels, rotation=90, fontsize=8)
    ax.set_yticks(range(n)); ax.set_yticklabels(labels, fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.7)
    st.pyplot(fig, use_container_width=False)
    show_source(model_mod.softmax)

    # ---- 9+10. Gewichtete Summe + Output-Projektion --------------------
    st.latex(r"O_{i,h,p} = \sum_{j=0}^{" + f"{n-1}" + r"} A_{i,j}\, V_{\text{rep}\,j,h,p}")
    attn_out_per_head = probs_head[None, :, :] @ v_rep.transpose(1, 0, 2)
    _step("9", f"Gewichtete Summe (alle Köpfe, hier Kopf {head} gezeigt)", "softmax-Gewichte, V_rep", "probs × V", f"({n}, {cfg.head_dim}) pro Kopf")
    show_bmatrix(attn_out_per_head[0], "O^{(" + str(head) + ")}", corner)
    st.dataframe(_slice_df(attn_out_per_head[0], labels, "d", K), width="stretch")

    st.latex(
        r"O_{\text{flat}}[i, h\cdot d_k{+}p] = O_{i,h,p} \quad\text{(Köpfe nebeneinander verkettet)}"
        r"\qquad \text{attn\_out}_{i,j} = \sum_{q=0}^{" + f"{cfg.n_heads * cfg.head_dim - 1}" + r"} O_{\text{flat}\,i,q}\, W_{O\,[j,q]}"
    )
    attn_out_full = trace.layers[layer].x_after_attn - x
    _step("10", "Output-Projektion (alle Köpfe zusammen)", f"({n}, {cfg.n_heads * cfg.head_dim})", "× W_O", f"({n}, {d})")
    st.caption(f"attn_out nach W_O, über ALLE {cfg.n_heads} Köpfe:")
    show_bmatrix(attn_out_full, "\\text{attn\\_out}", corner)
    st.dataframe(_slice_df(attn_out_full, labels, "dim", K), width="stretch")

    # ---- 11. Residual 1 -------------------------------------------------
    _step("11", "Add (Residual 1)", f"x + attn_out, je ({n}, {d})", "x ← x + attn_out", f"({n}, {d})")
    st.latex(r"x_{i,j}^{\text{neu}} = x_{i,j} + \text{attn\_out}_{i,j} \quad\text{(elementweise, keine Matrix-Multiplikation)}")
    x_after_attn = trace.layers[layer].x_after_attn
    show_bmatrix(x_after_attn, "x^{(11)}", corner)
    st.dataframe(_slice_df(x_after_attn, labels, "dim", K), width="stretch")
    show_source(model_mod.Qwen3Model.forward)


# ------------------------------------------------------------------------ FFN
def render_ffn():
    st.subheader("12–15. Feed-Forward (SwiGLU): pro Token unabhängig")
    st.caption(
        "Im Unterschied zu Attention schaut hier KEIN Token auf ein anderes - jede Zeile "
        "von x wird unabhängig durch dieselben Gewichte geschickt."
    )
    prep = _prepared(need_layer=True)
    if prep is None:
        return
    n, labels, K, corner, layer, trace = prep["n"], prep["labels"], prep["K"], prep["corner"], prep["layer"], prep["trace"]
    x_after_attn = trace.layers[layer].x_after_attn

    _step("12", f"RMSNorm (ffn_norm, Layer {layer})", f"({n}, {d})", "RMSNorm", f"({n}, {d})")
    h2 = model_mod.rms_norm(x_after_attn, weights.tensors[f"blk.{layer}.ffn_norm.weight"], cfg.rms_eps)
    show_bmatrix(h2, "h_2", corner)
    st.dataframe(_slice_df(h2, labels, "dim", K), width="stretch")

    _step("13", "FFN: gate & up", f"({n}, {d})", "h2 × W_gateᵀ, h2 × W_upᵀ", f"2× ({n}, {cfg.ffn_size})")
    st.latex(
        r"\text{gate}_{i,q} = \sum_{j=0}^{d-1} h_{2\,i,j}\, W_{\text{gate}\,[q,j]}, \qquad"
        r"\text{up}_{i,q} = \sum_{j=0}^{d-1} h_{2\,i,j}\, W_{\text{up}\,[q,j]}, \qquad q=0,\dots," + f"{cfg.ffn_size-1}"
    )
    gate = m._lin(h2, f"blk.{layer}.ffn_gate.weight")
    up = m._lin(h2, f"blk.{layer}.ffn_up.weight")
    c1, c2 = st.columns(2)
    with c1:
        st.caption("gate"); show_bmatrix(gate, "\\text{gate}", corner)
        st.dataframe(_slice_df(gate, labels, "f", K), width="stretch")
    with c2:
        st.caption("up"); show_bmatrix(up, "\\text{up}", corner)
        st.dataframe(_slice_df(up, labels, "f", K), width="stretch")

    _step("14", "SiLU(gate) ⊙ up", f"2× ({n}, {cfg.ffn_size})", "SiLU(gate) · up (elementweise)", f"({n}, {cfg.ffn_size})")
    st.latex(
        r"\text{SiLU}(z) = z\cdot\sigma(z) = \frac{z}{1+e^{-z}}, \qquad "
        r"\text{gated}_{i,q} = \frac{\text{gate}_{i,q}}{1+e^{-\text{gate}_{i,q}}} \cdot \text{up}_{i,q}"
    )
    gated = model_mod.silu(gate) * up
    show_bmatrix(gated, "\\text{gated}", corner)
    st.dataframe(_slice_df(gated, labels, "f", K), width="stretch")
    show_source(model_mod.silu)

    _step("15", "FFN: down-Projektion", f"({n}, {cfg.ffn_size})", "× W_downᵀ", f"({n}, {d})")
    st.latex(r"\text{ffn\_out}_{i,j} = \sum_{q=0}^{" + f"{cfg.ffn_size-1}" + r"} \text{gated}_{i,q}\, W_{\text{down}\,[j,q]}")
    ffn_out = m._lin(gated, f"blk.{layer}.ffn_down.weight")
    show_bmatrix(ffn_out, "\\text{ffn\\_out}", corner)
    st.dataframe(_slice_df(ffn_out, labels, "dim", K), width="stretch")


# ---------------------------------------------------------------- Stacking
def render_stacking():
    st.subheader("16. Residual-Verbindung & warum 28 gleiche Schichten funktionieren")
    prep = _prepared(need_layer=True)
    if prep is None:
        return
    n, labels, K, corner, layer, trace = prep["n"], prep["labels"], prep["K"], prep["corner"], prep["layer"], prep["trace"]

    _step("16", "Add (Residual 2) — Eingang für die nächste Schicht", f"x + ffn_out, je ({n}, {d})", "x ← x + ffn_out", f"({n}, {d})")
    st.latex(r"x_{i,j}^{\text{neu}} = x_{i,j} + \text{ffn\_out}_{i,j}")
    x_after_ffn = trace.layers[layer].x_after_ffn
    show_bmatrix(x_after_ffn, "x^{(16)}", corner)
    st.dataframe(_slice_df(x_after_ffn, labels, "dim", K), width="stretch")
    st.caption(f"Dieses Ergebnis ist exakt der Input von Schritt 2 (RMSNorm) für Layer {layer + 1} (falls vorhanden) - die Schleife schließt sich.")
    st.info(f"Schritte 2–16 (Attention + FFN, je mit eigenen Gewichten) wiederholen sich insgesamt {cfg.n_layers}-mal.")

    st.markdown("##### Wie verändert sich der Vektor über alle 28 Schichten?")
    st.caption(
        "Die Länge (Norm) des letzten Token-Vektors nach jeder Schicht - weil Attention/FFN nur "
        "ADDIEREN (Residual-Verbindung), nicht ersetzen, wächst/verändert sich dieser Wert "
        "schrittweise statt bei jeder Schicht komplett neu zu starten."
    )
    norms = [float(np.linalg.norm(lt.x_after_ffn[-1])) for lt in trace.layers]
    fig2, ax2 = plt.subplots(figsize=(6, 2.6))
    ax2.plot(range(cfg.n_layers), norms, marker="o", markersize=3)
    ax2.set_xlabel("Layer"); ax2.set_ylabel(r"$\|x_{\text{letztes Token}}\|_2$")
    st.pyplot(fig2, use_container_width=False)


# ------------------------------------------------------------------- Output
def render_output_head():
    st.subheader("17–18. Output Head: letzter Vektor → ein Logit pro Vokabular-Wort")
    prep = _prepared(need_layer=False)
    if prep is None:
        return
    corner, trace = prep["corner"], prep["trace"]

    _step("17", "Finale RMSNorm (output_norm)", f"(n, {d})", "RMSNorm", f"(n, {d})")
    st.caption("Gleiche Formel wie Schritt 2, hier aber NACH der letzten (28.) Schicht.")

    _step("18", "Logits (Tied Embeddings)", f"letzte Zeile: ({d},)", "× Eᵀ", f"({cfg.vocab_size},)")
    st.latex(r"z_v = \sum_{j=0}^{d-1} h_{\text{letzte Zeile},j}\, E_{v,j}, \qquad v=0,\dots," + f"{cfg.vocab_size-1}")
    st.caption(
        "Qwen3 benutzt dieselbe Matrix $E$ wie beim Embedding (\"tied embeddings\") - spart "
        f"Parameter, weil keine zweite ({cfg.vocab_size}×{d})-Matrix nötig ist."
    )
    show_bmatrix(trace.logits[-1:, :], "z", corner)
    show_source(model_mod.Qwen3Model.forward)


# ------------------------------------------------------------------ Sampling
def render_sampling():
    st.subheader("19. Von Logits zu einem konkreten nächsten Token")
    st.latex(r"z = h_{\text{letztes Token}}\,E^\top \in \mathbb{R}^{V}; \qquad p_i = \frac{e^{z_i/T}}{\sum_j e^{z_j/T}}")
    st.markdown(
        "**Temperatur $T$** skaliert die Logits vor dem Softmax (höher = gleichmäßiger/zufälliger, "
        "niedriger = die Top-Logits dominieren stärker). **Top-k** schneidet danach alles außer "
        "den $k$ wahrscheinlichsten Tokens ab, bevor gezogen wird."
    )
    show_source(model_mod.softmax)

    prep = _prepared(need_layer=False, text_help="Zeigt die Top-Vorhersagen für diesen Prompt.")
    if prep is not None:
        K, trace = prep["K"], prep["trace"]
        _step("19", f"Softmax → Top-{K} von {cfg.vocab_size} möglichen nächsten Tokens", f"({cfg.vocab_size},)", "softmax, sortieren", f"Top-{K}")
        top_idx = np.argsort(-trace.probs)[:K]
        df_top = pd.DataFrame({"Token": [tok.id_to_token[i] for i in top_idx], "p": [float(trace.probs[i]) for i in top_idx]})
        df_top["p"] = (df_top["p"] * 100).round(2).astype(str) + " %"
        st.dataframe(df_top, width="stretch", hide_index=True)

    st.divider()
    st.subheader("Live ausprobieren: Schritt für Schritt generieren")
    st.latex(r"\mathcal{K} = \{\text{die } k \text{ größten } z_i\}")
    show_source(model_mod.Qwen3Model.generate)

    if "lab_gen_ids" not in st.session_state:
        st.session_state.lab_gen_ids = None
        st.session_state.lab_gen_prompt = ""

    gen_prompt = st.text_input("Prompt:", value="In einer kleinen Stadt lebte einmal", key="gen_prompt")
    c1, c2 = st.columns(2)
    temperature = c1.slider("Temperatur T", 0.1, 1.5, 0.7, 0.05, key="gen_temp")
    top_k = c2.slider("Top-k", 1, 100, 40, key="gen_topk")

    if st.button("Neu starten mit diesem Prompt"):
        st.session_state.lab_gen_ids = tok.encode(gen_prompt)
        st.session_state.lab_gen_prompt = gen_prompt

    if st.session_state.lab_gen_ids is None:
        st.info("Klicke auf **Neu starten**.")
        return

    st.success(tok.decode(st.session_state.lab_gen_ids))
    with st.spinner("Berechne z, p(T), Top-k ..."):
        gen_trace = m.forward(st.session_state.lab_gen_ids)

    df = pd.DataFrame(gen_trace.topk, columns=["Token", "p (T=1)"])
    df["p (T=1)"] = (df["p (T=1)"] * 100).round(2).astype(str) + " %"
    st.dataframe(df, width="stretch", hide_index=True)

    cc1, cc2 = st.columns(2)
    with cc1:
        choice = st.selectbox("Manuell wählen:", [t for t, _ in gen_trace.topk], key="gen_choice")
        if st.button("Token anhängen"):
            st.session_state.lab_gen_ids.append(tok.token_to_id[choice])
            st.rerun()
    with cc2:
        n_tokens = st.number_input("Automatisch erzeugen:", 1, 60, 15, key="gen_n")
        if st.button("Automatisch weiterschreiben"):
            with st.spinner("Generiere ..."):
                for next_id in m.generate(st.session_state.lab_gen_ids, max_new_tokens=n_tokens, temperature=temperature, top_k=top_k):
                    st.session_state.lab_gen_ids.append(next_id)
            st.rerun()

    if st.button("↺ Zurücksetzen"):
        st.session_state.lab_gen_ids = tok.encode(st.session_state.lab_gen_prompt or gen_prompt)
        st.rerun()


# ------------------------------------------------------------ Anhang: GGUF
def render_gguf_file():
    st.subheader("Anhang: Was ist eine .gguf-Datei überhaupt?")
    st.caption("Reine Datei-/Speicherformat-Frage - nicht Teil der Mathematik oben, aber gut zu wissen.")
    st.markdown(
        """
GGUF ist ein **binäres Container-Format**, aufgebaut aus drei Teilen hintereinander:

1. **Header** – Magic-Bytes + Versionsnummer + Anzahl Tensoren/Metadaten-Einträge.
2. **Metadaten** – Key-Value-Paare (Architektur, Hyperparameter wie Layer-Zahl,
   Tokenizer-Vokabular, Chat-Template, ...).
3. **Tensor-Infos + Rohdaten** – für jeden Gewichts-Tensor: Name, Shape,
   Quantisierungstyp, dann die eigentlichen (ggf. quantisierten) Bytes.

Alles unten liest **direkt aus deiner Datei** - nicht aus Dokumentation.
"""
    )

    path = st.session_state.get("_active_gguf_path")
    if path is None:
        st.warning("Keine .gguf-Datei gefunden.")
        return
    info = inspect_file(str(path))

    c1, c2, c3 = st.columns(3)
    c1.metric("Datei", path.name)
    c2.metric("Anzahl Tensoren", info["n_tensors"])
    c3.metric("Größe (Tensoren, quantisiert)", f"{info['total_bytes'] / 1e6:.1f} MB")

    st.subheader("Metadaten (Key-Value-Paare)")
    meta_filter = st.text_input("Filtern nach Schlüssel enthält ...", value="", key="meta_filter")
    rows = info["metadata_rows"]
    if meta_filter:
        rows = [r for r in rows if meta_filter.lower() in r["Schlüssel"].lower()]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True, height=350)
    st.caption(f"{len(rows)} von {len(info['metadata_rows'])} Metadaten-Einträgen angezeigt.")

    st.subheader("Tensoren (Gewichte)")
    tensor_filter = st.text_input(
        "Filtern nach Tensor-Name enthält ... (z.B. `blk.0.`, `attn_q`, `ffn_gate`)", value="", key="tensor_filter",
    )
    trows = info["tensor_rows"]
    if tensor_filter:
        trows = [r for r in trows if tensor_filter.lower() in r["Name"].lower()]
    st.dataframe(pd.DataFrame(trows), width="stretch", hide_index=True, height=350)
    st.caption(f"{len(trows)} von {len(info['tensor_rows'])} Tensoren angezeigt. Tipp: `blk.<N>.` zeigt nur Schicht N, z.B. `blk.0.`")
    show_source(inspect_file)


{
    "Überblick": render_overview,
    "Tokenizer": render_tokenizer,
    "Embedding": render_embedding,
    "Attention": render_attention,
    "FFN": render_ffn,
    "Stacking Layers": render_stacking,
    "Output Head": render_output_head,
    "Sampling": render_sampling,
    "Anhang: GGUF-Datei": render_gguf_file,
}[section]()
