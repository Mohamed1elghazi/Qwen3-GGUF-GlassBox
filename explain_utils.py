"""Kleine Helfer, um zu jedem Rechenschritt sowohl die Formel (LaTeX) als auch
den TATSÄCHLICH ausgeführten Python-Code direkt nebeneinander zu zeigen.
`show_source` liest den Code live aus den Modulen (inspect.getsource) - das
ist also garantiert der Code, der gerade wirklich läuft, kein separates
Beispiel, das aus der Doku-Datei verrotten könnte.
"""
from __future__ import annotations

import inspect

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st


def show_source(func_or_obj, title: str = "💻 Code, der das oben berechnet"):
    """Zeigt den Quellcode einer Funktion/Methode in einem Expander an."""
    try:
        src = inspect.getsource(func_or_obj)
    except (OSError, TypeError) as exc:
        src = f"# Quellcode konnte nicht gelesen werden: {exc}"
    with st.expander(title, expanded=False):
        st.code(src, language="python")


def bmatrix_corners(arr, name: str = "X", corner: int = 2, fmt: str = "{:.2f}"):
    """Baut eine LaTeX-bmatrix mit ECHTEN Rand-Indizes (0..r-1, 0..c-1) statt
    stillem Abschneiden: zeigt die ersten/letzten `corner` Zeilen & Spalten,
    dazwischen \\cdots / \\vdots / \\ddots - die wahre Shape bleibt also immer
    sichtbar, auch wenn nur die Ecken gedruckt werden (kein Verlust der
    strukturellen Information, nur der mittleren Werte).

    Gibt (shape_latex, matrix_latex) zurück - zwei separate st.latex()-fähige
    Strings.
    """
    arr = np.asarray(arr)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    r, c = arr.shape

    def axis_indices(n: int):
        if n <= 2 * corner + 1:
            return list(range(n)), False
        return list(range(corner)) + [None] + list(range(n - corner, n)), True

    rows, _ = axis_indices(r)
    cols, _ = axis_indices(c)

    lines = []
    for ri in rows:
        cells = []
        for ci in cols:
            if ri is None and ci is None:
                cells.append(r"\ddots")
            elif ri is None:
                cells.append(r"\vdots")
            elif ci is None:
                cells.append(r"\cdots")
            else:
                cells.append(fmt.format(float(arr[ri, ci])))
        lines.append(" & ".join(cells))
    body = r" \\ ".join(lines)

    shape_latex = rf"{name} \in \mathbb{{R}}^{{{r}\times {c}}} \;=\; \lbrack {r},\, {c} \rbrack"
    matrix_latex = rf"{name} = \begin{{bmatrix}} {body} \end{{bmatrix}}"
    return shape_latex, matrix_latex


def show_bmatrix(arr, name: str = "X", corner: int = 2, fmt: str = "{:.2f}"):
    """Rendert Shape-Annotation + explizite bmatrix direkt via st.latex()."""
    shape_latex, matrix_latex = bmatrix_corners(arr, name=name, corner=corner, fmt=fmt)
    st.latex(shape_latex)
    st.latex(matrix_latex)


def show_rope_rotation(cos: np.ndarray, sin: np.ndarray, positions=(0, 1, 2, 3, 5, 8)):
    """Zeigt, wie RoPE einen 2D-Unterraum je nach Position dreht - für eine
    niedrige und eine hohe Frequenz nebeneinander. `cos`/`sin` kommen direkt aus
    `rope_cos_sin()` (also den echten Winkeln dieses Modells); gezeigt wird ein
    willkürlicher Einheitsvektor (1, 0), NICHT ein echter Q/K-Wert - reine
    Veranschaulichung der Rotationsmatrix aus der Formel oben, die Studierende
    schon aus der linearen Algebra kennen."""
    half = cos.shape[-1] // 2
    idx_low, idx_high = 0, max(half - 1, 0)
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.4))
    cmap = plt.cm.viridis
    for ax, idx, title in zip(
        axes, (idx_low, idx_high), (f"niedrige Frequenz (k={idx_low})", f"hohe Frequenz (k={idx_high})")
    ):
        ax.set_title(title, fontsize=9)
        ax.set_xlim(-1.25, 1.25); ax.set_ylim(-1.25, 1.25)
        ax.axhline(0, color="gray", lw=0.5, zorder=0)
        ax.axvline(0, color="gray", lw=0.5, zorder=0)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        valid = [p for p in positions if p < cos.shape[0]]
        for i, pos in enumerate(valid):
            c, s = float(cos[pos, idx]), float(sin[pos, idx])
            color = cmap(i / max(len(valid) - 1, 1))
            ax.arrow(0, 0, c, s, head_width=0.06, length_includes_head=True, color=color, linewidth=1.5)
            ax.annotate(f"pos={pos}", (c * 1.15, s * 1.15), fontsize=7, ha="center", color=color)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=False)


def math_and_code(latex: str, func_or_obj, caption: str | None = None):
    """Formel + zugehöriger Code direkt untereinander - der Standard-Baustein
    für jeden Rechenschritt auf diesen Seiten."""
    st.latex(latex)
    if caption:
        st.caption(caption)
    show_source(func_or_obj)
