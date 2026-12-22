# Qwen3 GGUF – Chat & Lab

Minimaler Hub mit genau zwei Seiten, beide laden dasselbe GGUF-Modell aus
`models/` - **ohne llama-cpp**, komplett selbst nachgebaut in NumPy:

- **💬 Chat** – normaler Chat (ChatML-Format) mit deinem GGUF-Modell.
- **🔬 Lab** – Schritt-für-Schritt-Erklärung (Tokenizer, Embedding, Attention,
  Textgenerierung) mit Formeln (LaTeX) und dem tatsächlich ausgeführten Code
  direkt nebeneinander.

## Dateien

- `main.py` – Einstiegspunkt, installiert beim ersten Start automatisch
  fehlende Pakete aus `requirements.txt` (siehe `bootstrap.py`).
- `gguf_loader.py` – liest die GGUF-Datei, entpackt Q4_K/Q6_K-Quantisierung.
- `tokenizer.py` – Byte-Level-BPE von Hand, inkl. Sonder-Token (`<|im_start|>` etc.).
- `model.py` – Vorwärtsdurchlauf: RMSNorm, RoPE, Grouped-Query-Attention mit
  Qwen3s Q/K-Norm, SwiGLU-FFN.
- `load_model.py` – findet/lädt die GGUF-Datei aus `models/`, gecacht für
  beide Seiten gemeinsam.
- `chat_page.py`, `lab_page.py` – die zwei Seiten.

## Setup

```powershell
# 1. .gguf-Datei(en) ablegen
#    models\qwen3-0.6b.gguf

# 2. starten (installiert fehlende Pakete automatisch)
.\.venv\Scripts\python.exe .\main.py
```

Falls du mehrere Modelle in `models/` hast, erscheint eine Auswahl in der
Sidebar. Alternativ: Umgebungsvariable `QWEN3_GGUF_PATH` auf eine beliebige
Datei setzen.

## Hinweise

- Laden dauert beim ersten Mal ca. 10–30 s (Dequantisierung), danach gecacht.
- Generierung läuft in reinem NumPy (~1 Token/s) - bewusst, damit jeder
  Rechenschritt nachvollziehbar bleibt, nicht für produktive Geschwindigkeit.
- Nur getestet mit Qwen3-Architektur-GGUFs (`general.architecture == "qwen3"`).
