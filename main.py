import subprocess
import sys
from pathlib import Path

import streamlit as st
from streamlit import runtime

WORKSPACE = Path(__file__).resolve().parent

if __name__ == "__main__" and not runtime.exists():
    try:
        result = subprocess.run(
            [sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve()), *sys.argv[1:]],
            check=False,
        )
    except KeyboardInterrupt:
        raise SystemExit(130)
    except OSError as exc:
        print(f"Could not start Streamlit: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    raise SystemExit(result.returncode)

st.set_page_config(page_title="Qwen3 GGUF", page_icon="🧩", layout="wide")

from bootstrap import ensure_dependencies  

_install_notice = st.empty()


def _report_install(f, missing):
    _install_notice.info(
        f"⏳ Erster Start: installiere {len(missing)} fehlende(s) Paket(e) aus `{f.name}` "
        f"({', '.join(missing)}). Das dauert nur beim allerersten Start."
    )


with st.spinner("Prüfe Abhängigkeiten (nur beim ersten Start nötig) ..."):
    newly_installed = ensure_dependencies(progress=_report_install)
if newly_installed:
    _install_notice.success("Abhängigkeiten installiert. Lade neu ...")
    st.rerun()

pages = [
    st.Page(str(WORKSPACE / "chat_page.py"), title="Chat", icon="💬", url_path="chat"),
    st.Page(str(WORKSPACE / "lab_page.py"), title="Lab", icon="🔬", url_path="lab"),
    st.Page(str(WORKSPACE / "chat_zoo_page.py"), title="Zoo-Chat", icon="🗂️", url_path="zoo-chat"),
]
st.navigation(pages, position="sidebar").run()
