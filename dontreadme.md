 
Damit alles in deinem Projekt reibungslos zusammenpasst, musst du dir ein Agent-Skill-System wie ein Gehirn mit Nachschlagewerk vorstellen, das direkt neben deinem eigentlichen Programmcode liegt.
Du trennst dabei strikt zwischen deinem ausführbaren Code (Python & PowerShell) und den Anweisungen für die KI (.agents/skills/).

1. Die komplette Projekt-Struktur

So sieht dein Projektordner aus, wenn alles sauber zusammengebaut ist:
text
mein-projekt/
│
├── .agents/                         <-- 1. DAS GEHIRN (für deinen KI-Editor)
│   └── skills/
│       └── powershell-bridge/
│           ├── SKILL.md             <-- Hauptregeln für die KI
│           └── references/
│               └── ps-standards.md  <-- Detailwissen (z. B. Encoding-Tricks)
│
├── scripts/                         <-- 2. DEINE POWERSHELL-LOGIK
│   └── worker.ps1                   <-- Das echte PowerShell-Skript
│
├── main.py                          <-- 3. DEIN PYTHON-CODE (steuert alles)
└── requirements.txt                 <-- Deine Python-Pakete
Verwende Code mit Vorsicht.

2. Wie die 3 Teile zusammenarbeiten


Teil A: Dein PowerShell-Skript (scripts/worker.ps1)

Hier liegt deine Windows-Logik. Es nimmt Daten über stdin entgegen, verarbeitet sie und gibt das Ergebnis über stdout wieder aus.
powershell
# UTF-8 erzwingen, damit Python Umlaute versteht
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

# Daten von Python (stdin) einlesen
$eingabe = [Console]::In.ReadToEnd().Trim()

# Verarbeitung durchführen und Ergebnis an stdout senden
$ergebnis = "PowerShell hat empfangen: " + $eingabe.ToUpper()
Write-Output $ergebnis
Verwende Code mit Vorsicht.

Teil B: Dein Python-Code (main.py)

Python startet das PowerShell-Skript über subprocess, schiebt Daten rein und liest die Antwort aus.
python
import subprocess
from pathlib import Path

def run_ps_worker(daten: str) -> str:
    skript_pfad = Path(__file__).parent / "scripts" / "worker.ps1"
    
    prozess = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(skript_pfad)],
        input=daten,
        text=True,
        encoding="utf-8",
        capture_output=True
    )
    
    if prozess.returncode != 0:
        raise RuntimeError(f"PowerShell Fehler: {prozess.stderr}")
        
    return prozess.stdout.strip()

if __name__ == "__main__":
    antwort = run_ps_worker("Hallo Projekt")
    print(antwort)
Verwende Code mit Vorsicht.

Teil C: Dein Skill (.agents/skills/powershell-bridge/SKILL.md)

Das ist der Bauplan für deine KI. Wenn du morgen zu deiner KI sagst: „Bau mir ein neues PowerShell-Skript für die Benutzerverwaltung ein“, liest die KI diese Datei und baut das neue Skript exakt nach deinem Muster in scripts/ ein und verknüpft es in main.py.
markdown
---
name: powershell-bridge
description: "Nutze diesen Skill, wenn neue PowerShell-Funktionen in dieses Python-Projekt eingebaut oder bearbeitet werden. Trigger: powershell, ps1, worker, stdin, stdout, subprocess."
---

# Projekt-Architektur: Python + PowerShell

## Aufbau des Projekts
- Alle PowerShell-Skripte liegen im Ordner `scripts/` als `.ps1`-Dateien.
- Python ruft diese Skripte ausschließlich über `subprocess.run` auf.

## Regeln beim Erstellen neuer Funktionen
1. **Kein Inline-Code:** Schreibe keine langen PowerShell-Befehle direkt in Python-Strings. Erstelle immer eine neue `.ps1`-Datei in `scripts/`.
2. **Kommunikation:** Übergebe Daten von Python an PowerShell immer über `stdin` (`input=...`) und lies Ergebnisse über `stdout` aus.
3. **Encoding:** Jede `.ps1`-Datei MUSS in der ersten Zeile `[Console]::OutputEncoding = [System.Text.Encoding]::UTF8` enthalten.
4. **Aufruf-Standard:** Nutze in Python immer die Flags `-NoProfile` und `-ExecutionPolicy Bypass`.
Verwende Code mit Vorsicht.

3. Was passiert jetzt in der Praxis?

1. Ohne KI: Dein Programm läuft ganz normal über python main.py. Der Ordner .agents wird von Python komplett ignoriert – er stört dein Programm also überhaupt nicht.
2. Mit KI (z. B. Cursor, Claude Code, Copilot): Sobald du in deinem Editor eine Aufgabe stellst, scannt die KI automatisch den .agents/skills/-Ordner. Sie sieht deine SKILL.md, versteht sofort deine Projektstruktur (scripts/ + main.py) und schreibt neuen Code, der zu 100 % zu deinem bestehenden System passt.
3. Im Team / auf GitHub: Wenn du den .agents/-Ordner mit in dein Git-Repository hochlädst, hat jeder andere Entwickler (oder du selbst auf einem anderen PC) sofort dieselben KI-Regeln parat.
Möchtest du, dass ich dir ein kleines Setup-Skript (in Python oder PowerShell) schreibe, das dir diese komplette Ordnerstruktur inklusive der Dateien mit einem Klick in deinem Projektordner anlegt?