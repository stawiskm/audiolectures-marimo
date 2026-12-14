"""Baut die Kursseite nach public/: exportiert die Lektionen und erzeugt die Startseite.

Aufruf:  uv run build.py
Aufbau, Titel und Exportart der Lektionen stehen in kurs.toml.
"""

import html
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

WURZEL = Path(__file__).parent
NOTEBOOKS = WURZEL / "notebooks"
AUSGABE = WURZEL / "public"
QUELLCODE = "https://github.com/stawiskm/audiolectures-marimo/blob/main/notebooks"
MODI = {"run", "edit", "lokal"}
AUTOSTART_AUS = '"auto_instantiate": false'
AUTOSTART_AN = '"auto_instantiate": true'


def kurs_laden():
    """Liest kurs.toml und prüft, dass es genau zu den Dateien in notebooks/ passt."""
    module = tomllib.loads((WURZEL / "kurs.toml").read_text(encoding="utf-8"))["modul"]
    lektionen = [lektion for modul in module for lektion in modul["lektion"]]

    eingetragen = [lektion["datei"] for lektion in lektionen]
    vorhanden = {pfad.name for pfad in NOTEBOOKS.glob("*.py")}
    if len(eingetragen) != len(set(eingetragen)):
        sys.exit("kurs.toml: Eine Datei ist mehrfach eingetragen.")
    if abweichung := vorhanden ^ set(eingetragen):
        sys.exit(f"kurs.toml und notebooks/ passen nicht zusammen: {sorted(abweichung)}")
    for lektion in lektionen:
        if lektion["modus"] not in MODI:
            sys.exit(f"kurs.toml: unbekannter Modus bei {lektion['datei']}")
    return module


def exportieren(lektion):
    """Exportiert eine Lektion als WebAssembly-Seite. Ein Fehler bricht den Build ab.

    --execute rechnet die Lektion beim Bauen einmal durch und bettet die Ergebnisse ein.
    So ist der Inhalt sofort da, während Python im Browser noch lädt.
    """
    ziel = AUSGABE / lektion["datei"].replace(".py", ".html")
    print(f"Exportiere {lektion['datei']} ({lektion['modus']})", flush=True)
    subprocess.run(
        [sys.executable, "-m", "marimo", "export", "html-wasm",
         str(NOTEBOOKS / lektion["datei"]), "-o", str(ziel), "--mode", lektion["modus"],
         "--execute"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    # Der Export übernimmt diese Einstellung nicht aus pyproject.toml. Ohne sie müssten
    # Studierende im edit-Modus jede Zelle zuerst von Hand starten.
    seite = ziel.read_text(encoding="utf-8")
    if seite.count(AUTOSTART_AUS) != 1:
        sys.exit("marimo hat das Exportformat geändert: Autostart lässt sich nicht setzen.")
    ziel.write_text(seite.replace(AUTOSTART_AUS, AUTOSTART_AN), encoding="utf-8")


def startseite(module):
    """Setzt die Lektionsliste in index_template.html ein."""
    teile = []
    for modul in module:
        teile.append(f"<h2>{html.escape(modul['titel'])}</h2>\n<ul>")
        for lektion in modul["lektion"]:
            nummer = lektion["datei"].split("_")[1]
            titel = html.escape(f"{nummer} {lektion['titel']}")
            if lektion["modus"] == "lokal":
                link, zusatz = f"{QUELLCODE}/{lektion['datei']}", " 💻 nur lokal"
            else:
                link, zusatz = lektion["datei"].replace(".py", ".html"), ""
            teile.append(f'  <li><a href="{link}">{titel}</a>{zusatz}</li>')
        teile.append("</ul>")

    vorlage = (WURZEL / "index_template.html").read_text(encoding="utf-8")
    seite = vorlage.replace("<!-- NOTEBOOK_LIST -->", "\n".join(teile))
    (AUSGABE / "index.html").write_text(seite, encoding="utf-8")


def main():
    module = kurs_laden()
    shutil.rmtree(AUSGABE, ignore_errors=True)
    AUSGABE.mkdir()
    for modul in module:
        for lektion in modul["lektion"]:
            if lektion["modus"] != "lokal":
                exportieren(lektion)
    # marimo legt eine Anleitung für KI-Assistenten bei, die nicht auf die Kursseite gehört.
    (AUSGABE / "CLAUDE.md").unlink(missing_ok=True)
    startseite(module)
    print(f"Fertig: {AUSGABE / 'index.html'}")


if __name__ == "__main__":
    main()
