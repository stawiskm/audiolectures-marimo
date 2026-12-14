"""Baut die Kursseite nach public/: exportiert die Lektionen und erzeugt die Startseite.

Aufruf:  uv run build.py
Aufbau, Titel und Exportart der Lektionen stehen in kurs.toml.
"""

import base64
import hashlib
import html
import json
import shutil
import subprocess
import sys
import tomllib
import urllib.request
from importlib.metadata import version
from pathlib import Path

WURZEL = Path(__file__).parent
NOTEBOOKS = WURZEL / "notebooks"
AUSGABE = WURZEL / "public"
QUELLCODE = "https://github.com/stawiskm/audiolectures-marimo/blob/main/notebooks"
MODI = {"run", "edit", "lokal"}
AUTOSTART_AUS = '"auto_instantiate": false'
AUTOSTART_AN = '"auto_instantiate": true'
ASSETS_LOKAL = "./assets/"
MARIMO_PAKET = f"npm/@marimo-team/frontend@{version('marimo')}"
ASSETS_CDN = f"https://cdn.jsdelivr.net/{MARIMO_PAKET}/dist/assets/"
ASSETS_LISTE = f"https://data.jsdelivr.com/v1/packages/{MARIMO_PAKET}?structure=flat"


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
    if ASSETS_LOKAL not in seite:
        sys.exit("marimo hat das Exportformat geändert: Verweise auf assets/ nicht gefunden.")
    seite = seite.replace(AUTOSTART_AUS, AUTOSTART_AN).replace(ASSETS_LOKAL, ASSETS_CDN)
    ziel.write_text(seite, encoding="utf-8")


def assets_auslagern():
    """Löscht public/assets/, nachdem geprüft ist, dass jsDelivr dieselben Dateien hat.

    Eine Lektion lädt rund 265 dieser Dateien. GitHub Pages sperrt nach einigen schnellen
    Aufrufen (Fehler 429), und die Seite bleibt weiss. Darum kommen sie von jsDelivr.
    """
    with urllib.request.urlopen(ASSETS_LISTE, timeout=60) as antwort:
        online = {datei["name"]: datei["hash"] for datei in json.load(antwort)["files"]}
    ordner = AUSGABE / "assets"
    for pfad in ordner.rglob("*"):
        if pfad.is_file():
            name = f"/dist/assets/{pfad.relative_to(ordner).as_posix()}"
            pruefsumme = base64.b64encode(hashlib.sha256(pfad.read_bytes()).digest()).decode()
            if online.get(name) != pruefsumme:
                sys.exit(f"jsDelivr hat nicht dieselbe Datei wie marimo: {name}")
    shutil.rmtree(ordner)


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
    assets_auslagern()
    # marimo legt eine Anleitung für KI-Assistenten bei, die nicht auf die Kursseite gehört.
    (AUSGABE / "CLAUDE.md").unlink(missing_ok=True)
    startseite(module)
    print(f"Fertig: {AUSGABE / 'index.html'}")


if __name__ == "__main__":
    main()
