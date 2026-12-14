# TODO / Roadmap

Ziel: Ein Selbstlernkurs auf GitHub Pages, der Studierende von null bis zur selbstständigen
Audio-/Sprachanalyse mit Python führt (Physik → Biologie → Signalverarbeitung → Sprachmerkmale
→ eigenes Programmieren). Alle fachlichen Aussagen literaturgestützt.

Legende: `[ ]` offen · `[~]` in Arbeit · `[x]` erledigt · **(F)** = braucht Entscheidung, siehe
„Offene Fragen“ unten.

---

## Entscheidungen (Stand 14.12.2026)

| Thema | Entscheidung | Folge für die Umsetzung |
|---|---|---|
| Zielgruppe | Gesundheit/Logopädie, Life Sciences/Biologie **und** Technik/Informatik | Gemischtes Publikum: Kerntext ohne höhere Mathe; aufklappbare Boxen „🔬 Vertiefung Mathe/Technik“ und „🩺 Klinik“, damit jede Gruppe ihre Tiefe wählt. |
| Code im Browser | **Erst Ansicht, später Code** | Alle Browser-Lektionen im `edit`-Modus. In Modul 1 ist nur die Übungszelle sichtbar, der übrige Code ist eingeklappt (`hide_code=True`); ab Modul 2 ist auch der Demo-Code sichtbar. Python-Lektionen in Modul 0 zeigen den Code ebenfalls. |
| librosa / Praat / openSMILE | **Lokale Lektionen** | Betroffene Lektionen (L11–L19) auf der Startseite und im Lektionskopf als „💻 lokal ausführen“ kennzeichnen; im Browser nur eine Vorschau/Anleitung; eine gut getestete lokale Installationsanleitung (uv) wird Pflicht, spätestens vor L11. |
| Verständnisfragen | **Musterantwort zum Aufklappen** | In allen Lektionen „kopiere in den Chat“ ersetzen; für jede Frage eine literaturgestützte Musterantwort schreiben. |
| Wechsel auf lokal | **Eigene Lektion vor L11** | Neue Lektion „Lokal arbeiten“ zwischen L10 und L11 (uv, Repository holen, Notebook starten, Fehlerbehebung). |
| Vorwissen | **Bachelor, ab 3. Semester** | Papers lesen, erste Statistik und Methodik sind bekannt; Programmieren, Akustik und Signalverarbeitung beginnen bei null. |
| Schwerpunkt | **Sprache/Stimme** | Wie bisher, mit Anwendungen in Klinik und Forschung. Musik, Umweltgeräusche und Bioakustik sind nicht Teil des Kurses. |
| Sprache | **Deutsch + Schweizerdeutsch-Beispiele** | Texte Deutsch, Fachbegriffe auch Englisch; Schweizerdeutsche Beispiele vor allem in L05 (Vokale) und L16 (Prosodie). |
| Rahmen | **Reines Selbststudium** | Keine Bewertung, kein Zeitplan. Abschlussprojekt freiwillig, mit Checkliste zur Selbstkontrolle statt Bewertungsraster. |
| Audiodaten | **Eigene Aufnahmen + offener Datensatz** | Upload eigener Dateien (im Browser oder lokal verarbeitet); dazu ein frei lizenzierter Beispieldatensatz, der noch recherchiert wird. |
| Lizenz | **CC BY 4.0 (Texte) + MIT (Code)** | Zwei Lizenzdateien; Rechteinhaber vorher klären (siehe Offene Fragen). |
| `demo.py` | **Löschen** | Erledigt; die Bedienung von marimo erklärt neu Lektion 0.1. |

---

## Bestandsaufnahme (Stand 14.12.2026)

- 19 Lektionen in `notebooks/` (Modul 1: L01–05, Modul 2: L06–12, Modul 3: L13–19).
- Lektionen sind didaktisch einheitlich aufgebaut (Lernziele, Theorie + Demo, Faustregeln,
  typische Fehler, Übung mit Lösung, Verständnisfragen, Literatur mit 5–20 Quellen).
- Alle Audiobeispiele sind **synthetisch** erzeugt. Es gibt **keinen Upload eigener
  Audiodateien** und keine Mikrofonaufnahme.
- Remote zeigt bereits auf GitHub: `github.com/stawiskm/audiolectures-marimo`.

### Gefundene technische Probleme
1. **Verständnisfragen verweisen auf „den Chat“** (alle 19 Lektionen), den es auf der Seite
   nicht gibt. → Phase 4
2. **Eingaben gehen beim Neuladen verloren** (Textfelder, Code-Änderungen im Browser).
3. Die Startseite ist noch eine einfache Liste ohne Anleitung. → Phase 3

---

## Phase 1 – Umzug GitLab → GitHub (Infrastruktur)

- [x] `.github/workflows/deploy.yml`: baut bei jedem Push und Pull Request, veröffentlicht nur `main`.
- [x] `build.py` ersetzt `export.sh` und `generate_index.py`. Aufbau, Titel und Exportart jeder
      Lektion stehen in `kurs.toml`. Ein Fehler in einer Lektion bricht den Build ab.
- [x] `.gitlab-ci.yml` und `notebooks/demo.py` entfernt.
- [x] `pyproject.toml` umbenannt, marimo von 0.17.7 auf 0.26.1 aktualisiert, Python 3.13 für den Build.
- [x] Code von Text-, Frage- und Lösungszellen eingeklappt (sonst sieht man im `edit`-Modus
      Markdown-Quelltext und die Lösungen vor dem Versuch).
- [x] Seite unter dem Pfad `/audiolectures-marimo/` lokal getestet.
- [x] Umzug in `main` übernommen und veröffentlicht (14.12.2026).
- [x] In GitHub *Settings → Pages → Source: GitHub Actions* aktiviert.
- [x] Veröffentlichte Seite geprüft (14.12.2026, Chrome/macOS): Links, L01–L10, alle 33 Töne, Übung in L01.
- [x] Läufe desselben Branches werden nacheinander veröffentlicht, damit ein älterer Stand nie den
      neueren überschreibt.
- [ ] Lizenzdateien anlegen: CC BY 4.0 für Texte, MIT für Code; Rechteinhaber vorher klären **(F)**.

## Phase 2 – WASM-Tauglichkeit klären und lösen

- [x] Alle Lektionen im Browser getestet (14.12.2026, Pyodide 314.0.0):
      L01–L10 laufen, L11–L19 nicht. librosa braucht `numba` und ein neueres `soxr`; für
      `praat-parselmouth` und `opensmile` gibt es keine Browser-Pakete.
- [x] Alle 19 Lektionen laufen lokal fehlerfrei durch (`marimo export html --sandbox`, macOS).
- [x] Lösungsstrategie gewählt: **lokale Lektionen** (siehe Entscheidungen).
- [x] Ton im Browser repariert: Python 3.14 nennt WAV `audio/vnd.wave`, Chrome spielt das nicht ab.
      Die Import-Zelle jeder Lektion setzt den Typ auf `audio/wav`. **Neue Lektionen mit Ton brauchen
      dieselbe Zeile.** Geprüft: alle 33 Töne in L01–L10.
- [x] Ladezeit beim Erstbesuch (Chrome, leerer Zwischenspeicher, schneller Rechner und Anschluss):
      Text nach 1 s, bedienbar nach 9–14 s.
- [x] Weisse Seite (früher bei L06 beobachtet) geklärt: Eine Seite lädt rund 270 Dateien auf einmal.
      Der einfache Testserver `python -m http.server` wies einen Teil ab, und wenn eine wichtige Datei
      fehlt, bleibt die Seite weiss. Mit einem Server ohne diese Grenze: 0 von 40 Aufrufen.
- [x] GitHub Pages sperrte nach 11 schnellen Aufrufen vorübergehend (Fehler 429), und die Seite blieb
      weiss. Die marimo-Dateien kommen darum neu von jsDelivr: 1 statt 264 Anfragen pro Lektion an
      GitHub. Lokal geprüft: 0 von 20 schnellen Aufrufen weiss.
- [ ] Nach der Veröffentlichung prüfen, dass die Sperre auf der echten Seite nicht mehr auftritt.
- [ ] Leere Phase beim Laden: Der vorgerechnete Text verschwindet rund 2 s lang, bis Python bereit ist
      (auf langsamen Geräten länger). Die Startseite weist darauf hin; besser wäre eine Ladeanzeige
      in der Lektion.
- [ ] Ladezeit auf langsamen Geräten und Verbindungen prüfen, dazu Firefox und Safari.
- [ ] Für lokale Lektionen eine Vorschauseite erzeugen (Lernziele, Inhalt, „So startest du diese
      Lektion lokal“). Bis dahin verlinkt die Startseite auf den Quellcode bei GitHub.
- [ ] Lokale Installationsanleitung für Windows/macOS/Linux schreiben und auf frischen
      Rechnern testen (uv, `marimo edit --sandbox`), inkl. Fehlerbehebung.

## Phase 3 – Startseite (Intro-Page)

- [ ] `index_template.html` neu gestalten (Deutsch), mit:
  - Begrüssung, Ziel des Kurses, Zielgruppe, Voraussetzungen („wir beginnen bei null“);
  - **Anleitung: So arbeitest du hier** – Modul für Modul, Lektion für Lektion; Aufbau einer
    Lektion; Zeitaufwand; Hinweis „Eingaben werden nicht gespeichert“;
  - Lernpfad-Grafik (Module 0–4) mit Lektionen in Reihenfolge, Titel + Kurzbeschreibung +
    Lernziele statt Dateinamen;
  - Hinweis, welche Lektionen lokal laufen müssen, mit Link zur Installationsanleitung;
  - Hinweis zu Literatur/Quellen und zum Umgang mit KI-Assistenten.
- [ ] `kurs.toml` um Kurzbeschreibungen und den Status „geplant“ für fehlende Lektionen
      ergänzen (Titel, Module und Reihenfolge sind schon drin).
- [ ] Optional: Fortschritt im Browser merken (`localStorage`, „Lektion erledigt“-Häkchen).
- [ ] Navigation in jeder Lektion: „← vorherige / Übersicht / nächste →“ oben und unten.

## Phase 4 – Bestehende Lektionen überarbeiten

Querschnitt (alle Lektionen):
- [ ] „kopiere die Antworten in den Chat“ ersetzen durch „notiere deine Antwort, dann
      vergleiche“ + **Musterantwort zum Aufklappen** (mit Quellen) – alle 19 Lektionen,
      je 3 Fragen.
- [ ] Vertiefungsboxen einführen: „🔬 Mathe/Technik“ und „🩺 Klinik“ (aufklappbar).
- [ ] **Quellen prüfen:** jede Zahl und jede Behauptung einer Quelle zuordnen; vollständige
      APA-Angaben mit DOI; Inline-Zitate, wo sie fehlen (z. B. Faustregeln-Abschnitte);
      Primärquellen bevorzugen; widersprüchliche Befunde benennen.
- [ ] Einheitlicher Kopf: Modul, Lektion, Voraussetzungen (welche Lektionen), Zeitaufwand.
- [ ] Glossar aufbauen (Deutsch/Englisch), aus den Lektionen verlinkt.
- [ ] Code-Stil vereinheitlichen und kommentieren, damit Studierende ihn lesen können
      (sprechende Namen, kurze Funktionen, Docstrings).
- [ ] **Offenen Datensatz recherchieren:** Kriterien sind eine mit CC BY 4.0 verträgliche
      Lizenz, Deutsch und möglichst Schweizerdeutsch, dokumentierte Aufnahmebedingungen,
      kleine Dateien. Lizenz und Zitierweise dokumentieren.
- [ ] Wo sinnvoll: neben synthetischen Signalen auch Aufnahmen aus diesem Datensatz und
      **eigene Dateien** analysieren lassen (`mo.ui.file`).

Vertiefung Modul 1 (Wunsch: ausführlicher, mehr Tiefe):
- [ ] L01 Schall: Wellengleichung qualitativ, Schalldruck vs. Schallschnelle, Intensität,
      Abstandsgesetz, Reflexion/Hall als Brücke zur Aufnahmepraxis.
- [ ] L02 Quelle-Filter: Bezug zur neuen Biologie-Lektion (Stimmlippenschwingung,
      myoelastisch-aerodynamische Theorie), Röhrenmodell des Vokaltrakts mit Rechnung.
- [ ] L03/L04: Bezug zu realen Dateien (welche Abtastrate/Bit-Tiefe hat *meine* Datei?).
- [ ] L05 Phonetik: IPA-Grundlagen, Beispiele aus dem Hochdeutschen und Schweizerdeutschen.

## Phase 5 – Fehlende Inhalte erstellen

Modul 0 – Ankommen und Werkzeuge
- [ ] 0.1 Kursbedienung: Was ist ein Notebook, was ist marimo (reaktive Zellen), wie
      verändere ich Code, was tun bei Fehlermeldungen.
- [ ] 0.2 Python von null: Werte, Variablen, Listen, Schleifen, Funktionen, Fehlermeldungen lesen.
- [ ] 0.3 numpy und matplotlib: Arrays, Vektorrechnung, einfache Plots – am Beispiel Ton.
- [ ] 0.4 Eigene Audiodatei: hochladen, abspielen, Wellenform zeigen, Metadaten auslesen.

Modul 1 – Ergänzungen
- [ ] Biologie der Stimmerzeugung: Atmung, Kehlkopf, Stimmlippen, Vokaltrakt, Artikulatoren.
- [ ] Biologie des Hörens: Aussen-/Mittel-/Innenohr, Cochlea, Basilarmembran, Haarzellen,
      Tonotopie, kritische Bänder, Hörschwelle, Lautheit (Brücke zu Dezibel und Mel-Skala).
- [ ] Audiodateien auf dem PC: Container vs. Codec, WAV/FLAC/MP3/AAC/OGG, verlustfrei vs.
      verlustbehaftet (psychoakustische Kompression), Mono/Stereo, Metadaten, Smartphone-Aufnahmen.
- [ ] Aufnahmepraxis: Mikrofontypen, Abstand, Raum, Störgeräusche, Aussteuerung – und was das
      für spätere Messwerte bedeutet.

Modul 2 – Ergänzung
- [ ] „Lokal arbeiten“ (zwischen L10 und L11): Terminal, uv, Repository holen, Notebook
      starten, typische Fehlermeldungen. Baut auf der Installationsanleitung aus Phase 2 auf.

Modul 4 – Selbstständig analysieren
- [ ] 4.1 Von der Frage zur Analyse: Fragestellung → Merkmale → Pipeline → Auswertung.
- [ ] 4.2 Code lesen und prüfen: fremden/KI-generierten Code Schritt für Schritt
      nachvollziehen, Fehler finden, mit Testsignalen prüfen, gezielt Änderungen vorschlagen;
      gute Prompts formulieren; Grenzen von KI-Assistenten.
- [ ] 4.3 Ergebnisse prüfen: Plausibilität, Messunsicherheit, einfache Statistik,
      Gruppenvergleiche, Reproduzierbarkeit, Datenschutz bei Sprachdaten.
- [ ] 4.4 Abschlussprojekt: freiwillig; Vorlage, Checkliste zur Selbstkontrolle, Beispielprojekte.
- [ ] Optional: Einführung Klassifikation/Machine Learning auf Merkmalen (Train/Test-Split,
      Overfitting) **(F)**.

## Phase 6 – Qualitätssicherung

- [ ] Jede Lektion läuft im Browser **und** lokal fehlerfrei durch.
- [ ] Fachliches Review (Physik, Phonetik/Biologie, Signalverarbeitung).
- [ ] Pilot mit 2–3 Studierenden: Zeitaufwand, Verständlichkeit, Stolpersteine.
- [ ] Barrierefreiheit: Alternativtexte, Farbwahl in Plots, Lesbarkeit auf kleinen Bildschirmen.

---

## Offene Fragen an den Kursverantwortlichen

Die übrigen Fragen sind beantwortet, siehe „Entscheidungen“. Noch offen:

1. **Rechteinhaber:** Wer steht in den Lizenzdateien, du persönlich oder die Hochschule?
   Falls die Hochschule Rechte an Lehrmaterial hat, muss sie der Lizenz zustimmen. Auch die
   Nutzungsbedingungen der ursprünglichen GitLab-Vorlage sind zu prüfen. *(Vor den Lizenzdateien)*
2. **Machine Learning:** Soll Modul 4 eine optionale Einführung in Klassifikation enthalten?
   *(Vor Phase 5)*
