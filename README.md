# Audio verstehen und selbst analysieren – ein interaktiver Selbstlernkurs mit Python

Interaktive [marimo](https://marimo.io)-Notebooks, die Studierende **von null** bis zur
**selbstständigen Analyse eigener Audio- und Sprachaufnahmen** führen: von der Physik des
Schalls und der Biologie von Stimme und Gehör über die digitale Signalverarbeitung bis zu
klinisch genutzten Sprachmerkmalen – und schliesslich zum eigenen Programmieren.

> **Direkt im Browser starten:** <https://stawiskm.github.io/audiolectures-marimo/>
> Der Einstieg braucht keine Installation: Die Notebooks laufen dank WebAssembly in deinem
> Browser. Ab Lektion 11 arbeitest du auf deinem eigenen Rechner.
>
> *(Die Seite ist erst verfügbar, sobald GitHub Pages eingerichtet ist, siehe [TODO.md](TODO.md).)*

---

## Für wen ist dieser Kurs?

Für Bachelorstudierende etwa ab dem 3. Semester aus Gesundheit/Logopädie, Life
Sciences/Biologie und Technik/Informatik. Du brauchst **keine Vorkenntnisse** in
Programmierung, Akustik oder Signalverarbeitung. Hilfreich ist, dass du schon
wissenschaftliche Artikel gelesen hast und Grundbegriffe der Statistik kennst: Jede Lektion
nennt Quellen, mit denen du die Aussagen überprüfen kannst.

Der Kurs ist ein **freiwilliges Selbststudium** ohne Bewertung. Im Zentrum stehen Sprache
und Stimme, mit Beispielen auf Hochdeutsch und Schweizerdeutsch.

## Was du nach dem Kurs kannst

1. **Verstehen**, was eine Audiodatei auf deinem Computer eigentlich ist: wie Schall entsteht,
   wie er ins Ohr und ins Mikrofon gelangt und wie daraus Zahlen werden.
2. **Erklären**, welche physikalischen und biologischen Konzepte hinter gängigen
   Analyseverfahren stehen (z. B. Quelle-Filter-Modell, Fourier-Analyse, Mel-Skala,
   Grundfrequenz, Formanten, Jitter/Shimmer).
3. **Lesen, verstehen und verändern** von Python-Code, den du findest oder den dir ein
   KI-Assistent (z. B. Claude, ChatGPT, Copilot) vorschlägt – und begründet beurteilen, ob er
   richtig ist.
4. **Selbstständig** eine eigene Fragestellung an Audiodaten formulieren, eine Analyse
   aufbauen, die Ergebnisse kritisch prüfen und mit Literatur einordnen.

## So arbeitest du mit dem Kurs

1. **Öffne die Startseite** (Link oben). Sie erklärt den Ablauf und zeigt alle Module in der
   richtigen Reihenfolge.
2. **Arbeite Modul für Modul, Lektion für Lektion.** Die Lektionen bauen aufeinander auf;
   spätere Lektionen verweisen ausdrücklich auf frühere.
3. **Jede Lektion hat denselben Aufbau:**
   - *Lernziele* – was du danach können sollst
   - *Theorie in kleinen Abschnitten*, jeweils direkt gefolgt von einer **interaktiven Demo**
     (Regler bewegen, hören, beobachten)
   - *Wichtige Zahlen und Faustregeln* und *Typische Fehler*
   - *Übung* mit Code zum Selbst-Schreiben (Lösung zum Aufklappen, erst selbst versuchen!)
   - *Verständnisfragen*, die du in eigenen Worten beantwortest und mit einer Musterantwort
     vergleichst *(Musterantworten folgen)*
   - *Literatur* zum Weiterlesen und Überprüfen
4. **Plane pro Lektion etwa 60–90 Minuten** ein. *(Richtwert, wird noch mit Studierenden überprüft.)*
5. **Wichtig:** Eingaben im Browser werden **nicht gespeichert**. Kopiere deine Antworten und
   deinen Code in eigene Notizen, bevor du die Seite schliesst.

## Kursübersicht

Legende: ✅ vorhanden · 🛠 vorhanden, wird überarbeitet/vertieft · 🆕 geplant · 💻 lokal ausführen

### Modul 0 – Ankommen und Werkzeuge 🆕
| # | Lektion | Status |
|---|---------|--------|
| 0.1 | Wie funktioniert dieser Kurs? Arbeiten mit marimo im Browser | 🆕 |
| 0.2 | Python von null: Werte, Variablen, Listen, Funktionen | 🆕 |
| 0.3 | numpy-Arrays und Plots: Zahlenreihen sehen und hören | 🆕 |
| 0.4 | Deine eigene Audiodatei laden, anhören und anschauen | 🆕 |

### Modul 1 – Grundlagen: Schall, Stimme, Gehör
| # | Lektion | Status |
|---|---------|--------|
| 01 | Was ist Schall? Was ist Sprach-Audio-Analyse? | 🛠 |
| 02 | Wie entsteht Sprache? Das Quelle-Filter-Modell | 🛠 |
| 1.x | Biologie der Stimme: Kehlkopf, Stimmlippen, Vokaltrakt | 🆕 |
| 1.x | Biologie des Hörens: Aussen-, Mittel-, Innenohr, Cochlea | 🆕 |
| 03 | Digitalisierung, Abtastung und Nyquist | 🛠 |
| 04 | Quantisierung, Bit-Tiefe, Dezibel | 🛠 |
| 1.x | Audiodateien auf dem PC: WAV, MP3 & Co., Kanäle, Kompression | 🆕 |
| 1.x | Gute Aufnahmen machen: Mikrofon, Raum, Abstand, Störgeräusche | 🆕 |
| 05 | Phonetik für Signalverarbeiter | 🛠 |

### Modul 2 – Signalverarbeitung
| # | Lektion | Status |
|---|---------|--------|
| 06 | Merkmale im Zeitbereich (Energie, RMS, Nulldurchgangsrate) | ✅ |
| 07 | Die Fourier-Idee | ✅ |
| 08 | Fensterung und Kurzzeit-Fourier-Transformation (STFT) | ✅ |
| 09 | Das Spektrogramm lesen | ✅ |
| 10 | Filter (Tiefpass, Hochpass, Pre-Emphasis) | ✅ |
| 2.x | Lokal arbeiten: Python und Notebooks auf dem eigenen Rechner | 🆕 |
| 11 | Die Mel-Skala und Filterbänke | ✅ 💻 |
| 12 | Cepstrum und MFCC | ✅ 💻 |

### Modul 3 – Sprachmerkmale
| # | Lektion | Status |
|---|---------|--------|
| 13 | Die Grundfrequenz F0 | ✅ 💻 |
| 14 | Formanten und lineare Prädiktion (LPC) | ✅ 💻 |
| 15 | Stimmqualität: Jitter, Shimmer, HNR | ✅ 💻 |
| 16 | Prosodie und Zeitstruktur | ✅ 💻 |
| 17 | Voice Activity Detection (VAD) | ✅ 💻 |
| 18 | Standardisierte Merkmalssets: eGeMAPS und openSMILE | ✅ 💻 |
| 19 | Praxis: Praat und parselmouth | ✅ 💻 |

### Modul 4 – Selbstständig analysieren 🆕
| # | Lektion | Status |
|---|---------|--------|
| 4.1 | Von der Frage zur Analyse: eine Pipeline planen | 🆕 |
| 4.2 | Fremden und KI-generierten Code lesen, prüfen und verbessern | 🆕 |
| 4.3 | Ergebnisse prüfen: Plausibilität, Statistik, Reproduzierbarkeit | 🆕 |
| 4.4 | Freiwilliges Abschlussprojekt: eine eigene Fragestellung an eigene Aufnahmen | 🆕 |

Die genaue Reihenfolge und der Zuschnitt der neuen Lektionen sind noch in Planung
(siehe [TODO.md](TODO.md)).

## Browser oder lokal?

*(So ist der Kurs geplant. Der Umbau läuft, siehe [TODO.md](TODO.md).)*

- **Modul 0 bis Lektion 10** läuft im Browser. In Modul 1 siehst du Text, Regler, Klänge
  und Plots; Python-Code erscheint dort nur in der Übung. In Modul 0 und ab Modul 2 ist auch
  der übrige Code sichtbar und veränderbar.
- **Lektionen mit 💻** nutzen Fachbibliotheken (librosa, Praat/parselmouth, openSMILE), die
  nicht im Browser laufen (Lektionen 11–19). Diese öffnest du auf deinem
  eigenen Rechner. Wie das geht, zeigt die geplante Lektion „Lokal arbeiten“. Kurzfassung:

```bash
# 1. uv installieren: https://docs.astral.sh/uv/getting-started/installation/
# 2. Repository holen
git clone https://github.com/stawiskm/audiolectures-marimo.git
cd audiolectures-marimo
# 3. Eine Lektion im Bearbeitungsmodus öffnen (Abhängigkeiten installiert uv selbst)
uv run marimo edit --sandbox notebooks/lektion_11_mel_filterbank.py
```

### Eigene Aufnahmen

Geplant ist, dass du eigene Audiodateien lädst und analysierst. Sie werden in deinem Browser
oder auf deinem Rechner verarbeitet und nicht an einen Server des Kurses geschickt. Nimm
andere Personen nur mit deren Einverständnis auf. Zusätzlich soll es einen frei lizenzierten
Beispieldatensatz geben.

## Für Lehrende und Mitwirkende

### Aufbau des Repositorys
```
notebooks/            marimo-Notebooks (eine Datei = eine Lektion)
kurs.toml             Reihenfolge, Titel und Exportart jeder Lektion
build.py              exportiert die Lektionen nach public/ und erzeugt die Startseite
index_template.html   Vorlage der Startseite
pyproject.toml        Python-Abhängigkeiten für den Build
```

### Lokal bauen und ansehen
```bash
uv run build.py
python3 -m http.server --directory public 8000
```
Dann <http://localhost:8000> öffnen. (WebAssembly-Notebooks funktionieren nicht über `file://`.)

### Deployment
Bei jedem Push auf `main` baut GitHub Actions die Seite und veröffentlicht sie auf GitHub
Pages. Dafür muss einmalig unter *Settings → Pages → Source* „GitHub Actions“ gewählt werden.
Eine neue Lektion braucht einen Eintrag in `kurs.toml`, sonst bricht der Build ab.

Die Programmdateien von marimo lädt der Browser von [jsDelivr](https://www.jsdelivr.com/), nicht
von GitHub Pages. Eine Lektion braucht rund 265 davon, und GitHub sperrt bei zu vielen Anfragen.
Der Build prüft, dass die Dateien dort mit der installierten marimo-Version übereinstimmen, und
bricht sonst ab.

### Qualitätsstandards für Lektionen

Diese Standards sind das Ziel. Die bestehenden Lektionen werden noch daran geprüft.

- Jede fachliche Aussage (Zahlenwerte, Modelle, klinische Befunde) ist mit einer
  **zitierfähigen Quelle** belegt (APA-Stil, mit DOI wo vorhanden). Wo Studien uneins sind,
  wird das gesagt.
- Einheitlicher Lektionsaufbau (siehe oben), Sprache: Deutsch, Fachbegriffe beim ersten
  Auftreten auch auf Englisch.
- Jede Lektion läuft fehlerfrei von oben nach unten durch.

## Herkunft

Ursprünglich aufgebaut auf dem marimo-GitLab-Pages-Template der FHNW (Tilman Schieber),
jetzt auf GitHub umgezogen.

## Lizenz

Vorgesehen sind [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.de) für die Texte
und MIT für den Code. Die Lizenzen gelten erst, wenn die Lizenzdateien im Repository liegen.
