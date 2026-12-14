# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "numpy",
#     "scipy",
#     "matplotlib",
# ]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    import io
    import mimetypes

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.io import wavfile
    from scipy.signal import butter, lfilter, resample_poly, sosfilt

    # Chrome kennt den WAV-Namen von Python 3.14 nicht. Ohne diese Zeile bleiben die Töne stumm.
    mimetypes.add_type("audio/wav", ".wav")

    return butter, io, lfilter, mo, np, plt, resample_poly, sosfilt, wavfile


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lektion 03: Digitalisierung, Abtastung und Nyquist

    *Modul 1: Grundlagen Schall und Sprache*

    **Rückblick:** In Lektion 2 haben wir gesehen, dass Sprache aus Harmonischen (Quelle)
    und Formanten (Filter) besteht, dazu Rauschen bei Zischlauten. Heute geht es darum, wie
    diese durchgehende Welle zu Zahlen im Computer wird, und was dabei schiefgehen kann.

    ## Lernziele

    Nach dieser Lektion kannst du

    1. erklären, was beim Digitalisieren mit der Schallwelle passiert und was die Abtastrate bedeutet,
    2. die Nyquist-Regel in eigenen Worten begründen (mehr als zwei Punkte pro Schwingung),
    3. erklären, was Aliasing ist und warum es schlimmer ist als ein blosses Fehlen hoher Frequenzen,
    4. begründen, warum 8 kHz (Telefon) für Vokale reicht, für Zischlaute aber nicht, und warum 16 kHz der Standard für Sprach-KI ist,
    5. einschätzen, warum Stimmqualitätsmasse (Jitter, Shimmer) höhere Abtastraten brauchen als Spracherkennung.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Vom Analogen zum Digitalen

    - Ein Mikrofon wandelt Luftdruck in eine elektrische Spannung um, die sich **stetig** ändert
      (das **analoge Signal**: zu jedem beliebigen Zeitpunkt gibt es einen Wert).
    - Ein Computer kann keine unendlich vielen Werte speichern. Er misst die Spannung in
      **festen Abständen** (Abtastung, englisch Sampling). Jeder Messwert heisst **Sample**.
    - Danach rundet er jeden Wert auf eine von endlich vielen Stufen (**Quantisierung**, Lektion 4).
    - Eine Audiodatei ist also nichts anderes als **eine lange Liste von Zahlen** plus die
      Angabe, wie viele davon pro Sekunde gelten.

    | Begriff | Bedeutung |
    |---|---|
    | Abtastrate $f_s$ | Samples pro Sekunde, in Hz. 16 000 Hz heisst 16 000 Messpunkte pro Sekunde. |
    | Abtastintervall | Zeit zwischen zwei Samples: $1/f_s$. Bei 16 kHz sind das 0,0625 ms. |
    | Nyquist-Frequenz | $f_s/2$, die höchste Frequenz, die sich korrekt speichern lässt. |

    > **Analogie:** ein Daumenkino. Jedes Blatt ist ein Sample. Mit genug Blättern pro
    > Sekunde sieht die Bewegung flüssig aus. Mit zu wenigen springt sie, oder sie scheint
    > sogar in die falsche Richtung zu laufen.

    ## 2. Die Nyquist-Regel

    Grundidee (Nyquist, 1928; Shannon, 1949): Um eine Schwingung eindeutig zu erkennen,
    braucht man **mehr als zwei Messpunkte pro Periode**, also mindestens einen Punkt im
    "Berg" und einen im "Tal". Daraus folgt:

    $$f_s > 2 \cdot f_\text{max} \quad\Longleftrightarrow\quad f_\text{max} < \frac{f_s}{2}$$

    In Worten: Die Abtastrate muss mehr als doppelt so hoch sein wie die höchste Frequenz
    im Signal. Mit $f_s$ lassen sich Frequenzen bis knapp $f_s/2$ speichern.

    **Shannons Abtasttheorem** sagt sogar mehr: Wenn das Signal wirklich keine Frequenzen
    über $f_s/2$ enthält, kann man die durchgehende Kurve aus den Punkten **exakt**
    zurückrechnen. Es geht also keine Information "zwischen den Punkten" verloren.

    ## 3. Aliasing

    Liegt eine Frequenz über $f_s/2$, passen die Messpunkte **genauso gut zu einer anderen,
    tieferen Welle**. Der Computer kann die beiden nicht unterscheiden. Die falsche Frequenz
    entsteht durch **Spiegelung an der Nyquist-Frequenz**:

    $$f_\text{alias} = \min\big(f \bmod f_s,\; f_s - (f \bmod f_s)\big)$$

    In Worten: Ziehe so oft $f_s$ ab, bis du zwischen 0 und $f_s$ bist; liegst du dann über
    der Hälfte, spiegle nach unten. Bei $f_s = 8000$ Hz erscheint 5000 Hz als 3000 Hz,
    7000 Hz als 1000 Hz.

    > **Analogie:** Wagenräder im Film (24 Bilder pro Sekunde) scheinen sich manchmal rückwärts
    > oder gar nicht zu drehen. Die Kamera macht zu selten Bilder im Verhältnis zur
    > Drehgeschwindigkeit: Ist eine Speiche zwischen zwei Bildern fast eine ganze
    > Speichenlücke weitergewandert, verbindet das Auge sie mit der Speiche dahinter.

    **Warum Aliasing tückisch ist:** Der falsche Ton sieht in der Datei genau so aus wie ein
    echter. Man kann ihn nachher nicht mehr erkennen oder entfernen. Darum muss er **vorher**
    verhindert werden, mit einem **Anti-Aliasing-Filter** (Tiefpass), der alles über $f_s/2$
    entfernt.

    ### Demo A: Punkte auf einer Welle

    Graue Linie: die echte Schwingung. Rote Punkte: was der Computer speichert. Gestrichelt:
    die langsamste Welle durch die roten Punkte, also das, was man später **hört**.
    Probiere bei $f_s = 8000$ Hz: 1000 Hz, dann 3900, 5000, 7000 Hz.
    """)
    return


@app.cell(hide_code=True)
def _(io, np, wavfile):
    SR_HOCH = 48000  # unsere "fast analoge" Referenz

    def normieren(x):
        return 0.8 * x / (np.max(np.abs(x)) + 1e-12)

    def als_wav(x, sr):
        puffer = io.BytesIO()
        wavfile.write(puffer, sr, (np.clip(x, -1, 1) * 32767).astype(np.int16))
        return puffer.getvalue()

    def alias_frequenz(f, fs):
        """Wo landet ein Ton der Frequenz f nach Abtastung mit fs?"""
        rest = f % fs
        return min(rest, fs - rest)

    return SR_HOCH, alias_frequenz, als_wav, normieren


@app.cell(hide_code=True)
def _(mo):
    f_ton = mo.ui.slider(100, 12000, value=1000, step=100, label="Tonfrequenz f in Hz", show_value=True)
    fs_bild = mo.ui.dropdown(options=["8000", "16000", "24000"], value="8000", label="Abtastrate fs in Hz")
    mo.vstack([f_ton, fs_bild])
    return f_ton, fs_bild


@app.cell(hide_code=True)
def _(alias_frequenz, f_ton, fs_bild, mo, np, plt):
    _f = f_ton.value
    _fs = int(fs_bild.value)
    _fa = alias_frequenz(_f, _fs)
    _dauer = 0.002  # 2 Millisekunden anschauen
    _t_fein = np.linspace(0, _dauer, 4000)
    _t_pkt = np.arange(0, _dauer, 1 / _fs)
    _y_pkt = np.cos(2 * np.pi * _f * _t_pkt)

    _fig, _ax = plt.subplots(figsize=(8, 3))
    _ax.plot(_t_fein * 1000, np.cos(2 * np.pi * _f * _t_fein), color="0.6", lw=1, label=f"echt: {_f} Hz")
    _ax.plot(_t_fein * 1000, np.cos(2 * np.pi * _fa * _t_fein), "--", color="tab:blue", lw=1.2,
             label=f"gehört: {_fa:.0f} Hz")
    _ax.plot(_t_pkt * 1000, _y_pkt, "o", color="tab:red", label=f"Abtastpunkte ({_fs} pro Sekunde)")
    _ax.set_xlabel("Zeit (ms)")
    _ax.set_ylim(-1.3, 1.6)
    _ax.legend(loc="upper right", fontsize=8, ncol=3)
    _ax.grid(alpha=0.3)
    plt.tight_layout()

    _status = (
        f"Nyquist-Frequenz = {_fs // 2} Hz. "
        + ("Der Ton liegt darunter: korrekt gespeichert." if _f < _fs / 2
           else f"Der Ton liegt darüber: **Aliasing**, er erscheint als {_fa:.0f} Hz.")
    )
    mo.vstack([mo.md(_status), _fig])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Demo B: Aliasing hören

    Ein Pfeifton gleitet in 4 Sekunden von 100 Hz bis 10 000 Hz nach oben. Wir verkleinern
    die Abtastrate auf zwei Arten:

    - **naiv:** einfach jeden k-ten Punkt behalten (falsch!),
    - **mit Anti-Aliasing-Filter:** vorher alles über $f_s/2$ wegfiltern, so wie jede gute
      Soundkarte und Bibliotheksfunktionen wie `scipy.signal.resample_poly` oder
      `librosa.resample` es tun.

    Höre auf das Ende der naiven Version: Der Ton steigt, kehrt um und **fällt wieder**,
    obwohl er in Wahrheit immer weiter steigt.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    fs_sweep = mo.ui.dropdown(options=["8000", "12000", "16000", "24000"], value="8000",
                              label="Ziel-Abtastrate in Hz")
    fs_sweep
    return (fs_sweep,)


@app.cell(hide_code=True)
def _(SR_HOCH, als_wav, fs_sweep, mo, normieren, np, resample_poly):
    _dauer = 4.0
    _t = np.arange(int(SR_HOCH * _dauer)) / SR_HOCH
    _f0, _f1 = 100, 10000
    _phase = 2 * np.pi * (_f0 * _t + (_f1 - _f0) / (2 * _dauer) * _t**2)
    sweep = 0.5 * np.sin(_phase)

    _fs = int(fs_sweep.value)
    _k = SR_HOCH // _fs
    _naiv = sweep[::_k]                       # ohne Filter
    _sauber = resample_poly(sweep, 1, _k)     # mit Tiefpass davor

    mo.vstack([
        mo.hstack([mo.md("**Original** (48 kHz)"), mo.audio(als_wav(normieren(sweep), SR_HOCH))]),
        mo.hstack([mo.md(f"**naiv** auf {_fs} Hz"), mo.audio(als_wav(normieren(_naiv), _fs))]),
        mo.hstack([mo.md(f"**mit Filter** auf {_fs} Hz"), mo.audio(als_wav(normieren(_sauber), _fs))]),
        mo.md(f"Nyquist-Frequenz: {_fs // 2} Hz. Mit Filter wird der Ton ab dort einfach still."),
    ])
    return (sweep,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Welche Abtastrate für Sprache?

    - **Vokale:** Die wichtigsten Formanten F1 bis F3 (Lektion 2) liegen unter etwa 3 bis
      3,5 kHz. Darum reicht das **Telefonband** (ca. 300 bis 3400 Hz, abgetastet mit 8 kHz)
      für Verständlichkeit im ruhigen Gespräch weitgehend aus (Wang et al., 2024).
    - **Zischlaute** wie s, f, sch sind stimmlos (Rauschquelle, keine F0) und haben ihre Energie
      vor allem **über 4 kHz**. Der Unterschied zwischen s und f liegt fast ganz oberhalb des
      Telefonbands (Rodman, 2003): bei f sitzt die Engstelle zwischen Unterlippe und Zähnen
      (schwaches, flaches Rauschen), bei s zwischen Zungenspitze und Zahndamm (starkes Rauschen
      über 4 kHz). Darum buchstabiert man am Telefon Namen.
    - **16 kHz** (Nyquist 8 kHz) erfasst Formanten und den Grossteil der Zischlaute. Das ist der
      Standard für Spracherkennung und die meisten Sprachmodelle (z. B. wav2vec 2.0, Whisper).
    - **Musik/Hi-Fi:** 44,1 kHz (CD) oder 48 kHz (Video), weil das Gehör bis etwa 20 kHz reicht.

    ### Demo C: Warum 8 kHz für "s" nicht reicht

    Eine künstliche Silbe **"sa"**: zuerst Zischen (Rauschen zwischen 4 und 8 kHz), dann ein
    Vokal a (Quelle-Filter-Modell aus Lektion 2).
    """)
    return


@app.cell(hide_code=True)
def _(
    SR_HOCH,
    als_wav,
    butter,
    lfilter,
    mo,
    normieren,
    np,
    plt,
    resample_poly,
    sosfilt,
):
    _rng = np.random.default_rng(1)
    _n_s = int(0.25 * SR_HOCH)
    _sos = butter(6, [4000, 8000], btype="bandpass", fs=SR_HOCH, output="sos")
    _s = sosfilt(_sos, _rng.standard_normal(_n_s))
    _s = 0.6 * _s / np.max(np.abs(_s)) * np.hanning(_n_s)

    _n_a = int(0.35 * SR_HOCH)
    _q = np.zeros(_n_a)
    _q[:: SR_HOCH // 120] = 1.0
    _q = lfilter([1.0], [1.0, -0.97], _q)
    for _f in (730, 1090, 2440):
        _r = np.exp(-np.pi * 90 / SR_HOCH)
        _th = 2 * np.pi * _f / SR_HOCH
        _q = lfilter([1 - _r], [1, -2 * _r * np.cos(_th), _r * _r], _q)
    _a = 0.8 * _q / np.max(np.abs(_q)) * np.hanning(_n_a) ** 0.3

    silbe = np.concatenate([_s, _a])
    _v16 = resample_poly(silbe, 1, 3)
    _v8 = resample_poly(silbe, 1, 6)

    _fig, _axs = plt.subplots(1, 2, figsize=(9, 3), sharey=True)
    for _ax, _x, _fs, _titel in [(_axs[0], _v16, 16000, "16 kHz"), (_axs[1], _v8, 8000, "8 kHz (Telefon)")]:
        _ax.specgram(_x, NFFT=256, Fs=_fs, noverlap=192, cmap="magma")
        _ax.set_ylim(0, 8000)
        _ax.set_title(_titel)
        _ax.set_xlabel("Zeit (s)")
    _axs[0].set_ylabel("Frequenz (Hz)")
    plt.tight_layout()

    mo.vstack([
        mo.hstack([mo.md("**16 kHz**"), mo.audio(als_wav(normieren(_v16), 16000))]),
        mo.hstack([mo.md("**8 kHz**"), mo.audio(als_wav(normieren(_v8), 8000))]),
        _fig,
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Abtastrate und Stimmqualität (Jitter)

    Für feine Stimmqualitätsmasse reicht 16 kHz nicht unbedingt. Deliyski et al. (2005)
    untersuchten F0, Jitter und Shimmer bei Abtastraten von 44,1 bis 10 kHz: empfohlen
    **über 26 kHz**, akzeptabel über 19 kHz, kritisch **unter etwa 12 kHz**.

    **Warum?** Jitter misst die Schwankung der **Periodendauer** von einer Schwingung zur
    nächsten, im **Zeitbereich** (Lektion 15). Normaler Jitter liegt unter etwa 1 %. Bei einer
    Männerstimme mit 120 Hz (Periode 8,3 ms) sind das unter 0,08 ms. Bei 8 kHz liegen aber
    0,125 ms zwischen zwei Samples: Die echte Schwankung ist **kleiner als der Abstand
    zweier Messpunkte** (Titze et al., 1987).

    Das Programm kann das Ende einer Periode also nur ungefähr bestimmen. Dieser zufällige
    Messfehler kommt zur echten Schwankung dazu, der gemessene Jitter fällt **im Mittel zu
    hoch** aus. Gesunde wirken kränker. (Praat interpoliert zwischen den Samples, das hilft,
    aber die Messung bleibt verrauscht.)

    > **Analogie:** Eine Stoppuhr, die nur Zehntelsekunden anzeigt, misst Läufer, die sich um
    > Hundertstel unterscheiden. Die Zeiten springen zufällig zwischen 10,1 und 10,2, und die
    > Läufer wirken ungleichmässiger, als sie sind.

    **Merksatz:** Aliasing betrifft Frequenzen über $f_s/2$. Ungenaue Zeitmessung betrifft
    Messgrössen, die kleiner sind als der Abstand zweier Samples. Zwei verschiedene Probleme
    derselben zu tiefen Abtastrate.

    ### Demo D: Die Stoppuhr-Simulation

    Wir erzeugen 200 Perioden mit echtem Jitter von 0,5 % und "messen" jedes Periodenende,
    indem wir es auf das nächste Sample runden (ohne Interpolation, also der schlimmste Fall).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    fs_jitter = mo.ui.dropdown(options=["8000", "16000", "44100", "96000"], value="8000",
                               label="Abtastrate für die Jitter-Messung (Hz)")
    fs_jitter
    return (fs_jitter,)


@app.cell(hide_code=True)
def _(fs_jitter, mo, np):
    _rng = np.random.default_rng(3)
    _T0 = 1 / 120
    _perioden = _T0 * (1 + 0.005 * _rng.standard_normal(200))      # echter Jitter 0,5 %
    _enden = np.cumsum(_perioden)
    _fs = int(fs_jitter.value)
    _gemessen = np.diff(np.concatenate([[0], np.round(_enden * _fs) / _fs]))

    def _jitter_lokal(p):
        return 100 * np.mean(np.abs(np.diff(p))) / np.mean(p)

    mo.md(
        f"Echter Jitter (lokal): **{_jitter_lokal(_perioden):.2f} %**  \n"
        f"Gemessen bei {_fs} Hz (auf Samples gerundet): **{_jitter_lokal(_gemessen):.2f} %**  \n"
        f"Abstand zweier Samples: {1000 / _fs:.4f} ms, echte typische Schwankung: "
        f"{1000 * np.std(_perioden):.4f} ms"
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Wichtige Zahlen und Faustregeln

    | Anwendung | Abtastrate |
    |---|---|
    | Telefon klassisch | 8 kHz, nutzbares Band ca. 300 bis 3400 Hz |
    | Sprach-KI, Spracherkennung | 16 kHz |
    | CD / Video, Studio | 44,1 kHz / 48 kHz |
    | Stimmqualität (Jitter, Shimmer) | möglichst 44,1 oder 48 kHz, mindestens über 19 kHz |

    - **Mit hoher Rate aufnehmen, später herunterrechnen** (mit Filter). Umgekehrt geht nicht:
      Was beim Aufnehmen fehlt, kommt durch Hochrechnen nicht zurück.
    - **Datenmenge:** 1 Minute Mono bei 16 kHz und 16 bit = 16 000 · 2 Byte · 60 = knapp 2 MB.
    - **librosa:** `y, sr = librosa.load("datei.wav", sr=16000)` rechnet korrekt (mit Filter)
      auf 16 kHz um, `sr=None` behält die Originalrate.

    ## 7. Typische Fehler und Missverständnisse

    - **"Höhere Abtastrate ist immer besser."** Über die doppelte höchste relevante Frequenz hinaus gewinnt man nur grössere Dateien. Aber: Für Stimmqualität ist "relevant" höher als für Spracherkennung.
    - **"Zwischen den Samples geht Information verloren."** Bei korrekt bandbegrenztem Signal nicht (Shannon, 1949).
    - **"Frequenzen über Nyquist fehlen einfach."** Nur wenn vorher gefiltert wurde. Sonst tauchen sie als falsche tiefe Frequenzen auf.
    - **"Aus 8 kHz mache ich 16 kHz, dann habe ich Breitband."** Upsampling erzeugt keine neuen hohen Frequenzen; über 4 kHz bleibt das Spektrum leer.
    - **"Downsampling = jeden k-ten Wert nehmen."** Ohne Tiefpass entsteht Aliasing.
    - **F0 mit Abtastrate verwechseln:** Eine Stimme mit 120 Hz braucht nicht 240 Hz Abtastrate, denn Sprache enthält viel höhere Anteile. Massgeblich ist die höchste Frequenz, die man auswerten will.
    - **"8 kHz ist die höchste Frequenz am Telefon."** Nein, das ist die Abtastrate; übertragen werden höchstens 4 kHz.

    ## 8. Bezug zu anderen Lektionen und zur Klinik

    - **Lektion 4:** Quantisierung, der zweite Schritt der Digitalisierung.
    - **Lektion 7 bis 9:** Die FFT zeigt Frequenzen nur von 0 bis $f_s/2$; Nyquist ist die obere Kante jedes Spektrogramms.
    - **Lektion 10:** Tiefpassfilter, darunter der Anti-Aliasing-Filter. **Lektion 15:** Jitter und Shimmer. **Lektion 28:** Aufnahmesetups in der Klinik.

    **Klinik:**

    - Wer Aufnahmen aus verschiedenen Quellen vergleicht (Klinikmikrofon, Smartphone, Telefon), vergleicht oft verschiedene Abtastraten. Unterschiede können dann von der Technik statt vom Patienten kommen.
    - Telefonbasierte Screenings (z. B. Depression, Parkinson) arbeiten mit 8 kHz. Prosodie, F0 und Pausen sind gut messbar; Stimmqualitätsmasse und Zischlaute sind beeinträchtigt. Gleichzeitige Telefon- und Direktaufnahmen zeigen, dass das Telefon Spitzen in Jitter, Shimmer und HNR glättet, die groben Muster aber erkennbar bleiben (Rosa et al., 2026).
    - **Praxisregel für Studien:** Abtastrate immer dokumentieren, für alle Teilnehmenden gleich halten, im Zweifel mit 44,1 oder 48 kHz aufnehmen.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9. Übung: Alias-Frequenzen vorhersagen und korrekt heruntersampeln

    **Teil a)** Rechne zuerst im Kopf: Bei $f_s = 8000$ Hz, wo landen 3000, 4500, 9000 und
    11 000 Hz? Trage deine Vorhersagen in die Liste `meine_vorhersage` ein; die Zelle
    vergleicht mit `alias_frequenz`.

    **Teil b)** Rechne den Sweep `sweep` (48 kHz) **korrekt** auf 12 kHz herunter
    und speichere ihn in `sweep_12k`.
    """)
    return


@app.cell
def _(alias_frequenz, mo, resample_poly, sweep):
    test_frequenzen = [3000, 4500, 9000, 11000]

    # DEINE LÖSUNG
    meine_vorhersage = [None, None, None, None]
    sweep_12k = None

    _zeilen = []
    for _f, _v in zip(test_frequenzen, meine_vorhersage):
        _richtig = alias_frequenz(_f, 8000)
        _zeilen.append(f"| {_f} Hz | {_v} | {'richtig' if _v == _richtig else 'noch nicht'} |")
    _tabelle = "| Ton | deine Vorhersage | Ergebnis |\n|---|---|---|\n" + "\n".join(_zeilen)
    _b = ("*Teil b noch offen.*" if sweep_12k is None
          else f"Teil b: {len(sweep_12k)} Samples (erwartet {len(sweep) // 4}).")
    _ = resample_poly  # steht dir zur Verfügung
    mo.md(_tabelle + "\n\n" + _b)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion({
        "Lösung anzeigen": mo.md(r"""
```python
meine_vorhersage = [3000, 3500, 1000, 3000]
sweep_12k = resample_poly(sweep, 1, 4)    # 48000 / 4 = 12000, mit Tiefpass
```

- 3000 Hz liegt unter 4000 Hz, bleibt also 3000 Hz.
- 4500 Hz liegt 500 Hz über Nyquist, wird auf 4000 minus 500 = 3500 Hz gespiegelt.
- 9000 Hz: 9000 minus 8000 = 1000 Hz, liegt unter Nyquist, also 1000 Hz.
- 11 000 Hz: minus 8000 = 3000 Hz.

Falsch wäre `sweep[::4]`: gleich viele Samples, aber alles zwischen 6 und 10 kHz käme als
Alias zurück.
""")
    })
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 10. Verständnisfragen

    Beantworte jede Frage **in eigenen Worten** und kopiere die Antworten danach in den Chat.

    **Frage 1.** Erkläre einem Kollegen ohne Technikhintergrund, warum sich Wagenräder im Film
    manchmal rückwärts zu drehen scheinen, und was genau dasselbe Phänomen bei einer
    Audioaufnahme mit zu tiefer Abtastrate anrichtet.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_1 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_1, mo.accordion({"Hinweis": mo.md(
        "Wie verhält sich die Bildrate der Kamera zur Drehgeschwindigkeit? Was sieht das Auge "
        "zwischen zwei Bildern? Und beim Ton: Wohin wandert eine zu hohe Frequenz, und kann "
        "man das nachträglich noch reparieren?"
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Frage 2.** Warum versteht man am Telefon die Vokale in "Fisch" problemlos, verwechselt
    aber leicht "Fisch" mit "Sisch"? Begründe mit der Nyquist-Regel und mit dem, was du in
    Lektion 2 über Quellen und Formanten gelernt hast.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_2 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_2, mo.accordion({"Hinweis": mo.md(
        "Unterscheide Abtastrate und höchste übertragene Frequenz. Welche Quelle haben f und s, "
        "und wo liegt ihre Energie? Wo liegen die Formanten des i?"
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Frage 3.** Was würde passieren, wenn eine Klinik Jitter-Werte aus Telefonaufnahmen
    (8 kHz) direkt mit Normwerten aus einer Studie vergleicht, die mit 44,1 kHz aufgenommen
    hat? Welche Fehlschlüsse über die Patienten wären möglich?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_3 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_3, mo.accordion({"Hinweis": mo.md(
        "Vergleiche die Grösse der echten Periodenschwankung mit dem Abstand zweier Samples "
        "(Demo D). In welche Richtung verschiebt der Messfehler den Wert? Ist das Aliasing oder "
        "ein anderes Problem?"
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Literatur

    - Deliyski, D. D., Shaw, H. S., & Evans, M. K. (2005). Influence of sampling rate on accuracy and reliability of acoustic voice analysis. *Logopedics Phoniatrics Vocology, 30*(2), 55 bis 62.
    - Nyquist, H. (1928). Certain topics in telegraph transmission theory. *Transactions of the American Institute of Electrical Engineers, 47*(2), 617 bis 644.
    - Rodman, J. (2003). *The effect of bandwidth on speech intelligibility.* Polycom White Paper.
    - Rosa, S. G., Baglioni, S. B., et al. (2026). Acoustic and auditory relation of creak/creaky settings in telephone call and direct recording samples: An approach in the light of forensic phonetics. *PLoS ONE.* https://doi.org/10.1371/journal.pone.0346033
    - Shannon, C. E. (1949). Communication in the presence of noise. *Proceedings of the IRE, 37*(1), 10 bis 21.
    - Titze, I. R., Horii, Y., & Scherer, R. C. (1987). Some technical considerations in voice perturbation measurements. *Journal of Speech and Hearing Research, 30*(2), 252 bis 260. https://doi.org/10.1044/jshr.3002.252
    - Wang, X., Ge, J., Meller, L., Yang, Y., & Zeng, F.-G. (2024). Speech intelligibility and talker identification with non-telephone frequencies. *JASA Express Letters, 4*(7). https://doi.org/10.1121/10.0027938
    """)
    return


if __name__ == "__main__":
    app.run()
