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


@app.cell
def _():
    import io
    import mimetypes

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.io import wavfile
    from scipy.signal import find_peaks, lfilter, stft

    # Chrome kennt den WAV-Namen von Python 3.14 nicht. Ohne diese Zeile bleiben die Töne stumm.
    mimetypes.add_type("audio/wav", ".wav")

    return find_peaks, io, lfilter, mo, np, plt, stft, wavfile


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lektion 09: Das Spektrogramm lesen

    *Modul 2: Signalverarbeitung*

    **Rückblick:** In Lektion 8 haben wir die STFT gebaut: Rahmen, Hann-Fenster, FFT, weiterschieben.
    Und wir haben gesehen, dass die Fensterlänge über Zeit- gegen Frequenzschärfe entscheidet.
    Heute lernen wir, das Bild der STFT zu **lesen** wie eine Landkarte.

    ## Lernziele

    Nach dieser Lektion kannst du

    1. erklären, was die drei Achsen eines Spektrogramms bedeuten (Zeit, Frequenz, Energie als Farbe),
    2. begründen, warum ein **Breitband**-Spektrogramm Formanten und Pulsstreifen zeigt, ein **Schmalband**-Spektrogramm dagegen einzelne Harmonische,
    3. in einem Spektrogramm Stille, Vokale, das s, einen Verschlusslaut (t, p, k) und Nasale erkennen,
    4. grob ablesen, welcher Vokal gesprochen wurde (F1 und F2),
    5. an einem klinischen Beispiel (Spirantisierung bei Parkinson) zeigen, warum das Spektrogramm mehr verrät als eine Lautstärkekurve.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Was ist ein Spektrogramm?

    Ein **Spektrogramm** ist das Bild der STFT (Lektion 8): **waagrecht die Zeit**, **senkrecht die
    Frequenz**, die **Schwärzung oder Farbe** zeigt die Energie (meist in dB). Jede senkrechte Spalte
    ist das Spektrum eines Rahmens.

    > **Analogie:** eine Landkarte des Schalls. Wie eine Wanderkarte Höhenlinien zeigt, zeigt das
    > Spektrogramm, wo (welche Frequenz) und wann (welcher Moment) "Berge" an Energie stehen.

    **Geschichte:** Erfunden in den 1940er Jahren bei den Bell Labs (Koenig, Dunn & Lacy, 1946). Das
    Buch *Visible Speech* (Potter, Kopp & Green, 1947) wollte damit sogar Gehörlosen das Lesen von
    Sprache ermöglichen. Das Original hatte zwei Analysefilter: **45 Hz** breit (Schmalband) und
    **300 Hz** breit (Breitband). Diese Namen benutzen wir bis heute. Heute rechnet der Computer das
    Bild mit der STFT, Spalte für Spalte.

    ## 2. Breitband gegen Schmalband

    Faustregel aus Lektion 7: **Frequenzauflösung ungefähr 1 geteilt durch Fensterlänge.**

    **Breitband** (z. B. 4 ms Fenster, ca. 250 Hz Auflösung):

    - Die Harmonischen einer Männerstimme liegen nur 100 bis 150 Hz auseinander, enger als die
      Auflösung. Sie **verschmelzen** zu einer Hüllkurve, übrig bleiben die **Formanten** als dicke
      waagrechte Balken.
    - Das Fenster ist kürzer als eine Periode (bei 120 Hz ca. 8 ms): Mal fällt ein Puls hinein
      (dunkel), mal die Pause dazwischen (hell). So entstehen die senkrechten **Pulsstreifen**
      (Striationen), einer pro Stimmlippenschluss, im Abstand $1/F0$.

    **Schmalband** (z. B. 40 ms, 25 Hz Auflösung):

    - Die Auflösung ist feiner als der Abstand der Harmonischen, man sieht sie **einzeln** als feine
      waagrechte Linien im Abstand F0.
    - Jedes Fenster enthält mehrere Perioden, die Pulse werden "weggemittelt", und schnelle Ereignisse
      wie ein Burst verschmieren.

    **Merksatz:** Breitband für "**Was** wurde gesagt?" (Formanten, Lautgrenzen), Schmalband für
    "**Wie** wurde es gesagt?" (Tonhöhe, Melodie über die Harmonischen).

    ### Demo A: Dasselbe Kunstwort durch zwei Brillen

    Kunstwort "asati": Vokal a, s, Vokal a, t (Verschluss, Knall, Behauchung), Vokal i. Schiebe die
    Fensterlänge von 4 ms auf 40 ms.
    """)
    return


@app.cell
def _(io, lfilter, np, wavfile):
    SR = 16000

    def als_wav(x, sr=SR):
        puffer = io.BytesIO()
        x = x / max(np.max(np.abs(x)), 1e-9) * 0.8
        wavfile.write(puffer, sr, (x * 32767).astype(np.int16))
        return puffer.getvalue()

    def resonanz(x, fm, bw=90, sr=SR):
        r = np.exp(-np.pi * bw / sr)
        th = 2 * np.pi * fm / sr
        return lfilter([1 - r], [1, -2 * r * np.cos(th), r * r], x)

    def vokal(dauer, f0_start, f0_ende, formanten, sr=SR):
        # Quelle: Pulsfolge (Stimmlippen), Filter: drei Formanten (Lektion 2)
        n = int(dauer * sr)
        f0 = np.linspace(f0_start, f0_ende, n)
        phase = np.cumsum(f0 / sr)
        q = (np.diff(np.floor(phase), prepend=0) > 0).astype(float)
        x = lfilter([1.0], [1.0, -0.97], q)
        for fm in formanten:
            x = resonanz(x, fm)
        x = x / np.max(np.abs(x))
        rampe = np.minimum(1, np.minimum(np.arange(n), n - np.arange(n)) / (0.01 * sr))
        return x * rampe

    def rauschen(dauer, tief, hoch, pegel, seed=0, sr=SR):
        # Quelle: Rauschen (stimmlos, Lektion 5), grob bandbegrenzt
        rng = np.random.default_rng(seed)
        n = int(dauer * sr)
        X = np.fft.rfft(rng.standard_normal(n))
        f = np.fft.rfftfreq(n, 1 / sr)
        X[(f < tief) | (f > hoch)] = 0
        x = np.fft.irfft(X, n)
        return pegel * x / np.max(np.abs(x))

    def stille(dauer, sr=SR):
        return np.zeros(int(dauer * sr))

    # Formanten nach Peterson & Barney (1952), Männerstimme
    A = (730, 1090, 2440)
    I = (270, 2290, 3010)
    U = (300, 870, 2240)
    return A, I, SR, U, als_wav, rauschen, stille, vokal


@app.cell
def _(A, I, np, rauschen, stille, vokal):
    # Kunstwort "a s a t i": Vokal, s, Vokal, t (Verschluss + Knall + Hauchphase), Vokal
    wort = np.concatenate([
        vokal(0.30, 110, 130, A),
        rauschen(0.15, 4000, 7800, 0.35, seed=1),       # s
        vokal(0.25, 130, 120, A),
        stille(0.08),                                     # Verschluss des t
        rauschen(0.008, 300, 7800, 0.9, seed=2),         # Verschlusslösung (Burst)
        rauschen(0.05, 1500, 7000, 0.15, seed=3),        # Behauchung
        vokal(0.30, 125, 100, I),
    ])
    return (wort,)


@app.cell
def _(SR, np, plt, stft):
    def zeichne(x, fenster_ms, titel, ax, fmax=8000, dyn=70):
        n = max(16, int(fenster_ms / 1000 * SR))
        hop = max(1, int(0.001 * SR))
        f, t, Z = stft(x, fs=SR, window="hann", nperseg=n, noverlap=n - hop, nfft=max(1024, n))
        db = 20 * np.log10(np.abs(Z) / np.abs(Z).max() + 1e-9)
        ax.pcolormesh(t, f, db, vmin=-dyn, vmax=0, shading="auto", cmap="Greys")
        ax.set_ylim(0, fmax)
        ax.set_xlabel("Zeit (s)")
        ax.set_ylabel("Frequenz (Hz)")
        ax.set_title(titel)

    _ = plt
    return (zeichne,)


@app.cell
def _(mo):
    fensterlaenge = mo.ui.slider(2, 60, value=4, step=1, label="Fensterlänge (ms)", show_value=True)
    fensterlaenge
    return (fensterlaenge,)


@app.cell
def _(als_wav, fensterlaenge, mo, plt, wort, zeichne):
    _fig, _ax = plt.subplots(figsize=(10, 4))
    _art = "Breitband" if fensterlaenge.value <= 8 else ("Schmalband" if fensterlaenge.value >= 20 else "dazwischen")
    zeichne(wort, fensterlaenge.value,
            f"Kunstwort 'asati': Fenster {fensterlaenge.value} ms ({_art}), Auflösung ca. {1000 / fensterlaenge.value:.0f} Hz", _ax)
    for _x, _txt in ((0.15, "a"), (0.375, "s"), (0.575, "a"), (0.74, "t"), (0.98, "i")):
        _ax.text(_x, 7400, _txt, ha="center", fontsize=14, color="tab:red")
    plt.tight_layout()
    mo.vstack([_fig, mo.audio(als_wav(wort))])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Laute lesen

    (Nach Ladefoged & Johnson, 2014.)

    | Laut | Was man sieht |
    |---|---|
    | **Stille** | weiss |
    | **Vokal** | kräftig, mehrere dunkle waagrechte Balken (F1, F2, F3), im Breitband fein senkrecht gestreift |
    | **s** | Rauschen ohne Streifen und ohne Harmonische, Energie oben, meist ab ca. 4 kHz |
    | **sch** | wie s, aber tiefer (ab ca. 2 bis 2,5 kHz) |
    | **f** | sehr schwach und breit verteilt |
    | **Verschlusslaut** (p, t, k) | weisse Lücke (Verschluss, ca. 50 bis 100 ms), dann **Burst** als senkrechter Strich, dann bei stimmlosen Lauten Behauchung, danach setzen die Pulsstreifen ein |
    | **Nasal** (m, n) | stimmhaft (Streifen), deutlich schwächer als ein Vokal, Energie unter ca. 500 Hz |

    - Die Zeit vom Burst bis zum ersten Pulsstreifen ist die **VOT** (Voice Onset Time, Lektion 5).
    - **Übergänge:** Beim Wechsel von Konsonant zu Vokal biegen sich die Formanten (**Transitionen**).
      Diese Bögen verraten den Artikulationsort.

    **Vokale ablesen** (Richtwerte Männerstimme, Peterson & Barney, 1952):

    - **F1 hängt an der Mundöffnung:** offen (a) = F1 hoch; geschlossen (i, u) = F1 tief.
    - **F2 hängt an der Zungenposition:** vorne (i) = F2 hoch; hinten (u) = F2 tief.
    - a ca. 730 / 1090 Hz, i ca. 270 / 2290 Hz, u ca. 300 / 870 Hz.

    ### Demo B: Lese-Rätsel

    Drei Vokale ohne Beschriftung (Breitband, 5 ms). Lies F1 und F2 ab und ordne a, i, u zu,
    bevor du die Lösung einschaltest.
    """)
    return


@app.cell
def _(mo):
    zeige = mo.ui.switch(label="Lösung zeigen", value=False)
    zeige
    return (zeige,)


@app.cell
def _(A, I, U, als_wav, mo, np, plt, stille, vokal, zeichne, zeige):
    _folge = [("u", U), ("a", A), ("i", I)]
    _raetsel = np.concatenate([np.concatenate([vokal(0.35, 120, 120, _fm), stille(0.1)]) for _, _fm in _folge])
    _fig, _ax = plt.subplots(figsize=(10, 3.5))
    zeichne(_raetsel, 5, "Welcher Vokal ist 1, 2 und 3?", _ax, fmax=4000)
    for _k, (_name, _) in enumerate(_folge):
        _ax.text(0.175 + 0.45 * _k, 3700, _name if zeige.value else str(_k + 1), ha="center", fontsize=14, color="tab:red")
    plt.tight_layout()
    mo.vstack([_fig, mo.audio(als_wav(_raetsel))])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Darstellung beachten

    - Die Farbe ist **logarithmisch** (dB, Lektion 4). Der gewählte **Dynamikbereich** (z. B. 70 dB)
      entscheidet, ob schwache Rauschanteile sichtbar sind. **Weiss heisst nicht "keine Energie"**,
      sondern nur "unterhalb des gewählten Bereichs".
    - Die Obergrenze der Frequenzachse ist die **Nyquist-Frequenz** (Lektion 3). Bei Telefonqualität
      (8 kHz Abtastung) endet das Bild bei 4 kHz, das s verschwindet fast ganz.
    - In **Praat** ist die "window length" 0,005 s die Standardeinstellung, also ein
      Breitband-Spektrogramm (Boersma & Weenink).

    ## 5. Klinischer Blick: Verschluss oder Reibung?

    Die Spektrografie ist eine Standardmethode der Dysarthrie-Forschung (Kent et al., 1999).
    Beispiele: verlängerte oder verkürzte VOT, flache Formanttransitionen bei ungenauer Artikulation,
    und bei Parkinson die **Spirantisierung**: Verschlüsse werden nicht vollständig gebildet. Bei
    einem sauberen **t** ist die Zunge kurz ganz geschlossen, im Spektrogramm eine **weisse Lücke**,
    dann ein Burst. Schliesst die Zunge nicht ganz, strömt während des "Verschlusses" Luft durch einen
    engen Spalt, und in der Lücke erscheint schwaches **Reibungsrauschen** (Weismer, 1984).

    ### Demo C: Ist die Lücke vor dem Burst leer?
    """)
    return


@app.cell
def _(mo):
    leck = mo.ui.slider(0.0, 0.3, value=0.0, step=0.02, label="Rauschen während des Verschlusses", show_value=True)
    dyn = mo.ui.slider(30, 90, value=70, step=5, label="Dynamikbereich der Darstellung (dB)", show_value=True)
    mo.hstack([leck, dyn])
    return dyn, leck


@app.cell
def _(A, als_wav, dyn, leck, mo, np, plt, rauschen, vokal, zeichne):
    _lueck = rauschen(0.08, 2500, 7500, max(leck.value, 1e-6), seed=4)
    _sig = np.concatenate([
        vokal(0.25, 120, 115, A),
        _lueck,
        rauschen(0.008, 300, 7800, 0.9, seed=2),
        rauschen(0.04, 1500, 7000, 0.15, seed=3),
        vokal(0.25, 115, 100, A),
    ])
    _fig, _ax = plt.subplots(figsize=(10, 3.5))
    zeichne(_sig, 4, "'ata': Ist die Lücke vor dem Burst leer?", _ax, dyn=dyn.value)
    plt.tight_layout()
    mo.vstack([_fig, mo.audio(als_wav(_sig))])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Beobachtungsaufgaben**

    1. Demo A bei 4 ms: Zähle die senkrechten Streifen in 0,1 s des ersten a. Passt das zur Tonhöhe (ca. 110 bis 130 Hz)?
    2. Demo A bei 40 ms: Wo sind die Pulsstreifen geblieben? Wie scharf ist der Burst des t noch?
    3. Demo A: Ab welcher Frequenz beginnt die Energie des s? Warum ist das bei 8 kHz Abtastrate ein Problem?
    4. Demo B: Löse das Rätsel, bevor du die Lösung einschaltest.
    5. Demo C: Stelle das Rauschen auf 0,04 und den Dynamikbereich auf 40 dB, dann auf 80 dB. Was ändert sich?

    ## 6. Wichtige Zahlen und Faustregeln

    | Grösse | Wert |
    |---|---|
    | Breitband, klassisch | 300 Hz Filter, ca. 3 bis 5 ms Fenster |
    | Schmalband, klassisch | 45 Hz Filter, ca. 20 bis 50 ms Fenster |
    | Abstand der Pulsstreifen | $1/F0$, bei 100 Hz also 10 ms |
    | Abstand der Harmonischen | F0 |
    | s-Energie | meist ab ca. 4 kHz |
    | Verschlusslücke | ca. 50 bis 100 ms |
    | VOT stimmlose Plosive | grob 40 bis 100 ms |

    ## 7. Typische Fehler und Missverständnisse

    - **"Die waagrechten Linien im Schmalband sind die Formanten."** Falsch: Das sind die Harmonischen. Formanten erkennt man dort nur daran, welche Harmonischen besonders dunkel sind.
    - **"Die senkrechten Streifen sind Störungen."** Nein, jeder Streifen ist ein Stimmlippenschluss. Beim Flüstern fehlen sie (Lektion 2, 5).
    - **"Es gibt das eine richtige Spektrogramm."** Nein, jedes Bild ist ein Kompromiss (Gabor, 1946; Lektion 8).
    - **"Weiss bedeutet keine Energie."** Nur unterhalb des gewählten Dynamikbereichs (Demo C).
    - **Hohes F1 mit hoher Zunge verwechseln:** Umgekehrt. F1 hoch heisst Mund offen, Zunge tief.

    ## 8. Bezug zu anderen Lektionen

    - **Lektion 2:** Streifen und Harmonische = Quelle, Balken = Filter, jetzt getrennt im Bild.
    - **Lektion 3, 4:** Nyquist begrenzt die Frequenzachse, dB bestimmt die Farbskala.
    - **Lektion 5, 6:** Stille, stimmhaft und stimmlos sieht man hier direkt.
    - **Ausblick:** Lektion 11 (Mel) verbiegt die Frequenzachse wie das Ohr, Lektion 12 (MFCC) fasst die Balken in wenige Zahlen, Lektion 13 (F0) und 14 (Formanten) messen automatisch, was du heute von Hand abliest, Lektion 22 lässt neuronale Netze direkt auf Spektrogrammen lernen.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9. Übung: Pulsstreifen automatisch zählen

    Im Breitband entspricht jeder Pulsstreifen einem kurzen Energiestoss. Schätze F0 des ersten "a"
    (die ersten 0,3 s von `wort`), indem du

    1. die Energie in **1-ms-Rahmen** berechnest (Quadrat, Summe pro Rahmen),
    2. mit `find_peaks` die Spitzen suchst (Tipp: Mindestabstand `distance=4` Rahmen, damit pro
       Periode nur eine Spitze zählt),
    3. die Anzahl Spitzen durch die Dauer teilst.

    Der echte F0-Verlauf steigt von 110 auf 130 Hz, der Mittelwert liegt also bei 120 Hz.
    """)
    return


@app.cell
def _(SR, find_peaks, mo, np, wort):
    # DEINE LÖSUNG
    f0_schaetzung = None

    _ = (SR, find_peaks, np, wort)
    mo.md("*Noch nicht ausgefüllt.*" if f0_schaetzung is None
          else f"Geschätzte mittlere F0: **{f0_schaetzung:.0f} Hz** (erwartet ca. 120 Hz)")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion({
        "Lösung anzeigen": mo.md(r"""
```python
segment = wort[: int(0.30 * SR)]
L = int(0.001 * SR)                                         # 16 Werte = 1 ms
energie = np.array([np.sum(segment[i:i + L] ** 2) for i in range(0, len(segment) - L, L)])
spitzen, _ = find_peaks(energie, distance=4, height=0.1 * energie.max())
f0_schaetzung = len(spitzen) / 0.30
```

Das ergibt ungefähr 120 Hz. Genau das machst du mit dem Auge, wenn du Streifen zählst. Die
Methode ist aber grob: Rampen am Anfang und Ende, Rauschen oder eine Knarrstimme bringen sie schnell
durcheinander. Robuste F0-Verfahren (Autokorrelation, YIN) kommen in Lektion 13.
""")
    })
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 10. Verständnisfragen

    Beantworte jede Frage **in eigenen Worten** und kopiere die Antworten danach in den Chat.

    **Frage 1.** Erkläre einem Kollegen ohne Technikhintergrund mit einer eigenen Analogie, warum man
    im Breitband-Spektrogramm die einzelnen Stimmlippenpulse sieht, aber keine Harmonischen, und im
    Schmalband genau umgekehrt.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_1 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_1, mo.accordion({"Hinweis": mo.md(
        "Vergleiche die Fensterlänge mit der Dauer einer Periode, und die Frequenzauflösung mit dem "
        "Abstand der Harmonischen. Denk an eine Kamera mit kurzer oder langer Belichtungszeit, oder "
        "an ein Sieb mit groben oder feinen Maschen."
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Frage 2.** Was würde im Spektrogramm passieren, wenn dieselbe Person das Wort "Tasse" einmal
    normal und einmal geflüstert spricht? Was verschwindet, was bleibt, und warum? (Denke an Quelle
    und Filter.)
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_2 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_2, mo.accordion({"Hinweis": mo.md(
        "Gehe Laut für Laut durch: t, a, ss, e. Welche davon haben überhaupt eine stimmhafte Quelle? "
        "Was zeigt die Quelle im Bild (Streifen, Harmonische), was der Filter (Balken)?"
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Frage 3.** Eine Logopädin zeigt dir zwei Spektrogramme des Wortes "Tante", eines von einer
    gesunden Person, eines von einer Person mit Parkinson. Woran würdest du im Bild einen
    unvollständigen Verschluss beim t erkennen, und warum würde ein Programm, das nur die
    RMS-Lautstärke pro Rahmen misst (Lektion 6), das leicht übersehen?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_3 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_3, mo.accordion({"Hinweis": mo.md(
        "Spiele mit Demo C. Wo im Bild (Zeit und Frequenz) erscheint das Rauschen, und wie laut ist "
        "es verglichen mit dem Vokal daneben? Welche Information hat eine RMS-Zahl pro Rahmen, welche "
        "nicht?"
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Literatur

    - Boersma, P., & Weenink, D. *Praat: doing phonetics by computer* [Computerprogramm]. www.praat.org
    - Gabor, D. (1946). Theory of communication. *Journal of the Institution of Electrical Engineers, Part III, 93*(26), 429 bis 457.
    - Kent, R. D., Weismer, G., Kent, J. F., Vorperian, H. K., & Duffy, J. R. (1999). Acoustic studies of dysarthric speech: Methods, progress, and potential. *Journal of Communication Disorders, 32*(3), 141 bis 186.
    - Koenig, W., Dunn, H. K., & Lacy, L. Y. (1946). The sound spectrograph. *Journal of the Acoustical Society of America, 18*(1), 19 bis 49. doi:10.1121/1.1916342
    - Ladefoged, P., & Johnson, K. (2014). *A Course in Phonetics* (7. Aufl.). Cengage Learning. Kapitel 8.
    - Peterson, G. E., & Barney, H. L. (1952). Control methods used in a study of the vowels. *Journal of the Acoustical Society of America, 24*(2), 175 bis 184.
    - Potter, R. K., Kopp, G. A., & Green, H. C. (1947). *Visible Speech.* New York: Van Nostrand.
    - Weismer, G. (1984). Articulatory characteristics of Parkinsonian dysarthria: Segmental and phrase level timing, spirantization, and glottal supraglottal coordination. In M. R. McNeil, J. C. Rosenbek & A. E. Aronson (Hrsg.), *The Dysarthrias: Physiology, Acoustics, Perception, Management* (S. 101 bis 130). College Hill Press.
    """)
    return


if __name__ == "__main__":
    app.run()
