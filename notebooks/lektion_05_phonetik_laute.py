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
    from scipy.signal import butter, lfilter, sosfilt

    # Chrome kennt den WAV-Namen von Python 3.14 nicht. Ohne diese Zeile bleiben die Töne stumm.
    mimetypes.add_type("audio/wav", ".wav")

    return butter, io, lfilter, mo, np, plt, sosfilt, wavfile


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lektion 05: Phonetik für Signalverarbeiter

    *Modul 1: Grundlagen Schall und Sprache*

    **Rückblick:** Lektion 2 hat das Quelle-Filter-Modell eingeführt, Lektion 3 und 4 die
    Digitalisierung. Heute benutzen wir das Modell, um **alle** Sprachlaute systematisch zu
    beschreiben, auch die Konsonanten.

    ## Lernziele

    Nach dieser Lektion kannst du

    1. jeden Sprachlaut mit drei Fragen beschreiben: Welche **Quelle**? Welcher **Filter**? Was passiert in der **Zeit**?
    2. die drei Schallquellen der Sprache unterscheiden: Stimmton, Rauschen, kurzer Knall,
    3. erklären, warum stimmlose Laute wie f, s, sch **keine Grundfrequenz** haben und trotzdem hörbar und verständlich sind,
    4. Vokale über F1 und F2 im Vokaldreieck einordnen,
    5. Konsonanten nach Art, Ort und Stimmhaftigkeit ordnen und sagen, wie sie im Signal aussehen,
    6. begründen, warum ein schrumpfendes Vokaldreieck ein Biomarker für Parkinson ist.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Grundbegriffe

    - **Phonetik:** die Wissenschaft von den Sprachlauten: wie sie gebildet (artikulatorisch),
      übertragen (akustisch) und gehört (perzeptiv) werden. Für uns zählt vor allem die akustische Seite.
    - **Phon / Phonem:** Ein Phon ist ein konkreter Sprachlaut. Ein Phonem ist die kleinste
      Lauteinheit, die in einer Sprache Bedeutung unterscheidet (*T*asse gegen *K*asse).
    - **Laut ist nicht Buchstabe:** "sch" sind drei Buchstaben, aber ein Laut. Das s in "Sonne"
      (stimmhaft) und in "Tasse" (stimmlos) sind zwei verschiedene Laute.

    ## 2. Das Baukastenprinzip: drei Quellen

    Jeder Laut entsteht aus einer Quelle, die von einem Filter geformt wird (Fant, 1960;
    Stevens, 1998). Sprache hat aber **drei** Energiequellen:

    1. **Stimmton:** Die Stimmlippen schwingen periodisch. Ergibt F0 und Obertöne.
       Laute damit heissen **stimmhaft** (alle Vokale, m, n, l, w).
    2. **Rauschen (Friktionsrauschen):** Luft wird durch eine sehr enge Stelle gepresst, wird
       dahinter wirbelig (**Turbulenz**) und erzeugt ein breites Zischen ohne F0. Das ist eine
       **eigene Quelle**, kein Filter.
    3. **Knall (Burst):** Ein Verschluss wird plötzlich geöffnet, der aufgestaute Druck entweicht.
       Sehr kurz (wenige Millisekunden).

    Laute ohne Stimmlippenschwingung heissen **stimmlos** (f, s, sch, ch, h, p, t, k). Quellen
    lassen sich **kombinieren**: Das stimmhafte s in "Sonne" ist Stimmton plus Rauschen.

    > **Analogie:** eine Küche. Der Stimmton ist ein summender Wasserkocher (regelmässig),
    > das Rauschen ein Wasserhahn, der in die Spüle prasselt (unregelmässig), der Knall eine
    > Sektflasche, die aufploppt (einmalig). Der Raum, in dem es passiert, färbt jeden Klang.

    Der **Ort** der Rauschquelle variiert: beim h und beim Flüstern an der Stimmritze, bei f an
    Lippen und Zähnen, bei s am Zahndamm, bei sch etwas weiter hinten.

    **Flüstern ist nicht "nur Filter".** Ein Filter allein erzeugt keinen Schall. Beim Flüstern
    strömt Luft turbulent durch die halb offene Stimmritze; diese Rauschquelle geht durch
    denselben Vokaltrakt, also bleiben die Formanten (Vokale, Wörter verständlich), die F0 fehlt
    (keine Melodie). Bei f, s, sch liegt die Rauschquelle im Mund; auch dort keine F0. Ein
    F0-Algorithmus muss solche Abschnitte als **stimmlos** markieren und darf keinen Wert ausgeben.

    ### Demo A: Laute aus Quelle und Filter bauen

    Wähle einen Laut. Die Zelle zeigt Wellenform, Spektrum, eine Periodizitätsmessung
    (Autokorrelation, Lektion 13) und die Nulldurchgänge pro Sekunde (Lektion 6).
    """)
    return


@app.cell(hide_code=True)
def _(butter, io, lfilter, np, sosfilt, wavfile):
    SR = 22050  # höher als 16 kHz, damit das s (Energie bis 8 kHz und mehr) Platz hat
    DAUER = 1.0

    def als_wav(x, sr=SR):
        puffer = io.BytesIO()
        x = x / max(np.max(np.abs(x)), 1e-9) * 0.8
        wavfile.write(puffer, sr, (x * 32767).astype(np.int16))
        return puffer.getvalue()

    def stimmton(f0=120, n=int(DAUER * SR)):
        q = np.zeros(n)
        q[:: int(SR / f0)] = 1.0
        return lfilter([1.0], [1.0, -0.97], q)  # weicher Stimmlippenpuls

    def rauschen(n=int(DAUER * SR), seed=0):
        return np.random.default_rng(seed).standard_normal(n)

    def formantfilter(x, formanten, bandbreite=90):
        for f in formanten:
            r = np.exp(-np.pi * bandbreite / SR)
            th = 2 * np.pi * f / SR
            x = lfilter([1 - r], [1, -2 * r * np.cos(th), r * r], x)
        return x

    def bandpass(x, lo, hi):
        sos = butter(4, [lo, hi], btype="band", fs=SR, output="sos")
        return sosfilt(sos, x)

    # Mittlere Formanten von Männerstimmen nach Peterson & Barney (1952), gerundet
    VOKALE = {"a": (730, 1090, 2440), "i": (270, 2290, 3010), "u": (300, 870, 2240)}

    def laut_bauen(name):
        if name in VOKALE:
            return formantfilter(stimmton(), VOKALE[name])
        if name == "s (stimmlos)":
            return bandpass(rauschen(), 4500, 10000)
        if name == "sch (stimmlos)":
            return bandpass(rauschen(), 2000, 6000)
        if name == "f (stimmlos)":
            return 0.3 * bandpass(rauschen(), 300, 10000)
        if name == "stimmhaftes s, wie in 'Sonne' (beide Quellen)":
            _rausch = bandpass(rauschen(), 4500, 10000)
            _ton = formantfilter(stimmton(), (300, 1500, 2500))
            return _ton / np.std(_ton) + 0.4 * _rausch / np.std(_rausch)
        if name == "h / Flüstern 'a' (Rauschen an der Stimmritze)":
            return formantfilter(rauschen(), VOKALE["a"], bandbreite=200)
        raise ValueError(name)

    def periodizitaet(x, sr=SR, start=0.4):
        """Höchste normierte Autokorrelation für Perioden zwischen 2,5 und 14 ms (F0 70 bis 400 Hz)."""
        seg = x[int(start * sr): int((start + 0.04) * sr)]
        seg = seg - np.mean(seg)
        ac = np.correlate(seg, seg, mode="full")[len(seg) - 1:]
        ac = ac / (ac[0] + 1e-12)
        lo, hi = int(sr / 400), int(sr / 70)
        k = lo + int(np.argmax(ac[lo:hi]))
        return float(ac[k]), sr / k

    def nulldurchgaenge_pro_s(x, sr=SR):
        return float(np.mean(np.abs(np.diff(np.sign(x))) > 0) * sr)

    LAUTE = list(VOKALE) + [
        "s (stimmlos)",
        "sch (stimmlos)",
        "f (stimmlos)",
        "stimmhaftes s, wie in 'Sonne' (beide Quellen)",
        "h / Flüstern 'a' (Rauschen an der Stimmritze)",
    ]
    return (
        LAUTE,
        SR,
        VOKALE,
        als_wav,
        bandpass,
        formantfilter,
        laut_bauen,
        nulldurchgaenge_pro_s,
        periodizitaet,
        rauschen,
        stimmton,
    )


@app.cell(hide_code=True)
def _(LAUTE, mo):
    laut = mo.ui.dropdown(LAUTE, value="a", label="Laut")
    laut
    return (laut,)


@app.cell(hide_code=True)
def _(SR, als_wav, laut, laut_bauen, mo, np, nulldurchgaenge_pro_s, periodizitaet, plt):
    _x = laut_bauen(laut.value)
    _per, _f0 = periodizitaet(_x)
    _zcr = nulldurchgaenge_pro_s(_x)

    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(10, 3))
    _i0 = int(0.4 * SR)
    _seg = _x[_i0: _i0 + int(0.03 * SR)]
    _ax1.plot(np.arange(len(_seg)) / SR * 1000, _seg, lw=0.9)
    _ax1.set_title("Wellenform, 30 ms")
    _ax1.set_xlabel("Zeit (ms)")
    _spek = np.abs(np.fft.rfft(_x[_i0: _i0 + 4096] * np.hanning(4096)))
    _f = np.fft.rfftfreq(4096, 1 / SR)
    _ax2.plot(_f, 20 * np.log10(_spek / _spek.max() + 1e-9), lw=0.8)
    _ax2.set_xlim(0, SR / 2)
    _ax2.set_ylim(-70, 2)
    _ax2.set_title("Spektrum (dB)")
    _ax2.set_xlabel("Frequenz (Hz)")
    for _a in (_ax1, _ax2):
        _a.grid(alpha=0.3)
    plt.tight_layout()

    _urteil = (
        f"periodisch, also **stimmhaft**: geschätzte F0 etwa **{_f0:.0f} Hz**"
        if _per > 0.5
        else "kaum periodisch, also **stimmlos**: hier gibt es **keine F0**"
    )
    mo.vstack([
        mo.md(
            f"Periodizität (0 = Rauschen, 1 = perfekt periodisch): **{_per:.2f}**, {_urteil}.  \n"
            f"Nulldurchgänge pro Sekunde: **{_zcr:,.0f}** (Rauschen mit hohen Frequenzen kreuzt die Nulllinie sehr oft)."
        ),
        _fig,
        mo.audio(als_wav(_x)),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Beobachtungsaufgaben zu Demo A**

    1. Vergleiche "a" und "s": Wie unterscheiden sich Wellenform, Spektrum und Periodizität?
    2. Vergleiche "s" und "sch": Wo liegt die Energie? (Antwort im nächsten Abschnitt.)
    3. "Flüstern a": Die Formanten sind noch da, die Periodizität nicht. Was sagt das über Quelle und Filter?

    ## 3. Vokale und das Vokaldreieck

    Quelle: Stimmton. Filter: offener Vokaltrakt, geformt durch Zunge, Kiefer und Lippen.

    - **F1** hängt vor allem an der **Öffnung** (Kiefer, Zungenhöhe): offener Mund (a) gibt hohes F1, geschlossener (i, u) tiefes F1.
    - **F2** hängt vor allem an der Zungenposition **vorne/hinten** (und Lippenrundung): Zunge vorne (i) gibt hohes F2, Zunge hinten mit runden Lippen (u) tiefes F2.
    - Trägt man F1 gegen F2 auf, spannen die Eckvokale a, i, u das **Vokaldreieck** auf. Alle anderen Vokale liegen darin.
    - Peterson & Barney (1952): Vokale verschiedener Sprecher **überlappen** stark, weil Frauen und Kinder kürzere Vokaltrakte und höhere Formanten haben (Frauen rund 15 bis 20 % höher). Formanten müssen darum oft **normiert** oder innerhalb einer Person verglichen werden.

    **Vowel Articulation Index (VAI)** nach Skodda et al. (2011):

    $$\text{VAI} = \frac{F2_i + F1_a}{F1_i + F1_u + F2_u + F2_a}$$

    In Worten: Oben stehen die Werte, die bei deutlicher Aussprache **gross** werden (F2 von i,
    F1 von a), unten die, die dann **klein** werden. Rutschen alle Vokale zur Mitte, wird der
    Zähler kleiner und der Nenner grösser, der VAI sinkt. Weil es ein Verhältnis ist, kürzt sich
    die Vokaltraktlänge teilweise heraus, was den Vergleich zwischen Personen erleichtert.

    ### Demo B: Das Vokaldreieck schrumpfen lassen

    Der Regler bestimmt, wie weit die Vokale von der Mitte (neutraler Vokal, F1 etwa 500 Hz,
    F2 etwa 1500 Hz) entfernt sind.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    umfang = mo.ui.slider(0.3, 1.0, value=1.0, step=0.05, label="Artikulationsumfang (1 = gesund, deutlich)", show_value=True)
    umfang
    return (umfang,)


@app.cell(hide_code=True)
def _(VOKALE, mo, np, plt, umfang):
    _mitte = np.array([500.0, 1500.0])
    _p = {v: _mitte + umfang.value * (np.array(VOKALE[v][:2]) - _mitte) for v in "aiu"}

    def _flaeche(p):
        (x1, y1), (x2, y2), (x3, y3) = p["a"], p["i"], p["u"]
        return abs(x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2)) / 2

    def _vai(p):
        return (p["i"][1] + p["a"][0]) / (p["i"][0] + p["u"][0] + p["u"][1] + p["a"][1])

    _ref = {v: np.array(VOKALE[v][:2], float) for v in "aiu"}

    _fig, _ax = plt.subplots(figsize=(5, 4))
    for _pp, _stil, _lab in [(_ref, "k--", "gesund (Referenz)"), (_p, "r-", "aktuell")]:
        _ax.plot([_pp[v][1] for v in "aiua"], [_pp[v][0] for v in "aiua"], _stil, label=_lab)
    for _v in "aiu":
        _ax.annotate(_v, (_p[_v][1], _p[_v][0]), fontsize=14, color="r")
    _ax.invert_xaxis()
    _ax.invert_yaxis()
    _ax.set_xlabel("F2 (Hz)  hinten <-> vorne")
    _ax.set_ylabel("F1 (Hz)  offen <-> geschlossen")
    _ax.legend(fontsize=8)
    _ax.grid(alpha=0.3)
    plt.tight_layout()
    mo.vstack([
        mo.md(f"Dreiecksfläche: **{_flaeche(_p) / 1000:.0f} tausend Hz²** "
              f"(Referenz {_flaeche(_ref) / 1000:.0f}). VAI: **{_vai(_p):.2f}** (Referenz {_vai(_ref):.2f})."),
        _fig,
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Konsonanten

    Konsonanten ordnet man nach drei Merkmalen: **Artikulationsart** (wie), **Artikulationsort**
    (wo) und **Stimmhaftigkeit**.

    | Art | Bildung | Beispiele |
    |---|---|---|
    | Plosiv | Verschluss, dann Lösung | p, t, k, b, d, g |
    | Frikativ | Engstelle, Rauschen | f, s, sch, ch, h |
    | Nasal | Luft durch die Nase | m, n, ng |
    | Lateral / Approximant | vokalähnlich | l, j |

    | Ort | Beispiele |
    |---|---|
    | Lippen | p, b, m, f |
    | Zahndamm | t, d, n, s |
    | harter Gaumen | sch, ich-Laut |
    | weicher Gaumen | k, g, ach-Laut |
    | Stimmritze | h |

    **Frikative:** Rauschquelle an einer Engstelle. Das Spektrum wird vor allem durch den kleinen
    Raum **vor** der Engstelle gefiltert. **Je kleiner dieser Raum, desto höher die Energie:**
    s hat seinen Schwerpunkt grob bei 4 bis 8 kHz; sch liegt tiefer, etwa 2,5 bis 5 kHz, weil die
    Lippen gerundet und vorgestülpt sind und der Raum davor grösser ist; f ist flach und leise.
    Jongman et al. (2000) zeigen, dass Lage des Spektralgipfels, spektrale Momente und Amplitude
    die Frikativ-Orte unterscheiden.

    **Plosive** haben drei Phasen: **Verschluss** (fast Stille, bei b, d, g evtl. leises Brummen),
    **Knall** (kurzer breiter Energiestoss), dann Übergang in den Vokal. Bei p, t, k folgt erst ein
    Hauchgeräusch, bevor die Stimme einsetzt. Diese Zeit vom Knall bis zum Stimmeinsatz heisst
    **Voice Onset Time (VOT)**: lang bei p, t, k (etwa 40 bis 100 ms), kurz bei b, d, g (etwa 0
    bis 20 ms) (Lisker & Abramson, 1964).

    **Nasale** (m, n, ng): stimmhaft, Gaumensegel gesenkt, Schall durch die Nase. Viel Energie
    unter 500 Hz, leiser als Vokale, dazu **Antiresonanzen** (Löcher im Spektrum).

    ### Was der Signalverarbeiter sieht

    | Lautklasse | Quelle | Wellenform | Spektrum |
    |---|---|---|---|
    | Vokal | Stimmton | periodisch, gross | Harmonische, klare Formanten |
    | stimmloser Frikativ | Rauschen | unregelmässig, kleiner | breit, Energie hoch, keine Harmonischen |
    | stimmhafter Frikativ | Stimmton plus Rauschen | periodisch mit Gekräusel | Harmonische unten, Rauschen oben |
    | Plosiv | Stille, dann Knall | Lücke, dann Spitze | kurzer breiter Energiestoss |
    | Nasal | Stimmton | periodisch, gedämpft | Energie tief, Löcher |

    ### Demo C: Warum F0 in stimmlosen Lauten Messmüll ist

    Wir bauen "Fisch" grob nach (f, i, sch) und lassen einen naiven Tracker in jedem 40-ms-Stück
    die beste Periode suchen, **ohne** Stimmhaft/Stimmlos-Entscheidung. Vergleiche mit einem
    Tracker, der Stücke mit Periodizität unter 0,5 verwirft.
    """)
    return


@app.cell(hide_code=True)
def _(SR, VOKALE, als_wav, bandpass, formantfilter, mo, np, periodizitaet, plt, rauschen, stimmton):
    _f = 0.3 * bandpass(rauschen(int(0.15 * SR), seed=1), 300, 10000)
    _i = formantfilter(stimmton(120, int(0.3 * SR)), VOKALE["i"])
    _sch = bandpass(rauschen(int(0.25 * SR), seed=2), 2000, 6000)
    _teile = [_f / np.std(_f) * 0.3, _i / np.std(_i), _sch / np.std(_sch) * 0.6]
    fisch = np.concatenate(_teile)

    _starts = np.arange(0, len(fisch) / SR - 0.045, 0.02)
    _naiv, _sauber = [], []
    for _s in _starts:
        _p, _f0 = periodizitaet(fisch, start=_s)
        _naiv.append(_f0)
        _sauber.append(_f0 if _p > 0.5 else np.nan)

    _fig, _ax = plt.subplots(figsize=(8, 2.8))
    _ax.plot(_starts, _naiv, "o", color="tab:orange", label="naiv (immer ein Wert)")
    _ax.plot(_starts, _sauber, "o", color="tab:blue", label="mit stimmlos-Erkennung")
    _ax.set_xlabel("Zeit (s)")
    _ax.set_ylabel("F0 (Hz)")
    _ax.legend(fontsize=8)
    _ax.grid(alpha=0.3)
    plt.tight_layout()
    mo.vstack([
        mo.audio(als_wav(fisch)),
        mo.md(f"Standardabweichung F0: naiv **{np.std(_naiv):.0f} Hz**, sauber **{np.nanstd(_sauber):.1f} Hz**"),
        _fig,
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Wichtige Zahlen und Faustregeln

    | Grösse | Wert |
    |---|---|
    | a (Männer) | F1 ca. 730 Hz, F2 ca. 1090 Hz |
    | i (Männer) | F1 ca. 270 Hz, F2 ca. 2290 Hz |
    | u (Männer) | F1 ca. 300 Hz, F2 ca. 870 Hz |
    | Frauen, Kinder | Formanten rund 15 bis 20 % bzw. deutlich höher |
    | Energie s / sch | grob 4 bis 8 kHz / 2,5 bis 5 kHz |
    | Knall eines Plosivs | wenige ms |
    | VOT stimmlos / stimmhaft | ca. 40 bis 100 ms / 0 bis 20 ms |

    Faustregeln: **Mund weiter offen, F1 höher. Zunge weiter vorne, F2 höher. Raum vor der Enge
    kleiner, Frikativ-Energie höher.** Zu Lektion 3: Bei 16 kHz ist bei 8 kHz Schluss; für Vokale
    reicht das, vom s geht ein Teil verloren. Am Telefon fehlt das s fast ganz.

    ## 6. Typische Fehler und Missverständnisse

    - **"Stimmlos heisst leise oder ohne Schall."** Nein. Ein s ist laut; die Energie kommt aus Rauschen.
    - **"Flüstern ist nur Filter ohne Quelle."** Nein. Die Quelle ist Rauschen an der Stimmritze.
    - **"Jeder Abschnitt hat eine F0."** Nein. Stimmlose Laute und Pausen haben keine (Demo C).
    - **"Ein Buchstabe ist ein Laut."** Nein, Phonetik arbeitet mit Lauten, nicht mit Schrift.
    - **"Höhere Formanten heissen höhere Stimme."** Nein, F0 und Formanten sind unabhängig.
    - **"Gleiche Formanten heissen gleicher Vokal, egal wer spricht."** Nein, Werte müssen normiert werden.

    ## 7. Bezug zu anderen Lektionen und zur Klinik

    - **Lektion 2:** Das Quelle-Filter-Modell wird hier um Rauschquelle und Knall erweitert.
    - **Lektion 3:** Wo die Energie liegt, bestimmt die nötige Abtastrate.
    - **Lektion 6:** Die Nulldurchgangsrate trennt stimmhaft und stimmlos.
    - **Lektion 13 (F0):** braucht eine Stimmhaft/Stimmlos-Entscheidung. **Lektion 14:** misst F1, F2 automatisch. **Lektion 17 (VAD):** trennt Stille, stimmlose und stimmhafte Abschnitte.

    **Parkinson:** Hypokinetische Dysarthrie bedeutet kleinere, langsamere Bewegungen von Zunge,
    Kiefer und Lippen. Die Vokale rutschen zur Mitte, das Vokaldreieck schrumpft. Skodda et al.
    (2011) fanden einen reduzierten VAI schon bei leichter Dysarthrie und noch erhaltener
    Verständlichkeit; über rund drei Jahre sank er weiter (Skodda et al., 2012). Rusz et al.
    (2011) fanden bei 78 % der früh erkrankten, unbehandelten Patienten Auffälligkeiten in Stimme,
    Artikulation oder Prosodie; am trennschärfsten war die F0-Variabilität. Auch ungenaue
    Konsonanten gehören dazu, z. B. ein Plosiv, der nicht ganz schliesst und wie ein Frikativ klingt.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8. Übung: "ta" gegen "da" über die VOT

    Baue eine Silbe aus: 80 ms Stille (Verschluss), 5 ms Knall (kurzes breites Rauschen),
    dann eine **Hauchphase** (Rauschen durch die a-Formanten) der Länge `vot_ms`, dann 300 ms
    stimmhaftes "a". Erzeuge zwei Versionen mit `vot_ms = 70` und `vot_ms = 10`. Welche klingt
    nach "ta", welche nach "da"?

    Die Hilfsfunktionen `rauschen(n)`, `stimmton(f0, n)`, `formantfilter(x, formanten)` und
    `VOKALE["a"]` stehen bereit.
    """)
    return


@app.cell
def _(SR, VOKALE, als_wav, formantfilter, mo, np, rauschen, stimmton):
    def silbe(vot_ms):
        # DEINE LÖSUNG: die vier Teile erzeugen und mit np.concatenate verbinden
        return None

    _ta, _da = silbe(70), silbe(10)
    if _ta is None:
        _aus = mo.md("*Noch nicht ausgefüllt.*")
    else:
        _aus = mo.vstack([
            mo.hstack([mo.md("**VOT 70 ms**"), mo.audio(als_wav(_ta))]),
            mo.hstack([mo.md("**VOT 10 ms**"), mo.audio(als_wav(_da))]),
        ])
    _ = (SR, VOKALE, formantfilter, np, rauschen, stimmton)
    _aus
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion({
        "Lösung anzeigen": mo.md(r"""
```python
def silbe(vot_ms):
    ms = lambda m: int(m / 1000 * SR)
    verschluss = np.zeros(ms(80))
    knall = rauschen(ms(5), seed=5) * 1.5
    hauch = 0.15 * formantfilter(rauschen(ms(vot_ms), seed=6), VOKALE["a"], bandbreite=200)
    hauch = hauch / (np.std(hauch) + 1e-9) * 0.15
    vokal = formantfilter(stimmton(120, ms(300)), VOKALE["a"])
    vokal = vokal / np.std(vokal) * 0.5
    return np.concatenate([verschluss, knall, hauch, vokal])
```

Mit 70 ms Hauch klingt es nach **"ta"** (stimmloser, behauchter Plosiv), mit 10 ms nach
**"da"**. Allein die Zeit zwischen Knall und Stimmeinsatz entscheidet hier über das Phonem.
Klinisch ist die VOT interessant, weil sie präzises Timing zwischen Mund und Kehlkopf verlangt.
""")
    })
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9. Verständnisfragen

    Beantworte jede Frage **in eigenen Worten** und kopiere die Antworten danach in den Chat.

    **Frage 1.** Erkläre einem Freund ohne Technikhintergrund mit einem eigenen Vergleich aus dem
    Alltag (nicht der Küche), woher beim "a" der Ton kommt und woher beim "s" das Zischen.
    Warum hat das "s" keine Grundfrequenz, ist aber trotzdem laut und gut verständlich?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_1 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_1, mo.accordion({"Hinweis": mo.md(
        "Zwei Arten, Luft zum Klingen zu bringen: regelmässig zerhacken oder durch eine Enge "
        "pressen. Was davon hat einen Takt? Und woran erkennt das Ohr ein s, wenn nicht an der "
        "Tonhöhe?"
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Frage 2.** Was würde mit dem Vokaldreieck eines Menschen passieren, der Zunge und Kiefer
    nur noch wenig bewegt, wie bei Parkinson? Warum ist das ein brauchbarer Biomarker, und warum
    darf man die Formantwerte einer Patientin nicht einfach mit Normwerten von Männern vergleichen?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_2 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_2, mo.accordion({"Hinweis": mo.md(
        "Spiele mit Demo B. Wovon hängen die absoluten Formantwerte ausser der Artikulation noch "
        "ab (Lektion 2, Röhrenlänge)? Warum hilft ein Verhältnis wie der VAI?"
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Frage 3.** Ein Programm berechnet in jedem 20-ms-Stück des Satzes "Fisch in der Tasse"
    eine F0 und daraus die F0-Variabilität (Standardabweichung). Es gibt auch bei "F", "sch" und
    "ss" einfach einen Wert aus. Was würde mit der gemessenen Variabilität passieren, und warum
    könnte man daraus einen falschen Schluss über Parkinson ziehen?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_3 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_3, mo.accordion({"Hinweis": mo.md(
        "Schau Demo C. Welche Werte liefert der naive Tracker in den Rauschabschnitten, und was "
        "machen sie mit der Standardabweichung? Welche F0-Variabilität ist bei Parkinson typisch "
        "(hoch oder tief), und was würde der Fehler also verdecken?"
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Literatur

    - Fant, G. (1960). *Acoustic Theory of Speech Production.* Mouton.
    - Jongman, A., Wayland, R., & Wong, S. (2000). Acoustic characteristics of English fricatives. *Journal of the Acoustical Society of America, 108*(3), 1252 bis 1263. doi:10.1121/1.1288413
    - Ladefoged, P., & Johnson, K. (2015). *A Course in Phonetics* (7. Aufl.). Cengage Learning.
    - Lisker, L., & Abramson, A. S. (1964). A cross-language study of voicing in initial stops: Acoustical measurements. *Word, 20*(3), 384 bis 422.
    - Peterson, G. E., & Barney, H. L. (1952). Control methods used in a study of the vowels. *Journal of the Acoustical Society of America, 24*(2), 175 bis 184.
    - Rusz, J., Cmejla, R., Ruzickova, H., & Ruzicka, E. (2011). Quantitative acoustic measurements for characterization of speech and voice disorders in early untreated Parkinson's disease. *Journal of the Acoustical Society of America, 129*(1), 350 bis 367. doi:10.1121/1.3514381
    - Skodda, S., Visser, W., & Schlegel, U. (2011). Vowel articulation in Parkinson's disease. *Journal of Voice, 25*(4), 467 bis 472. doi:10.1016/j.jvoice.2010.01.009
    - Skodda, S., Grönheit, W., & Schlegel, U. (2012). Impairment of vowel articulation as a possible marker of disease progression in Parkinson's disease. *PLoS ONE, 7*(2), e32132. doi:10.1371/journal.pone.0032132
    - Stevens, K. N. (1998). *Acoustic Phonetics.* MIT Press.
    """)
    return


if __name__ == "__main__":
    app.run()
