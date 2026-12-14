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
    from scipy.signal import lfilter

    # Chrome kennt den WAV-Namen von Python 3.14 nicht. Ohne diese Zeile bleiben die Töne stumm.
    mimetypes.add_type("audio/wav", ".wav")

    return io, lfilter, mo, np, plt, wavfile


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lektion 07: Die Fourier-Idee (jedes Signal als Summe von Sinuswellen)

    *Modul 2: Signalverarbeitung*

    **Rückblick:** In Lektion 6 haben wir RMS und Nulldurchgangsrate direkt aus der Wellenform
    berechnet. Die ZCR war eine grobe Abkürzung für "wo liegt die Energie im Spektrum". Heute
    lernen wir das Werkzeug, das diese Frage **genau** beantwortet.

    ## Lernziele

    Nach dieser Lektion kannst du

    1. in eigenen Worten erklären, was es heisst, ein Signal als **Summe von Sinuswellen** zu schreiben,
    2. den Unterschied zwischen **Zeitbereich** (Wellenform) und **Frequenzbereich** (Spektrum) beschreiben,
    3. intuitiv erklären, wie die Fourier-Transformation eine Frequenz "findet" (Vergleich mit Testwellen),
    4. sagen, was **DFT** und **FFT** sind und warum die FFT so wichtig wurde,
    5. die **Frequenzauflösung** aus der Dauer des Analysestücks berechnen (Auflösung = 1 / Dauer),
    6. im Spektrum eines Vokals die **Harmonischen** (F0) und die **Formanten** erkennen,
    7. begründen, warum man Fourier auch auf langsame Kurven anwenden kann, z. B. um einen **Stimmtremor** zu messen.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Die Grundidee

    Joseph Fourier (1822) behauptete: **Jede (vernünftige) Kurve lässt sich als Summe von
    Sinuswellen** verschiedener Frequenz, Stärke und Phase schreiben. Für Signale in der Praxis gilt das.

    Eine **Sinuswelle** ist durch drei Zahlen beschrieben: **Frequenz** (wie schnell),
    **Amplitude** (wie stark), **Phase** (wo sie startet).

    - **Zeitbereich:** das Signal als Werte über die Zeit (die Wellenform).
    - **Frequenzbereich / Spektrum:** dieselbe Information als Liste "welche Frequenz, wie stark".
      Man sieht nicht mehr den Verlauf, sondern die Zutaten.
    - Die **Fourier-Transformation** übersetzt vom einen ins andere, und auch zurück (inverse
      Transformation), **ohne Information zu verlieren**.

    > **Analogie Smoothie:** Du bekommst ein fertiges Getränk. Die Fourier-Transformation ist ein
    > Labor, das dir sagt: 40 % Erdbeere, 30 % Banane, 10 % Mango. Die Wellenform ist das Getränk,
    > das Spektrum das Rezept. Beides beschreibt dasselbe, nur anders.

    **Alltagsbeispiel:** Ein Akkord am Klavier ist in der Luft eine einzige komplizierte Druckkurve
    (Lektion 1). Trotzdem hört ein geübtes Ohr die einzelnen Töne heraus. Das Innenohr macht etwas
    Ähnliches wie Fourier: Verschiedene Stellen der Hörschnecke (Cochlea) reagieren auf
    verschiedene Frequenzen (Helmholtz, 1863; wichtig für Lektion 11, Mel-Skala).

    ### Demo A: Drei Zutaten mischen und wiederfinden
    """)
    return


@app.cell
def _(io, np, wavfile):
    SR = 16000

    def als_wav(x, sr=SR):
        puffer = io.BytesIO()
        x = x / max(np.max(np.abs(x)), 1e-9) * 0.8
        wavfile.write(puffer, sr, (x * 32767).astype(np.int16))
        return puffer.getvalue()

    def spektrum(x, sr=SR):
        # Betrag der FFT, normiert so, dass ein Sinus mit Amplitude A einen Balken der Höhe A ergibt
        n = len(x)
        X = np.abs(np.fft.rfft(x)) * 2 / n
        f = np.fft.rfftfreq(n, 1 / sr)
        return f, X

    return SR, als_wav, spektrum


@app.cell
def _(mo):
    f1 = mo.ui.slider(50, 4000, value=200, step=10, label="Frequenz 1 (Hz)", show_value=True)
    a1 = mo.ui.slider(0.0, 1.0, value=1.0, step=0.05, label="Amplitude 1", show_value=True)
    f2 = mo.ui.slider(50, 4000, value=600, step=10, label="Frequenz 2 (Hz)", show_value=True)
    a2 = mo.ui.slider(0.0, 1.0, value=0.5, step=0.05, label="Amplitude 2", show_value=True)
    f3 = mo.ui.slider(50, 4000, value=1500, step=10, label="Frequenz 3 (Hz)", show_value=True)
    a3 = mo.ui.slider(0.0, 1.0, value=0.25, step=0.05, label="Amplitude 3", show_value=True)
    mo.vstack([mo.hstack([f1, a1]), mo.hstack([f2, a2]), mo.hstack([f3, a3])])
    return a1, a2, a3, f1, f2, f3


@app.cell
def _(SR, a1, a2, a3, als_wav, f1, f2, f3, mo, np, plt, spektrum):
    _t = np.arange(int(0.5 * SR)) / SR
    mischung = (a1.value * np.sin(2 * np.pi * f1.value * _t)
                + a2.value * np.sin(2 * np.pi * f2.value * _t)
                + a3.value * np.sin(2 * np.pi * f3.value * _t))
    _f, _X = spektrum(mischung)

    _fig, _ax = plt.subplots(2, 1, figsize=(10, 5))
    _m = _t < 0.02
    _ax[0].plot(_t[_m] * 1000, mischung[_m], color="k")
    _ax[0].set_title("Zeitbereich: die Summe (erste 20 ms)")
    _ax[0].set_xlabel("Zeit (ms)")
    _ax[1].plot(_f, _X, color="tab:blue")
    _ax[1].set_xlim(0, 4500)
    _ax[1].set_title("Frequenzbereich: die FFT findet die drei Zutaten wieder")
    _ax[1].set_xlabel("Frequenz (Hz)")
    _ax[1].set_ylabel("Amplitude")
    for _a in _ax:
        _a.grid(alpha=0.3)
    plt.tight_layout()
    mo.vstack([_fig, mo.audio(als_wav(mischung))])
    return (mischung,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Wie findet man die Zutaten? Der Vergleich mit Testwellen

    Man vergleicht das Signal nacheinander mit **Testwellen** jeder Frequenz: Signal und Testwelle
    **Wert für Wert multiplizieren und dann mitteln**.

    - **Steckt diese Frequenz im Signal**, schwingen beide im Gleichtakt: Plus mal plus und minus mal
      minus ergeben immer positiv. Der Mittelwert ist gross.
    - **Steckt sie nicht drin**, laufen beide mal gleich, mal gegeneinander. Positive und negative
      Produkte heben sich auf, der Mittelwert ist fast null. Derselbe Effekt wie in Lektion 6: Der
      Mittelwert einer Schwingung ist nahezu null.

    > **Analogie:** Eine Stimmgabel neben dem Klavier fängt nur dann an mitzuschwingen, wenn ihr
    > eigener Ton im Klang vorkommt (Resonanz).

    Weil eine Zutat zeitlich verschoben sein kann (Phase), testet man mit **zwei** Testwellen pro
    Frequenz, Cosinus und Sinus. Darum rechnet die Fourier-Transformation mit komplexen Zahlen. Die
    **diskrete Fourier-Transformation (DFT)** für $N$ Abtastwerte:

    $$X[k] = \sum_{n=0}^{N-1} x[n]\, e^{-i 2\pi k n / N} = \sum_{n=0}^{N-1} x[n]\cos\!\left(\tfrac{2\pi k n}{N}\right) - i \sum_{n=0}^{N-1} x[n]\sin\!\left(\tfrac{2\pi k n}{N}\right)$$

    In Worten: Für jede Testfrequenz $k$ multipliziere das Signal mit einem Cosinus und einem Sinus
    dieser Frequenz und summiere. Der **Betrag** $|X[k]|$ sagt "wie stark", der **Winkel** sagt
    "wie verschoben". Das **Betragsspektrum** (nur die Stärke, ohne Phase) ist das, was man meistens plottet.

    ### Demo B: Eine Testwelle an die Mischung aus Demo A halten
    """)
    return


@app.cell
def _(mo):
    test_f = mo.ui.slider(50, 2000, value=600, step=10, label="Testfrequenz (Hz)", show_value=True)
    test_f
    return (test_f,)


@app.cell
def _(SR, mischung, mo, np, plt, test_f):
    _t = np.arange(len(mischung)) / SR
    _test = np.sin(2 * np.pi * test_f.value * _t)
    _prod = mischung * _test
    _mittel = np.mean(_prod)

    _fig, _ax = plt.subplots(figsize=(10, 2.8))
    _m = _t < 0.02
    _ax.plot(_t[_m] * 1000, mischung[_m], color="0.6", label="Signal")
    _ax.plot(_t[_m] * 1000, _test[_m], color="tab:blue", lw=0.8, label="Testwelle")
    _ax.fill_between(_t[_m] * 1000, _prod[_m], color="tab:red", alpha=0.3, label="Produkt")
    _ax.axhline(_mittel, color="tab:red", ls="--")
    _ax.set_xlabel("Zeit (ms)")
    _ax.legend(fontsize=7, ncol=3)
    _ax.grid(alpha=0.3)
    plt.tight_layout()
    mo.vstack([
        mo.md(f"Mittelwert des Produkts: **{_mittel:.3f}** (mal 2 = geschätzte Amplitude {2 * _mittel:.2f})"),
        _fig,
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. DFT, Frequenzraster und Auflösung

    Bei $N$ Abtastwerten und Abtastrate $f_s$ testet die DFT Frequenzen im Raster

    $$f_k = k \cdot \frac{f_s}{N}, \quad k = 0, 1, \dots, \tfrac{N}{2}$$

    Jeder Rasterpunkt heisst **Frequenzbin**. Die höchste Frequenz ist $f_s/2$, die
    **Nyquist-Frequenz** aus Lektion 3; darüber steht nur die Spiegelung. Nützlich sind also
    $N/2 + 1$ Bins.

    **Frequenzauflösung:**

    $$\Delta f = \frac{f_s}{N} = \frac{1}{T}$$

    In Worten: Abtastrate geteilt durch Anzahl Werte, oder 1 geteilt durch die Dauer $T$ des Stücks
    in Sekunden. 25 ms ergibt 40 Hz, 100 ms ergibt 10 Hz, 1 s ergibt 1 Hz.

    **Warum?** Um zwei Frequenzen zu unterscheiden, die 10 Hz auseinanderliegen, muss man so lange
    zuhören, bis sie sich um eine ganze Schwingung "auseinandergelaufen" sind: 1/10 s.

    > **Analogie:** Zwei Läufer mit fast gleichem Tempo. Erst nach einer langen Strecke sieht man,
    > wer schneller ist.

    - **Zero-Padding** (Nullen anhängen) macht die Kurve glatter, aber die Auflösung **nicht** besser.
      Echte Auflösung gibt es nur durch mehr echte Daten.
    - Daraus folgt ein **Kompromiss**: Lange Stücke geben feine Frequenzauflösung, aber man verliert,
      *wann* etwas passiert. Kurze Stücke zeigen schnelle Änderungen, verwischen aber Frequenzen
      (Thema von Lektion 8 und 9).

    ### Demo C: Zwei nahe Töne trennen
    """)
    return


@app.cell
def _(mo):
    abstand = mo.ui.slider(5, 100, value=20, step=5, label="Abstand der zwei Töne (Hz)", show_value=True)
    dauer = mo.ui.slider(10, 300, value=25, step=5, label="Länge des Analysestücks (ms)", show_value=True)
    mo.hstack([abstand, dauer])
    return abstand, dauer


@app.cell
def _(SR, abstand, dauer, mo, np, plt, spektrum):
    _n = int(dauer.value / 1000 * SR)
    _t = np.arange(_n) / SR
    _x = np.sin(2 * np.pi * 500 * _t) + np.sin(2 * np.pi * (500 + abstand.value) * _t)
    # Nullen anhängen, damit die Kurve glatt aussieht (macht die Auflösung NICHT besser)
    _xp = np.concatenate([_x, np.zeros(SR - _n)])
    _f, _X = spektrum(_xp)
    _X = _X * SR / _n
    _fig, _ax = plt.subplots(figsize=(10, 3))
    _ax.plot(_f, _X, color="tab:green")
    _ax.axvline(500, ls="--", color="gray")
    _ax.axvline(500 + abstand.value, ls="--", color="gray")
    _ax.set_xlim(350, 700)
    _ax.set_xlabel("Frequenz (Hz)")
    _ax.set_title("Gestrichelt: die echten Frequenzen")
    _ax.grid(alpha=0.3)
    plt.tight_layout()
    _aufl = 1000 / dauer.value
    _txt = "getrennt sichtbar" if abstand.value >= 1.0 * _aufl else "verschmelzen zu einem Buckel"
    mo.vstack([
        mo.md(f"Auflösung ungefähr **{_aufl:.0f} Hz**, Abstand {abstand.value} Hz: Die Töne {_txt}."),
        _fig,
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. FFT: warum sie die Welt verändert hat

    Die **FFT** (Fast Fourier Transform) ist **kein anderes Verfahren**, sondern ein schneller
    Rechenweg für die DFT, mit identischem Ergebnis.

    - Direkte DFT: ungefähr $N \cdot N$ Rechenschritte. FFT: ungefähr $N \cdot \log_2 N$.
    - Für $N = 1024$: etwa 1 Million gegen etwa 10 000 Schritte, also rund **100 Mal schneller**. Für
      längere Signale wächst der Vorteil weiter. Am schnellsten bei Zweierpotenzen (512, 1024, 2048).
    - Cooley & Tukey (1965) machten das Verfahren bekannt. Die Grundidee (das Problem immer wieder
      halbieren) hatte schon Gauss um 1805 (Heideman, Johnson & Burrus, 1984).
    - Ohne FFT gäbe es keine Spektrogramme in Echtzeit, kein MP3 und keine heutige Spracherkennung
      in dieser Form.

    ## 5. Was man im Spektrum von Sprache sieht

    - **Vokal (stimmhaft):** viele schmale Linien im gleichen Abstand. **Der Abstand ist F0**
      (Lektion 2). Die Höhe der Linien folgt Buckeln: den **Formanten**. Quelle (Linienabstand) und
      Filter (Buckelform) sieht man gleichzeitig (Fant, 1960). Hebt man F0 an, rücken die Linien
      auseinander, die Buckel bleiben.
    - **Stimmloser Laut (s, sch):** keine Linien, sondern ein breiter, rauschiger Teppich, beim s vor
      allem über 4 kHz (Lektion 5). Die hohe ZCR aus Lektion 6 war die Abkürzung dafür.
    - **Stille:** nur ein niedriger Rauschboden.

    ### Demo D: Ein Stimmton ist eine Summe von Harmonischen
    """)
    return


@app.cell
def _(mo):
    f0 = mo.ui.slider(80, 300, value=120, step=5, label="F0 (Hz)", show_value=True)
    vokal = mo.ui.dropdown({"ohne Filter": None, "a": (730, 1090, 2440), "i": (270, 2290, 3010)},
                           value="a", label="Vokaltrakt-Filter")
    mo.hstack([f0, vokal])
    return f0, vokal


@app.cell
def _(SR, als_wav, f0, lfilter, mo, np, plt, spektrum, vokal):
    _n = int(0.5 * SR)
    _q = np.zeros(_n)
    _q[:: int(SR / f0.value)] = 1.0
    _x = lfilter([1.0], [1.0, -0.97], _q)
    if vokal.value is not None:
        for _fm in vokal.value:
            _r = np.exp(-np.pi * 90 / SR)
            _th = 2 * np.pi * _fm / SR
            _x = lfilter([1 - _r], [1, -2 * _r * np.cos(_th), _r * _r], _x)
    _x = _x - np.mean(_x)
    _f, _X = spektrum(_x)
    _db = 20 * np.log10(_X / _X.max() + 1e-9)

    _fig, _ax = plt.subplots(2, 1, figsize=(10, 5))
    _t = np.arange(_n) / SR
    _m = _t < 0.03
    _ax[0].plot(_t[_m] * 1000, _x[_m], color="k")
    _ax[0].set_title("Wellenform (30 ms)")
    _ax[0].set_xlabel("Zeit (ms)")
    _ax[1].plot(_f, _db, color="tab:red", lw=0.7)
    _ax[1].set_xlim(0, 4000)
    _ax[1].set_ylim(-80, 3)
    _ax[1].set_title(f"Spektrum: Linien im Abstand von F0 = {f0.value} Hz")
    _ax[1].set_xlabel("Frequenz (Hz)")
    _ax[1].set_ylabel("dB (relativ)")
    for _a in _ax:
        _a.grid(alpha=0.3)
    plt.tight_layout()
    mo.vstack([_fig, mo.audio(als_wav(_x))])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Fourier auf langsamen Kurven: Tremor

    Fourier funktioniert für **jede** Zahlenfolge, nicht nur für Audio. Man kann z. B. die RMS-Kurve
    aus Lektion 6 (100 Werte pro Sekunde) oder eine F0-Kurve transformieren. Eine langsame
    Schwankung einer Grösse heisst **Modulation**. Ein Lautstärkezittern von 5 Hz erscheint als
    Spitze bei 5 Hz im Spektrum dieser Kurve (**Modulationsspektrum**).

    Wichtig: Diese 5 Hz sind **keine hörbare Tonhöhe**, sondern eine Schwankungsrate. In einem
    25-ms-Rahmen des Audiosignals sieht man sie nicht: Die Auflösung ist nur 40 Hz, und der Rahmen
    enthält nur ein Achtel einer Tremorschwingung. Im Audiospektrum zeigt sich ein Tremor höchstens
    als schmale Seitenlinien neben den Harmonischen.

    **Klinik, Stimmtremor:** Bei Stimmtremor (z. B. essentieller Tremor, auch bei Parkinson)
    schwanken Lautstärke und F0 rhythmisch. Winholtz & Ramig (1992) stellten ein Messgerät vor, das
    Frequenz und Stärke der Modulation (2,5 bis 25 Hz) aus einem Mikrofonsignal bestimmt. Schoentgen
    (2002) zeigte, dass auch gesunde Stimmen einen schwachen **Mikrotremor** haben (typisch 2,0 bis
    4,7 Hz, 0,4 bis 1,3 %); ein Messwert ist also nur im Vergleich zu dieser normalen Schwankung
    aussagekräftig. Anand et al. (2012) fanden, dass Hörer einen Tremor als schwerer einstufen, wenn
    Rate und vor allem Tiefe steigen. Carbonell et al. (2015) konnten in Simulationen allein aus dem
    Spektrum der Lautstärkehüllkurve unterscheiden, ob der Tremor von Atmung, Stimmlippenschluss oder
    F0 ausgeht. Praktisch: **mehrere Sekunden gehaltener Vokal**, denn bei 4 Hz und 1 s hat man nur
    4 Schwingungen und 1 Hz Auflösung.

    ### Demo E: Die Zitterfrequenz aus der RMS-Kurve
    """)
    return


@app.cell
def _(mo):
    trem_f = mo.ui.slider(0.0, 12.0, value=5.0, step=0.5, label="Tremorfrequenz (Hz)", show_value=True)
    trem_tiefe = mo.ui.slider(0, 50, value=20, step=5, label="Tremortiefe (%)", show_value=True)
    mo.hstack([trem_f, trem_tiefe])
    return trem_f, trem_tiefe


@app.cell
def _(SR, als_wav, lfilter, mo, np, plt, trem_f, trem_tiefe):
    _n = int(3.0 * SR)
    _q = np.zeros(_n)
    _q[:: int(SR / 120)] = 1.0
    _x = lfilter([1.0], [1.0, -0.97], _q)
    for _fm in (730, 1090, 2440):
        _r = np.exp(-np.pi * 90 / SR)
        _th = 2 * np.pi * _fm / SR
        _x = lfilter([1 - _r], [1, -2 * _r * np.cos(_th), _r * _r], _x)
    _t = np.arange(_n) / SR
    _x = _x * (1 + trem_tiefe.value / 100 * np.sin(2 * np.pi * trem_f.value * _t))

    # RMS-Kurve wie in Lektion 6 (25 ms Rahmen, 10 ms Schritt -> 100 Werte pro Sekunde)
    _L, _H = int(0.025 * SR), int(0.010 * SR)
    _rms = np.array([np.sqrt(np.mean((_x[s:s + _L] - np.mean(_x[s:s + _L])) ** 2))
                     for s in range(0, _n - _L, _H)])
    _tr = np.arange(len(_rms)) * 0.01
    _k = _rms - np.mean(_rms)
    _K = np.abs(np.fft.rfft(_k))
    _fk = np.fft.rfftfreq(len(_k), 0.01)
    _spitze = _fk[1:][np.argmax(_K[1:])] if _K[1:].max() > 1e-6 else 0.0

    _fig, _ax = plt.subplots(2, 1, figsize=(10, 5))
    _ax[0].plot(_tr, _rms, color="tab:green")
    _ax[0].set_title("RMS-Kurve über 3 s")
    _ax[0].set_xlabel("Zeit (s)")
    _ax[1].plot(_fk, _K, color="tab:purple")
    _ax[1].set_xlim(0, 20)
    _ax[1].set_title("FFT der RMS-Kurve")
    _ax[1].set_xlabel("Modulationsfrequenz (Hz)")
    for _a in _ax:
        _a.grid(alpha=0.3)
    plt.tight_layout()
    mo.vstack([mo.md(f"Gefundene Zitterfrequenz: **{_spitze:.1f} Hz**"), _fig, mo.audio(als_wav(_x))])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Beobachtungsaufgaben**

    1. Demo A: Amplitude 2 und 3 auf null. Wie sieht das Spektrum eines einzelnen Sinus aus?
    2. Demo B: Halte die Testwelle bei 600 Hz, dann bei 610 und 800 Hz. Was passiert mit dem Mittelwert?
    3. Demo C: Abstand 20 Hz. Ab welcher Länge siehst du zwei Spitzen? Passt das zur Faustregel?
    4. Demo D: F0 von 120 auf 240 Hz. Was passiert mit dem Linienabstand, was mit den Buckeln?
    5. Demo E: 5 Hz, dann 0,5 Hz. Warum ist eine sehr langsame Schwankung in 3 s schwer zu messen?

    ## 7. Wichtige Zahlen und Faustregeln

    | Grösse | Wert |
    |---|---|
    | Frequenzauflösung | ca. $1/T$ = $f_s/N$ |
    | 25 ms / 1 s | ca. 40 Hz / 1 Hz Auflösung |
    | Höchste darstellbare Frequenz | $f_s/2$ |
    | Nützliche Bins bei N Werten | $N/2 + 1$ |
    | Aufwand DFT / FFT | ca. $N^2$ / $N \log_2 N$ (bei 1024 rund 100 Mal schneller) |
    | Linienabstand im Vokalspektrum | F0 |
    | Mikrotremor Gesunde | 2,0 bis 4,7 Hz, 0,4 bis 1,3 % (Schoentgen, 2002) |

    Faustregel: **Frequenzen fein trennen braucht lange Stücke. Schnelle Änderungen sehen braucht kurze.**

    ## 8. Typische Fehler und Missverständnisse

    - **"Die FFT ist etwas anderes als die Fourier-Transformation."** Nein, nur ein schneller Rechenweg für die DFT.
    - **"Im Spektrum geht Information verloren."** Nicht bei der vollen Transformation. Verloren geht etwas erst, wenn man die Phase wegwirft oder über lange Zeit mittelt (dann weiss man nicht mehr, *wann*).
    - **"Mehr Nullen verbessern die Auflösung."** Nein, das interpoliert nur.
    - **"Die höchste Spitze im Vokalspektrum ist F0."** Oft nicht; häufig ist es eine Harmonische nahe F1. F0 ist der *Abstand* der Linien (Lektion 13).
    - **"Ein Spektrum über die ganze Aufnahme reicht."** Für Sprache selten. Darum viele FFTs nacheinander (STFT, Lektion 8).
    - **"Ein 5-Hz-Tremor liegt bei 5 Hz im Audiospektrum."** Nein, im Spektrum der Lautstärke- oder F0-Kurve.
    - **Nyquist vergessen:** Bins über $f_s/2$ sind nur Spiegelung.

    ## 9. Bezug zu anderen Lektionen

    - **Lektion 2:** Linien (Quelle) und Buckel (Filter) im selben Bild. **Lektion 3:** Spektrum endet bei $f_s/2$.
    - **Lektion 8 (STFT)** und **9 (Spektrogramm):** viele kurze FFTs mit Fenster; Breitband gegen Schmalband.
    - **Lektion 11, 12 (Mel, MFCC):** bauen auf dem FFT-Betragsspektrum auf. **Lektion 13 (F0):** F0 als Linienabstand.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 10. Übung: Eine DFT von Hand für eine einzige Frequenz

    Schreibe `dft_bin(x, f, sr)`, die für **eine** Frequenz `f` die Amplitude berechnet:
    Multipliziere `x` mit einem Cosinus und einem Sinus der Frequenz `f`, mittle jeweils, nimm
    den Betrag $\sqrt{c^2 + s^2}$ und multipliziere mit 2. Teste an der Mischung aus Demo A bei
    den drei eingestellten Frequenzen und bei einer Frequenz, die **nicht** drin ist.

    Bonus: Warum braucht es den Cosinus überhaupt, wenn alle drei Zutaten Sinuswellen sind?
    Probiere, was passiert, wenn du die Mischung um eine Viertelperiode verschiebst.
    """)
    return


@app.cell
def _(SR, f1, f2, f3, mischung, mo, np):
    def dft_bin(x, f, sr):
        # DEINE LÖSUNG
        return None

    _tests = [f1.value, f2.value, f3.value, 333]
    _werte = [dft_bin(mischung, _f, SR) for _f in _tests]
    if any(w is None for w in _werte):
        _aus = mo.md("*Noch nicht ausgefüllt.*")
    else:
        _aus = mo.md("\n".join(f"- {_f} Hz: Amplitude **{_w:.3f}**" for _f, _w in zip(_tests, _werte)))
    _ = np
    _aus
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion({
        "Lösung anzeigen": mo.md(r"""
```python
def dft_bin(x, f, sr):
    t = np.arange(len(x)) / sr
    c = np.mean(x * np.cos(2 * np.pi * f * t))
    s = np.mean(x * np.sin(2 * np.pi * f * t))
    return 2 * np.sqrt(c**2 + s**2)
```

Ergebnis: ungefähr 1.0, 0.5 und 0.25 bei den eingestellten Frequenzen, ungefähr 0 bei 333 Hz.

**Bonus:** Wäre eine Zutat ein Cosinus statt ein Sinus (also um eine Viertelperiode verschoben),
ergäbe der Vergleich nur mit dem Sinus genau **null**: Sinus und Cosinus derselben Frequenz sind
"senkrecht" zueinander, ihr Produkt mittelt sich weg. Mit beiden Testwellen und dem Betrag findet
man die Zutat unabhängig von ihrer Phase. Genau das erledigen die komplexen Zahlen in der DFT.
""")
    })
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 11. Verständnisfragen

    Beantworte jede Frage **in eigenen Worten** und kopiere die Antworten danach in den Chat.

    **Frage 1.** Erkläre einem Kollegen ohne Technikhintergrund mit einem eigenen Vergleich aus dem
    Alltag (nicht Smoothie, nicht Klavier), was die Fourier-Transformation mit einem Signal macht.
    Was steht im Spektrum, was steht nicht mehr direkt drin?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_1 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_1, mo.accordion({"Hinweis": mo.md(
        "Suche etwas, das man entweder als Ablauf oder als Zusammensetzung beschreiben kann "
        "(z. B. ein Gericht, ein Orchester, ein Einkauf). Was erfährt man aus der Zutatenliste "
        "allein nicht mehr, etwa über die Reihenfolge?"
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Frage 2.** Warum ergibt das "Vergleichen mit einer Testwelle" (multiplizieren und mitteln)
    einen grossen Wert, wenn diese Frequenz im Signal steckt, und fast null, wenn nicht? Verknüpfe
    deine Erklärung mit dem Mittelwert einer Schwingung aus Lektion 6.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_2 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_2, mo.accordion({"Hinweis": mo.md(
        "Schau in Demo B auf die rote Fläche. Welches Vorzeichen hat das Produkt, wenn beide "
        "Wellen im Gleichtakt laufen? Und wenn sie ständig auseinander- und wieder "
        "zusammenlaufen?"
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Frage 3.** Was würde passieren, wenn du einen Stimmtremor von etwa 5 Hz finden willst, indem
    du einen einzigen 25-ms-Rahmen des Audiosignals mit der FFT analysierst? Warum klappt es
    stattdessen, wenn du die RMS-Kurve über 3 Sekunden transformierst? Nutze dabei die
    Auflösungsregel.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_3 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_3, mo.accordion({"Hinweis": mo.md(
        "Zwei Rechnungen: Welche Auflösung hat ein 25-ms-Stück, und wie viel einer "
        "5-Hz-Schwingung passt hinein? Und: Ist der Tremor eine Frequenz im Schall selbst oder eine "
        "Schwankung einer Grösse über die Zeit?"
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Literatur

    - Anand, S., Shrivastav, R., Wingate, J. M., & Chheda, N. N. (2012). An acoustic-perceptual study of vocal tremor. *Journal of Voice, 26*(6), 811.e1 bis 811.e7. doi:10.1016/j.jvoice.2012.02.007
    - Carbonell, K. M., Lester, R. A., Story, B. H., & Lotto, A. J. (2015). Discriminating simulated vocal tremor source using amplitude modulation spectra. *Journal of Voice, 29*(2), 140 bis 147. doi:10.1016/j.jvoice.2014.07.020
    - Cooley, J. W., & Tukey, J. W. (1965). An algorithm for the machine calculation of complex Fourier series. *Mathematics of Computation, 19*(90), 297 bis 301.
    - Fant, G. (1960). *Acoustic Theory of Speech Production.* Mouton.
    - Fourier, J. (1822). *Théorie analytique de la chaleur.* Firmin Didot, Paris.
    - Heideman, M. T., Johnson, D. H., & Burrus, C. S. (1984). Gauss and the history of the fast Fourier transform. *IEEE ASSP Magazine, 1*(4), 14 bis 21.
    - Helmholtz, H. von (1863). *Die Lehre von den Tonempfindungen als physiologische Grundlage für die Theorie der Musik.* Vieweg, Braunschweig.
    - Rabiner, L. R., & Schafer, R. W. (2010). *Theory and Applications of Digital Speech Processing.* Pearson.
    - Schoentgen, J. (2002). Modulation frequency and modulation level owing to vocal microtremor. *Journal of the Acoustical Society of America, 112*(2), 690 bis 700. doi:10.1121/1.1492820
    - Winholtz, W. S., & Ramig, L. O. (1992). Vocal tremor analysis with the Vocal Demodulator. *Journal of Speech and Hearing Research, 35*(3), 562 bis 573. doi:10.1044/jshr.3503.562
    """)
    return


if __name__ == "__main__":
    app.run()
