# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "numpy",
#     "scipy",
#     "matplotlib",
#     "librosa",
# ]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import io
    import mimetypes
    import warnings

    import librosa
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.fft import dct, idct
    from scipy.io import wavfile
    from scipy.signal import butter, lfilter, sosfiltfilt

    # Chrome kennt den WAV-Namen von Python 3.14 nicht. Ohne diese Zeile bleiben die Töne stumm.
    mimetypes.add_type("audio/wav", ".wav")

    return butter, dct, idct, io, lfilter, librosa, mo, np, plt, sosfiltfilt, warnings, wavfile


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lektion 12: Cepstrum und MFCC

    *Modul 2: Signalverarbeitung (Abschluss)*

    **Rückblick:** In Lektion 11 haben wir das Spektrum jedes Rahmens mit einer **Mel-Filterbank**
    zusammengefasst: unten schmale, oben breite Dreiecksfilter, danach der Logarithmus. Heraus kam das
    **Log-Mel-Spektrum**, und am Ende stand der Satz: "Der Logarithmus macht aus Quelle **mal** Filter
    Quelle **plus** Filter." Heute nutzen wir genau diesen Satz, um Quelle und Filter wieder
    auseinanderzunehmen. Das Werkzeug heisst **Cepstrum**, und seine berühmteste Anwendung sind die
    **MFCC** (Mel-Frequency Cepstral Coefficients).

    ## Lernziele

    Nach dieser Lektion kannst du

    1. in eigenen Worten erklären, warum Quelle und Filter im Spektrum **multipliziert** werden und warum
       der Logarithmus daraus eine **Summe** macht,
    2. das **Cepstrum** als "Spektrum des Spektrums" beschreiben und die Begriffe **Quefrenz** und
       **Lifter** erklären,
    3. im Cepstrum die Grundfrequenz als Gipfel bei $1/F_0$ finden und verstehen, was die
       **Cepstral Peak Prominence (CPP)** klinisch misst,
    4. die Schritte vom Signal zu den **MFCC** aufzählen und begründen, warum man meist nur 12 bis 13
       Koeffizienten behält,
    5. **Delta-Merkmale** und **Cepstral Mean Normalization (CMN)** erklären und abschätzen, was CMN
       gegen Mikrofonunterschiede hilft und was sie dabei auch wegnimmt.
    """)
    return


@app.cell
def _(io, lfilter, np, wavfile):
    SR = 16000

    # Formanten nach Peterson & Barney (1952), Männerstimme
    FORMANTEN = {
        "a": (730, 1090, 2440, 3400),
        "i": (270, 2290, 3010, 3600),
        "u": (300, 870, 2240, 3300),
    }

    def als_wav(x, sr=SR):
        puffer = io.BytesIO()
        x = x / max(np.max(np.abs(x)), 1e-9) * 0.8
        wavfile.write(puffer, sr, (x * 32767).astype(np.int16))
        return puffer.getvalue()

    def resonanz(x, fm, bw=90, sr=SR):
        r = np.exp(-np.pi * bw / sr)
        th = 2 * np.pi * fm / sr
        return lfilter([1 - r], [1, -2 * r * np.cos(th), r * r], x)

    def quelle(dauer, f0_start, f0_ende, hauch=0.0, seed=0, sr=SR):
        # Stimmlippen: Summe aller Harmonischen k * F0 mit Amplitude 1/k
        # (fällt um etwa 6 dB pro Oktave, Lektion 10), plus Hauchrauschen (Lektion 2 und 5)
        n = int(dauer * sr)
        f0 = np.linspace(f0_start, f0_ende, n)
        phase = np.cumsum(f0 / sr)
        q = np.zeros(n)
        for k in range(1, int((sr / 2) / max(f0_start, f0_ende)) + 1):
            q += np.cos(2 * np.pi * k * phase) / k
        q = q / np.std(q)
        return q + hauch * np.random.default_rng(seed).standard_normal(n)

    def vokaltrakt(x, formanten):
        for fm in formanten:
            x = resonanz(x, fm)
        return x

    def vokal(dauer, f0_start, f0_ende, formanten, hauch=0.0, seed=0, sr=SR):
        n = int(dauer * sr)
        x = vokaltrakt(quelle(dauer, f0_start, f0_ende, hauch, seed, sr), formanten)
        x = x / np.max(np.abs(x))
        rampe = np.minimum(1, np.minimum(np.arange(n), n - np.arange(n)) / (0.01 * sr))
        return x * rampe

    def rauschen(dauer, tief, hoch, pegel, seed=0, sr=SR):
        # stimmloser Laut: Quelle ist Rauschen (Lektion 5)
        rng = np.random.default_rng(seed)
        n = int(dauer * sr)
        X = np.fft.rfft(rng.standard_normal(n))
        f = np.fft.rfftfreq(n, 1 / sr)
        X[(f < tief) | (f > hoch)] = 0
        x = np.fft.irfft(X, n)
        x = pegel * x / np.max(np.abs(x))
        rampe = np.minimum(1, np.minimum(np.arange(n), n - np.arange(n)) / (0.01 * sr))
        return x * rampe

    # Künstliche Aufnahme wie in Lektion 10 und 11: a, dann s, dann i
    # plus ein sehr leises Grundrauschen (etwa minus 80 dB), wie bei jedem echten Mikrofon
    stimme = np.concatenate([
        vokal(0.6, 110, 120, FORMANTEN["a"]),
        rauschen(0.25, 4000, 7800, 0.35, seed=1),
        vokal(0.5, 120, 100, FORMANTEN["i"]),
    ])
    stimme = stimme + 1e-4 * np.random.default_rng(7).standard_normal(len(stimme))
    return FORMANTEN, SR, als_wav, quelle, stimme, vokal, vokaltrakt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Das Problem: Quelle und Filter sind ineinander verschränkt

    Aus Lektion 2 kennst du das **Quelle-Filter-Modell** (Fant, 1960): Die Stimmlippen erzeugen einen
    Klang mit vielen Harmonischen im Abstand $F_0$ (die **Quelle**), und der Vokaltrakt formt daraus mit
    seinen Resonanzen, den **Formanten**, einen bestimmten Vokal (der **Filter**).

    > **Alltagsbeispiel:** Du erkennst den Vokal a, egal ob ein Kind ihn hoch oder ein Mann ihn tief
    > singt. Und du erkennst die Stimme deiner Mutter am Telefon, egal welchen Vokal sie gerade spricht.
    > Dein Gehirn trennt also mühelos "was wird gesagt" (Filter) von "wie hoch klingt es" (Quelle).
    > Ein Computer muss das erst lernen.

    Im Spektrum eines Rahmens sind beide **multipliziert**: Jede Harmonische der Quelle wird mit der
    Verstärkung des Vokaltrakts an genau dieser Frequenz malgenommen:

    $$|X(f)| = |Q(f)| \cdot |H(f)|$$

    **In Worten:** Das Spektrum, das wir messen ($X$), ist das Spektrum der Quelle ($Q$, die
    Harmonischen) mal dem Frequenzgang des Vokaltrakts ($H$, die Formantbuckel). Ein Produkt lässt sich
    schlecht trennen: Wenn ich dir sage "das Produkt ist 24", weisst du nicht, ob es 4 mal 6 oder
    3 mal 8 war.

    **Der Trick ist der Logarithmus** (Lektion 4, Dezibel). Er verwandelt Malnehmen in Zusammenzählen:

    $$\log|X(f)| = \log|Q(f)| + \log|H(f)|$$

    **In Worten:** Im logarithmischen Spektrum (also in dB) **liegen Quelle und Filter übereinander wie
    zwei Schichten**, die einfach addiert werden. Und eine Summe kann man trennen, wenn sich die beiden
    Teile in einer Eigenschaft deutlich unterscheiden.

    > **Analogie: Wellblechdach auf einem Hügel.** Stell dir eine hügelige Landschaft vor, über die ein
    > Wellblech gelegt wurde. Die **Hügel** (langsam, wenige Buckel) sind der Vokaltrakt mit seinen
    > Formanten. Die **Wellen des Blechs** (schnell, regelmässig, viele kleine Rillen) sind die
    > Harmonischen der Stimmlippen. Wer nur die Hügelform will, schaut mit zusammengekniffenen Augen
    > hin und sieht die Rillen nicht mehr. Wer nur den Rillenabstand will, achtet auf das schnelle
    > regelmässige Muster und ignoriert die Hügel.

    Genau dieser Unterschied ist der Schlüssel: **Der Filter ändert sich langsam über die Frequenzachse,
    die Quelle wellt sich schnell und regelmässig.**

    ### Demo A: Die Summe im log-Spektrum sehen

    Wir erzeugen einen Vokal, betrachten aber auch Quelle und Vokaltrakt **einzeln** (das geht nur bei
    einem künstlichen Signal; bei einer echten Aufnahme haben wir nur die Summe). Verändere $F_0$ und den
    Vokal und beobachte: $F_0$ verändert nur das Wellblech, der Vokal nur die Hügel.
    """)
    return


@app.cell
def _(FORMANTEN, mo):
    f0_a = mo.ui.slider(80, 300, value=120, step=5, label="Grundfrequenz F0 (Hz)", show_value=True)
    vokal_a = mo.ui.dropdown(list(FORMANTEN), value="a", label="Vokal")
    mo.hstack([f0_a, vokal_a])
    return f0_a, vokal_a


@app.cell
def _(FORMANTEN, SR, als_wav, f0_a, mo, np, plt, quelle, vokal_a, vokaltrakt):
    _N = 1024  # 64 ms, damit die Harmonischen sauber getrennt sind (Lektion 8 und 9)
    _q = quelle(0.5, f0_a.value, f0_a.value)
    _x = vokaltrakt(_q, FORMANTEN[vokal_a.value])
    _imp = np.zeros(_N)
    _imp[0] = 1.0
    _h = vokaltrakt(_imp, FORMANTEN[vokal_a.value])
    _w = np.hanning(_N)
    _start = 3000
    _f = np.fft.rfftfreq(_N, 1 / SR)
    _Q = 20 * np.log10(np.abs(np.fft.rfft(_q[_start:_start + _N] * _w)) + 1e-9)
    _H = 20 * np.log10(np.abs(np.fft.rfft(_h)) + 1e-9)
    _X = 20 * np.log10(np.abs(np.fft.rfft(_x[_start:_start + _N] * _w)) + 1e-9)

    _fig, _ax = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True)
    _ax[0].plot(_f, _Q, color="tab:orange", lw=1)
    _ax[0].set_title(f"Quelle allein: Harmonische im Abstand F0 = {f0_a.value} Hz (das Wellblech)")
    _ax[1].plot(_f, _H, color="tab:blue", lw=2)
    _ax[1].set_title(f"Vokaltrakt allein: Formanten des {vokal_a.value} (die Hügel)")
    _ax[2].plot(_f, _X, color="black", lw=1, label="gemessenes log-Spektrum des Vokals")
    _summe = _Q + _H
    _ax[2].plot(_f, _summe - np.median(_summe - _X), color="tab:red", lw=1, ls="--", alpha=0.8,
                label="Quelle (dB) + Filter (dB)")
    _ax[2].set_title("Vokal: im log-Spektrum ist er die SUMME aus beiden")
    _ax[2].legend(fontsize=8, loc="upper right")
    for _a in _ax:
        _a.set_ylabel("dB")
    _ax[2].set_xlabel("Frequenz (Hz)")
    _ax[2].set_xlim(0, 5000)
    plt.tight_layout()
    mo.vstack([_fig, mo.audio(als_wav(_x))])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Was du sehen solltest:** Die rote gestrichelte Kurve (Quelle plus Filter in dB) liegt fast genau auf
    der schwarzen (gemessenes Spektrum). Erhöhe $F0$: Die Rillen werden breiter, die Hügel bleiben, wo sie
    sind. Wechsle den Vokal: Die Hügel wandern, die Rillen bleiben gleich.

    ## 2. Das Cepstrum: das Spektrum des Spektrums

    Wie trennt man eine schnelle Welle von einer langsamen? Mit dem Werkzeug aus Lektion 7: der
    **Fourier-Transformation**. Sie zerlegt jede Kurve in langsame und schnelle Anteile. Der kühne
    Gedanke ist, sie **auf das log-Spektrum selbst** anzuwenden, so als wäre das Spektrum ein Signal.

    $$c(\tau) = \mathcal{F}^{-1}\big\{\log|X(f)|\big\}$$

    **In Worten:** Nimm das logarithmische Betragsspektrum eines Rahmens, behandle es wie eine Kurve und
    zerlege es noch einmal mit einer (inversen) Fourier-Transformation. Das Ergebnis $c(\tau)$ heisst
    **Cepstrum**. Es sagt: Wie viel "langsames Wellen" und wie viel "schnelles Wellen" steckt in der
    Spektrumkurve?

    Die Namen stammen von Bogert, Healy und Tukey (1963), die damit Echos in Erdbebensignalen suchten.
    Sie haben die Anfangsbuchstaben vertauscht, um zu zeigen, dass man "im Spektrum" arbeitet:

    | normal | im Cepstrum | Bedeutung |
    |---|---|---|
    | **Spec**trum | **Ceps**trum | Spektrum des log-Spektrums |
    | **Fre**quency | **Que**frency (Quefrenz) | Achse des Cepstrums, gemessen in **Sekunden** bzw. ms |
    | **Fil**ter | **Lif**ter | Filter, der im Cepstrum Bereiche behält oder löscht |
    | **Har**monic | **Rah**monic | Gipfel bei Vielfachen der Grundperiode |

    **Warum hat die Quefrenz die Einheit Zeit?** Die Harmonischen wiederholen sich im Spektrum alle $F_0$
    Hertz. Eine Welle, die sich alle $F_0$ Hertz wiederholt, hat auf der Quefrenzachse ihren Gipfel bei

    $$\tau_0 = \frac{1}{F_0}$$

    **In Worten:** Der Gipfel liegt genau bei der **Periodendauer** der Stimme. Eine Männerstimme mit
    100 Hz erzeugt einen Gipfel bei 10 ms, eine Frauenstimme mit 200 Hz bei 5 ms. Die Formantbuckel
    dagegen sind langsam und landen ganz links, bei kleinen Quefrenzen unter etwa 2 bis 3 ms.

    | Stimme | $F_0$ | Gipfel im Cepstrum |
    |---|---|---|
    | tiefe Männerstimme | 100 Hz | 10 ms |
    | Frauenstimme | 200 Hz | 5 ms |
    | Kinderstimme | 300 Hz | 3,3 ms (schon nahe am Formantbereich!) |

    ### Liftern: Hügel und Wellblech trennen

    Jetzt kommt die eigentliche Trennung. Wir setzen im Cepstrum alles **ab einer Grenzquefrenz** auf null
    (ein "Tiefpass-Lifter") und transformieren zurück. Übrig bleibt die **glatte Hüllkurve**, also die
    Formanten ohne Harmonische. Was wir weggeschnitten haben, ist die **Feinstruktur**, also die Quelle.
    Das ist die zusammengekniffenen Augen aus der Analogie. Oppenheim und Schafer (2004) beschreiben diese
    Idee als **homomorphe Signalverarbeitung**: erst mit dem Logarithmus aus einem Produkt eine Summe
    machen, dann mit einem gewöhnlichen linearen Werkzeug trennen.

    ### Demo B: Cepstrum und Lifter

    Oben: das Cepstrum eines Vokals. Der orange Streifen ist der Bereich, den der Lifter behält. Die rote
    Linie markiert, wo der Gipfel laut Theorie liegen sollte ($1/F_0$), das rote Kreuz, wo er tatsächlich
    gefunden wurde. Unten: das log-Spektrum (grau) und die geliftertete Hüllkurve (blau). Mit dem Regler
    **Hauch** mischst du Rauschen in die Quelle, wie bei einer behauchten Stimme.
    """)
    return


@app.cell
def _(FORMANTEN, mo):
    f0_b = mo.ui.slider(80, 350, value=110, step=5, label="Grundfrequenz F0 (Hz)", show_value=True)
    hauch_b = mo.ui.slider(0.0, 1.0, value=0.0, step=0.05, label="Hauch (Rauschanteil der Quelle)", show_value=True)
    lifter_b = mo.ui.slider(1.0, 12.0, value=2.5, step=0.5, label="Lifter-Grenze (ms)", show_value=True)
    vokal_b = mo.ui.dropdown(list(FORMANTEN), value="a", label="Vokal")
    mo.vstack([mo.hstack([f0_b, hauch_b]), mo.hstack([lifter_b, vokal_b])])
    return f0_b, hauch_b, lifter_b, vokal_b


@app.cell
def _(SR, np):
    N_CEP = 1024  # 64 ms Rahmen: mehrere Perioden auch bei tiefen Stimmen (Lektion 8)

    def cepstrum_analyse(x, start=4000, n=N_CEP, sr=SR, q_min_ms=2.5, q_max_ms=20.0):
        """Reelles Cepstrum eines Rahmens, F0-Schätzung und eine CPP-ähnliche Gipfelhöhe."""
        rahmen = x[start:start + n] * np.hanning(n)
        S_db = 20 * np.log10(np.abs(np.fft.rfft(rahmen)) + 1e-9)
        c = np.fft.irfft(S_db, n)               # Cepstrum (Einheit: dB)
        q_ms = np.arange(n) / sr * 1000          # Quefrenzachse in ms
        such = (q_ms >= q_min_ms) & (q_ms <= q_max_ms)
        k = int(np.argmax(np.where(such, c, -np.inf)))
        trend = (q_ms >= 1.0) & (q_ms <= q_max_ms)
        a, b = np.polyfit(q_ms[trend], c[trend], 1)
        cpp = c[k] - (a * q_ms[k] + b)          # Gipfel über der Trendlinie
        return dict(S_db=S_db, c=c, q_ms=q_ms, k=k, f0=1000 / q_ms[k], cpp=cpp, trend=(a, b))

    def liftern(c, grenze_ms, sr=SR):
        """Tiefpass-Lifter: nur Quefrenzen unter der Grenze behalten, zurück ins log-Spektrum."""
        n = len(c)
        L = max(1, int(round(grenze_ms / 1000 * sr)))
        c_l = np.zeros_like(c)
        c_l[:L] = c[:L]
        c_l[n - L + 1:] = c[n - L + 1:]           # das Cepstrum ist symmetrisch
        return np.fft.rfft(c_l).real

    return N_CEP, cepstrum_analyse, liftern


@app.cell
def _(
    FORMANTEN,
    N_CEP,
    SR,
    als_wav,
    cepstrum_analyse,
    f0_b,
    hauch_b,
    lifter_b,
    liftern,
    mo,
    np,
    plt,
    vokal,
    vokal_b,
):
    _x = vokal(0.5, f0_b.value, f0_b.value, FORMANTEN[vokal_b.value], hauch=hauch_b.value, seed=3)
    _r = cepstrum_analyse(_x)
    _env = liftern(_r["c"], lifter_b.value)
    _f = np.fft.rfftfreq(N_CEP, 1 / SR)

    _fig, _ax = plt.subplots(3, 1, figsize=(11, 9))
    _zeig = _r["q_ms"] <= 20
    _ax[0].plot(_r["q_ms"][_zeig], _r["c"][_zeig], color="black", lw=1)
    _ax[0].axvspan(0, lifter_b.value, color="tab:orange", alpha=0.25, label="vom Lifter behalten (Hüllkurve)")
    _ax[0].axvline(1000 / f0_b.value, color="tab:red", ls="--", lw=1, label=f"Theorie 1/F0 = {1000 / f0_b.value:.2f} ms")
    _ax[0].plot(_r["q_ms"][_r["k"]], _r["c"][_r["k"]], "x", color="tab:red", ms=10, mew=2, label="gefundener Gipfel")
    _a, _b = _r["trend"]
    _qq = np.linspace(1, 20, 50)
    _ax[0].plot(_qq, _a * _qq + _b, color="tab:green", lw=1, label="Trendlinie (für CPP)")
    _ax[0].set_ylim(np.percentile(_r["c"][_zeig], 1) - 0.5, max(_r["c"][_r["k"]] + 1, 3))
    _ax[0].set_xlabel("Quefrenz (ms)")
    _ax[0].set_ylabel("Cepstrum (dB)")
    _ax[0].set_title("Cepstrum: links die Formanten (langsam), bei 1/F0 der Gipfel der Harmonischen (schnell)")
    _ax[0].legend(fontsize=8, loc="upper right")

    _ax[1].plot(_f, _r["S_db"], color="gray", lw=1, label="log-Spektrum (Quelle + Filter)")
    _ax[1].plot(_f, _env, color="tab:blue", lw=2.5, label=f"gelifterte Hüllkurve (Quefrenz < {lifter_b.value} ms)")
    _ax[1].set_xlim(0, 5000)
    _ax[1].set_ylabel("dB")
    _ax[1].set_title("Zurück im Spektrum: die Hügel (Formanten)")
    _ax[1].legend(fontsize=8, loc="upper right")

    _ax[2].plot(_f, _r["S_db"] - _env, color="tab:orange", lw=1)
    _ax[2].set_xlim(0, 5000)
    _ax[2].set_xlabel("Frequenz (Hz)")
    _ax[2].set_ylabel("dB")
    _ax[2].set_title("Rest = Feinstruktur: das Wellblech (Harmonische der Quelle)")
    plt.tight_layout()

    _warn = ""
    if lifter_b.value >= 1000 / f0_b.value:
        _warn = ("  \n**Achtung:** Die Lifter-Grenze liegt hinter dem F0-Gipfel. Die Hüllkurve enthält jetzt "
                 "Harmonische, Quelle und Filter sind nicht mehr getrennt (Kurve wird wellig).")
    mo.vstack([
        _fig,
        mo.md(
            f"Geschätzte F0 aus dem Gipfel: **{_r['f0']:.1f} Hz** (eingestellt: {f0_b.value} Hz). "
            f"Höhe des Gipfels über der Trendlinie: **{_r['cpp']:.2f} dB**." + _warn
        ),
        mo.audio(als_wav(_x)),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Was du sehen solltest:**

    - Bei $F_0 = 110$ Hz liegt der Gipfel bei etwa 9,1 ms. Schiebe $F_0$ hoch: Der Gipfel wandert nach
      links. Ab etwa 300 Hz kommt er dem Formantbereich gefährlich nahe.
    - Stelle die Lifter-Grenze über $1/F_0$ (zum Beispiel 10 ms bei 110 Hz): Die blaue Hüllkurve beginnt
      zu wellen, weil sie Harmonische mitnimmt. Eine gute Grenze liegt **zwischen** den Formanten und dem
      F0-Gipfel, für Erwachsene etwa bei 2 bis 3 ms.
    - Drehe den **Hauch** hoch: Schon bei 0,3 schrumpft der Gipfel auf einen Bruchteil, und ab etwa 0,5
      geht er in den Zufallsschwankungen unter. Dann springt die F0-Schätzung oft auf die Hälfte oder auf
      einen zufälligen Wert (probiere $F_0 = 200$ Hz). Die Hüllkurve (Formanten) bleibt aber erstaunlich
      stabil. Den Vokal erkennt man also noch, die Tonhöhe immer schlechter.

    ## 3. Klinische Anwendung: F0 aus dem Cepstrum und die CPP

    **F0-Messung.** Noll (1967) hat als einer der Ersten den Cepstrum-Gipfel zur Bestimmung der
    Grundfrequenz benutzt: Suche im Bereich, in dem menschliche Stimmen liegen (etwa 2,5 bis 20 ms, also
    50 bis 400 Hz), den höchsten Gipfel; seine Lage ist $1/F_0$. In Lektion 13 lernst du robustere
    Verfahren (Autokorrelation, YIN), aber das Prinzip "Periodizität sucht man als Wiederholung" bleibt.

    **Cepstral Peak Prominence (CPP).** Hillenbrand, Cleveland und Erickson (1994) haben gefragt: Wie
    **deutlich** ragt der Gipfel heraus? Dazu legt man eine Trendlinie (Regressionsgerade) durch das
    Cepstrum und misst, wie viele dB der Gipfel darüber liegt (die grüne Linie in Demo B).

    $$\text{CPP} = c(\tau_{Gipfel}) - \big(a \cdot \tau_{Gipfel} + b\big)$$

    **In Worten:** Höhe des Gipfels minus Höhe der Trendlinie an derselben Stelle. Eine klare, regelmässige
    Stimme hat ein sauberes Wellblech im Spektrum, also einen hohen, spitzen Gipfel und eine **hohe CPP**.
    Eine behauchte oder raue Stimme hat Rauschen zwischen den Harmonischen, das Wellblech wird unregelmässig,
    der Gipfel flach, die **CPP sinkt**.

    - In ihrer Studie erklärten Periodizitätsmasse wie diese etwa 80 Prozent der Unterschiede in der
      gehörten Behauchtheit (Hillenbrand et al., 1994).
    - Grosser Vorteil gegenüber Jitter und Shimmer (Lektion 15): Die CPP braucht **keine** vorherige
      F0-Bestimmung Periode für Periode und funktioniert auch in **fortlaufender Sprache** und bei stark
      gestörten Stimmen, bei denen die F0-Messung versagt (Murton, Hillman & Mehta, 2020).
    - Murton et al. (2020) fanden mit Praat Grenzwerte von etwa **14,5 dB** für ein gehaltenes a und
      **9,3 dB** für einen vorgelesenen Text; Werte darunter sprachen für eine Stimmstörung (bis 94,5
      Prozent korrekt). Die amerikanische Fachgesellschaft ASHA empfiehlt die CPP als allgemeines
      Dysphonie-Mass (Patel et al., 2018).
    - **Aber:** Die Zahlen hängen stark von Programm, Einstellungen, Aufnahme, Geschlecht und Sprechaufgabe
      ab. Eine Übersicht über 122 Studien kommt zum Schluss, dass verlässliche Normwerte erst mit
      standardisierten Protokollen möglich sind (Yanushevskaya & Kenny, 2025). Die Zahlen in unserer Demo
      sind deshalb **nicht** mit Praat-Werten vergleichbar.

    ### Demo C: Wie die CPP mit dem Hauch fällt

    Diese Demo nutzt die Regler aus Demo B ($F_0$, Vokal). Für 21 Hauch-Stufen wird die Gipfelhöhe
    berechnet. Der rote Punkt ist deine aktuelle Einstellung.
    """)
    return


@app.cell
def _(FORMANTEN, cepstrum_analyse, f0_b, hauch_b, mo, np, plt, vokal, vokal_b):
    _stufen = np.round(np.arange(0, 1.0001, 0.05), 2)
    _cpp, _f0 = [], []
    for _h in _stufen:
        _vals_c, _vals_f = [], []
        for _seed in range(3):  # drei Zufallsdurchläufe mitteln
            _r = cepstrum_analyse(vokal(0.5, f0_b.value, f0_b.value, FORMANTEN[vokal_b.value], hauch=_h, seed=_seed))
            _vals_c.append(_r["cpp"])
            _vals_f.append(_r["f0"])
        _cpp.append(np.mean(_vals_c))
        _f0.append(np.median(_vals_f))
    _cpp, _f0 = np.array(_cpp), np.array(_f0)
    _i = int(np.argmin(np.abs(_stufen - hauch_b.value)))

    _fig, _ax = plt.subplots(1, 2, figsize=(11, 3.8))
    _ax[0].plot(_stufen, _cpp, "o-", color="tab:green")
    _ax[0].plot(_stufen[_i], _cpp[_i], "o", color="tab:red", ms=10)
    _ax[0].set_xlabel("Hauch")
    _ax[0].set_ylabel("Gipfelhöhe über Trendlinie (dB)")
    _ax[0].set_title("CPP-ähnliches Mass sinkt mit dem Rauschanteil")
    _ax[1].plot(_stufen, _f0, "o-", color="tab:purple")
    _ax[1].axhline(f0_b.value, color="gray", ls="--", label="wahre F0")
    _ax[1].plot(_stufen[_i], _f0[_i], "o", color="tab:red", ms=10)
    _ax[1].set_xlabel("Hauch")
    _ax[1].set_ylabel("geschätzte F0 (Hz, Median)")
    _ax[1].set_title("F0 aus dem Cepstrum: stimmt, bis der Gipfel verschwindet")
    _ax[1].legend(fontsize=8)
    plt.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Von Log-Mel zu MFCC

    Die MFCC verbinden alles aus Lektion 7 bis 11 mit der Cepstrum-Idee. Davis und Mermelstein (1980)
    zeigten in einem Vergleich für die Worterkennung, dass diese Merkmale andere damals übliche
    Darstellungen (zum Beispiel Koeffizienten aus der linearen Prädiktion, Lektion 14) übertrafen. Seitdem
    sind sie für Jahrzehnte **das** Standardmerkmal der Sprachverarbeitung geworden.

    **Die Kette, Schritt für Schritt:**

    1. **Pre-Emphasis** 0,97 (Lektion 10)
    2. **Rahmen** von 25 ms, Schritt 10 ms, **Hann-Fenster** (Lektion 8)
    3. **FFT**, Leistungsspektrum $|X(k)|^2$ (Lektion 7)
    4. **Mel-Filterbank** mit $M$ Dreiecken, typisch 20 bis 40 (Lektion 11)
    5. **Logarithmus** der Bandenergien (Lektion 4 und 11): ab jetzt ist Quelle plus Filter eine Summe
    6. **Diskrete Kosinustransformation (DCT)**: das "Cepstrum" der Mel-Bänder
    7. nur die ersten **12 bis 13 Koeffizienten** behalten

    Schritt 6 ist neu. Statt der Fourier-Transformation nimmt man die DCT (Ahmed, Natarajan & Rao, 1974):

    $$c_n = \sqrt{\tfrac{2}{M}} \sum_{m=1}^{M} \log E_m \cdot \cos\!\left(\frac{\pi\, n\,(m - \tfrac{1}{2})}{M}\right)$$

    (für $n = 0$ steht statt $\sqrt{2/M}$ der Faktor $\sqrt{1/M}$; das ist die "orthonormierte" DCT, wie
    sie scipy und librosa verwenden.)

    **In Worten:** Wir vergleichen das Log-Mel-Profil eines Rahmens (die $M$ Zahlen von tief bis hoch) mit
    einer Reihe von **Kosinus-Schablonen**: Schablone 0 ist flach, Schablone 1 macht eine halbe Welle (links
    hoch, rechts tief), Schablone 2 eine ganze Welle, und so weiter, immer welliger. $c_n$ sagt, wie gut das
    Profil zur Schablone $n$ passt. Das ist dieselbe Idee wie "Testwelle multiplizieren und mitteln" aus
    Lektion 7, nur mit Kosinuswellen über die Mel-Bänder.

    **Was die ersten Koeffizienten bedeuten:**

    | Koeffizient | Schablone | Bedeutung im Spektrum |
    |---|---|---|
    | $c_0$ | flach | Gesamtlautstärke des Rahmens (in dB, abhängig vom Mikrofonabstand!) |
    | $c_1$ | halbe Welle | **Neigung**: positiv = mehr Energie unten als oben (Vokal), negativ = mehr oben (s) |
    | $c_2$ | ganze Welle | Krümmung: Energie in der Mitte gegenüber den Rändern |
    | $c_3$ bis $c_{12}$ | immer welliger | immer feinere Hügel, also die Lage der Formanten |
    | ab etwa $c_{13}$ | sehr wellig | feine Rillen: Reste der Harmonischen und Zufallsschwankungen |

    **Warum nur 12 bis 13?** Wie beim Lifter in Demo B: Die ersten Koeffizienten beschreiben die **Hüllkurve**
    (Filter, also Vokaltrakt), die hohen Koeffizienten die **Feinstruktur** (Quelle und Rauschen). Wer
    erkennen will, **was** gesagt wird, braucht nur die Hüllkurve. Das Abschneiden ist ein Lifter.

    **Warum DCT und nicht wieder FFT?** Drei praktische Gründe: Das Ergebnis ist **reell** (keine komplexen
    Zahlen), die DCT packt die Information in **wenige** Koeffizienten, und die Koeffizienten sind weit
    weniger miteinander **korreliert** als die benachbarten Mel-Bänder. Das war für die statistischen Modelle
    der 1980er bis 2000er Jahre (Gauss-Mischmodelle mit diagonaler Kovarianz) sehr wichtig.

    ### Demo D: Wie viele Koeffizienten braucht die Hüllkurve?

    Oben links: das Log-Mel-Profil eines Rahmens (Punkte) und die Rekonstruktion nur aus den ersten $K$
    Koeffizienten (Linie). Oben rechts: die ersten Kosinus-Schablonen. Unten: die MFCC der ganzen Aufnahme
    (a, s, i) und die Koeffizienten des gewählten Rahmens.
    """)
    return


@app.cell
def _(mo):
    k_d = mo.ui.slider(1, 26, value=13, step=1, label="behaltene Koeffizienten K", show_value=True)
    zeit_d = mo.ui.slider(0.05, 1.30, value=0.30, step=0.01, label="Zeitpunkt des Rahmens (s)", show_value=True)
    mo.hstack([k_d, zeit_d])
    return k_d, zeit_d


@app.cell
def _(SR, dct, lfilter, librosa, np, warnings):
    N_FFT, WIN, HOP, N_MELS = 512, 400, 160, 26

    def log_mel(x, sr=SR, n_mels=N_MELS, pre=0.97):
        """Pre-Emphasis, STFT (25 ms / 10 ms, Hann), Mel-Filterbank (HTK), dB."""
        if pre:
            x = lfilter([1.0, -pre], [1.0], x)
        S = np.abs(librosa.stft(x, n_fft=N_FFT, hop_length=HOP, win_length=WIN, window="hann")) ** 2
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fb = librosa.filters.mel(sr=sr, n_fft=N_FFT, n_mels=n_mels, fmin=0, fmax=sr / 2, htk=True, norm=None)
        return 10 * np.log10(fb @ S + 1e-10)

    def mfcc(x, n_mfcc=13, **kw):
        """MFCC = orthonormierte DCT-II über die Mel-Bänder, erste n_mfcc Koeffizienten."""
        return dct(log_mel(x, **kw), type=2, norm="ortho", axis=0)[:n_mfcc]

    def delta(c, K=2):
        """Delta-Merkmale nach der Regressionsformel (Furui, 1986; HTK), Ränder wiederholt."""
        T = c.shape[1]
        pad = np.pad(c, ((0, 0), (K, K)), mode="edge")
        nenner = 2 * sum(k * k for k in range(1, K + 1))
        return sum(k * (pad[:, K + k:K + k + T] - pad[:, K - k:K - k + T]) for k in range(1, K + 1)) / nenner

    return HOP, N_MELS, delta, log_mel, mfcc


@app.cell
def _(HOP, N_MELS, SR, dct, idct, k_d, librosa, log_mel, mo, np, plt, stimme, zeit_d):
    _L = log_mel(stimme)
    _C = dct(_L, type=2, norm="ortho", axis=0)
    _zeiten = librosa.frames_to_time(np.arange(_L.shape[1]), sr=SR, hop_length=HOP)
    _t = int(np.argmin(np.abs(_zeiten - zeit_d.value)))
    _c_k = np.zeros(N_MELS)
    _c_k[:k_d.value] = _C[:k_d.value, _t]
    _rek = idct(_c_k, type=2, norm="ortho")
    _mitten = librosa.mel_frequencies(n_mels=N_MELS + 2, fmin=0, fmax=SR / 2, htk=True)[1:-1]

    _fig, _ax = plt.subplots(2, 2, figsize=(11, 7.5))
    _ax[0, 0].plot(np.arange(N_MELS), _L[:, _t], "o", color="gray", label="Log-Mel (26 Bänder)")
    _ax[0, 0].plot(np.arange(N_MELS), _rek, color="tab:blue", lw=2, label=f"aus den ersten {k_d.value} MFCC")
    _ticks = [0, 6, 12, 18, 25]
    _ax[0, 0].set_xticks(_ticks, [f"{_mitten[i]:.0f}" for i in _ticks])
    _ax[0, 0].set_xlabel("Mel-Band (Mittenfrequenz in Hz)")
    _ax[0, 0].set_ylabel("dB")
    _ax[0, 0].set_title(f"Rahmen bei {_zeiten[_t]:.2f} s: Profil und Rekonstruktion")
    _ax[0, 0].legend(fontsize=8)

    _m = np.arange(N_MELS)
    for _n in range(5):
        _ax[0, 1].plot(_m, np.cos(np.pi * _n * (_m + 0.5) / N_MELS) + 0 * _n, label=f"Schablone {_n}")
    _ax[0, 1].set_xlabel("Mel-Band m")
    _ax[0, 1].set_title("Kosinus-Schablonen der DCT")
    _ax[0, 1].legend(fontsize=7, ncol=2)

    _img = _ax[1, 0].pcolormesh(_zeiten, np.arange(1, 13), _C[1:13], shading="auto", cmap="coolwarm",
                                vmin=-np.percentile(np.abs(_C[1:13]), 98), vmax=np.percentile(np.abs(_C[1:13]), 98))
    _ax[1, 0].axvline(zeit_d.value, color="black", ls="--")
    _ax[1, 0].set_xlabel("Zeit (s)")
    _ax[1, 0].set_ylabel("Koeffizient n")
    _ax[1, 0].set_title("MFCC c1 bis c12 über die Zeit (a, s, i)")
    plt.colorbar(_img, ax=_ax[1, 0])

    _ax[1, 1].bar(np.arange(13), _C[:13, _t], color=["tab:gray"] + ["tab:blue"] * 12)
    _ax[1, 1].axhline(0, color="black", lw=0.5)
    _ax[1, 1].set_xlabel("Koeffizient n")
    _ax[1, 1].set_title("MFCC dieses Rahmens (c0 grau)")
    plt.tight_layout()

    _fehler = np.sqrt(np.mean((_rek - _L[:, _t]) ** 2))
    mo.vstack([
        _fig,
        mo.md(
            f"Mittlere Abweichung der Rekonstruktion: **{_fehler:.1f} dB**. "
            f"$c_1$ in diesem Rahmen: **{_C[1, _t]:+.1f}** "
            f"({'mehr Energie unten als oben' if _C[1, _t] > 0 else 'mehr Energie oben als unten'})."
        ),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Was du sehen solltest:**

    - Mit $K = 1$ ist die Rekonstruktion eine flache Linie (nur die Lautstärke $c_0$). Mit $K = 2$ eine
      schräge Kurve (Neigung). Ab etwa $K = 8$ bis $13$ folgt sie den Formantbuckeln gut. Mit $K = 26$ ist
      sie exakt, denn die DCT ist umkehrbar; Information geht erst durch das **Abschneiden** verloren.
    - In der Zeitachse unten links: Im s (etwa 0,6 bis 0,85 s) ist $c_1$ deutlich negativ (blau), weil
      die Energie oben liegt (Lektion 5 und 9). In den Vokalen ist $c_1$ positiv. a und i unterscheiden sich
      in den höheren Koeffizienten, weil ihre Formanten an verschiedenen Stellen liegen.

    ## 5. Lifter, Delta-Merkmale und Kanalausgleich

    ### Lifter auf MFCC

    Höhere Koeffizienten sind von Natur aus klein, $c_1$ und $c_2$ sehr gross. Damit alle in einem Modell
    ähnlich viel zählen, werden sie oft mit einem **sinusförmigen Lifter** gewichtet (Juang, Rabiner &
    Wilpon, 1987; Standard in HTK mit $L = 22$):

    $$\tilde{c}_n = \left(1 + \frac{L}{2}\sin\frac{\pi n}{L}\right) c_n$$

    **In Worten:** Jeder Koeffizient wird mit einem Faktor malgenommen, der von 1 (bei $n = 0$) auf bis zu
    12 (bei $n = 11$) ansteigt. Die kleinen mittleren Koeffizienten werden so lauter gemacht. In librosa
    heisst der Parameter `lifter`.

    ### Delta und Delta-Delta: Bewegung statt Momentaufnahme

    MFCC beschreiben einen **einzelnen** Rahmen von 25 ms. Sprache ist aber Bewegung: Formantübergänge,
    Plosive, Lautwechsel. Deshalb hängt man an jeden Rahmen noch die **Änderung** der Koeffizienten an
    (Furui, 1986):

    $$\Delta c_t = \frac{\sum_{k=1}^{K} k\,(c_{t+k} - c_{t-k})}{2 \sum_{k=1}^{K} k^2}$$

    **In Worten:** Schau $K$ Rahmen (meist 2, also 20 ms) nach vorne und nach hinten und bestimme, wie
    schnell der Koeffizient gerade steigt oder fällt, wie die Steigung einer Geraden, die man durch die
    Nachbarpunkte legt. Wiederholt man das auf den Deltas, erhält man **Delta-Delta** (Beschleunigung).

    > **Analogie:** Ein Foto zeigt, wo das Auto steht (MFCC). Delta ist der Tacho (wie schnell es sich
    > bewegt), Delta-Delta zeigt, ob gerade Gas gegeben oder gebremst wird.

    Der klassische Merkmalsvektor pro Rahmen hat damit **13 + 13 + 13 = 39** Zahlen (HTK; Young et al., 2006).

    ### Kanalausgleich: Cepstral Mean Normalization (CMN)

    Ein Mikrofon, ein Telefon oder ein Raum ist selbst ein **Filter** (Lektion 10). Er wird im Spektrum
    ebenfalls **malgenommen**:

    $$|Y(f)| = |X(f)| \cdot |K(f)| \quad\Rightarrow\quad \log|Y(f)| = \log|X(f)| + \log|K(f)|$$

    **In Worten:** Im log-Spektrum addiert sich der Kanal $K$ einfach. Weil sich das Mikrofon während der
    Aufnahme nicht ändert, ist dieser Summand in **jedem Rahmen gleich**. Nach der (linearen) DCT ist er
    also in jedem MFCC eine **konstante Verschiebung**. Wenn man von jedem Koeffizienten seinen Mittelwert
    über die ganze Aufnahme abzieht, verschwindet sie (Atal, 1974; Furui, 1981):

    $$\hat{c}_{n,t} = c_{n,t} - \frac{1}{T}\sum_{t'=1}^{T} c_{n,t'}$$

    **In Worten:** Für jeden Koeffizienten den Durchschnitt über alle Rahmen berechnen und abziehen. Übrig
    bleibt nur, was sich **innerhalb** der Aufnahme verändert. Oft teilt man zusätzlich durch die
    Standardabweichung (CMVN).

    **Zwei Sonderfälle, die man sich merken sollte:**

    - Wird nur die **Lautstärke** geändert (Mikrofon weiter weg, Lektion 1 und 6), ist $\log|K|$ über alle
      Frequenzen gleich. Die flache Schablone ist $c_0$, also ändert sich **nur $c_0$**.
    - **Deltas** sind von Natur aus kanalunabhängig: Eine Konstante verschwindet beim Differenzbilden.

    **Der Preis:** CMN kann nicht unterscheiden, ob eine konstante Verschiebung vom **Mikrofon** kommt oder
    von der **Person**. Eine dauerhaft behauchte Stimme hat zum Beispiel eine dauerhaft andere
    Spektralneigung (Lektion 10 und 11), also einen dauerhaft anderen Mittelwert von $c_1$. CMN zieht genau
    diesen Unterschied mit ab.

    ### Demo E: Mikrofon wechseln, CMN an und aus

    Unsere Aufnahme wird durch einen künstlichen "Kanal" geschickt. Links: Mittelwert jedes Koeffizienten
    über die Aufnahme. Mitte: $c_1$ über die Zeit. Rechts: Delta von $c_1$.
    """)
    return


@app.cell
def _(mo):
    kanal_e = mo.ui.dropdown(
        ["leiser (Abstand, minus 12 dB)", "dumpfes Mikrofon (Tiefpass 2 kHz)", "Telefon (300 bis 3400 Hz)"],
        value="dumpfes Mikrofon (Tiefpass 2 kHz)", label="Kanal")
    cmn_e = mo.ui.switch(label="Cepstral Mean Normalization (CMN)", value=False)
    mo.hstack([kanal_e, cmn_e])
    return cmn_e, kanal_e


@app.cell
def _(HOP, SR, als_wav, butter, cmn_e, delta, kanal_e, librosa, mfcc, mo, np, plt, sosfiltfilt, stimme):
    if kanal_e.value.startswith("leiser"):
        _y = stimme * 10 ** (-12 / 20)
    elif kanal_e.value.startswith("dumpf"):
        _y = sosfiltfilt(butter(2, 2000, btype="low", fs=SR, output="sos"), stimme)
    else:
        _y = sosfiltfilt(butter(4, [300, 3400], btype="band", fs=SR, output="sos"), stimme)

    _A = mfcc(stimme)
    _B = mfcc(_y)
    _zeiten = librosa.frames_to_time(np.arange(_A.shape[1]), sr=SR, hop_length=HOP)
    if cmn_e.value:
        _A_z = _A - _A.mean(axis=1, keepdims=True)
        _B_z = _B - _B.mean(axis=1, keepdims=True)
    else:
        _A_z, _B_z = _A, _B

    _fig, _ax = plt.subplots(1, 3, figsize=(12, 3.8))
    _n = np.arange(13)
    _ax[0].bar(_n - 0.2, _A_z.mean(axis=1), width=0.4, label="sauber")
    _ax[0].bar(_n + 0.2, _B_z.mean(axis=1), width=0.4, label="mit Kanal")
    _ax[0].set_xlabel("Koeffizient n")
    _ax[0].set_title("Mittelwert pro Koeffizient")
    _ax[0].legend(fontsize=8)
    _ax[1].plot(_zeiten, _A_z[1], label="sauber")
    _ax[1].plot(_zeiten, _B_z[1], label="mit Kanal")
    _ax[1].set_xlabel("Zeit (s)")
    _ax[1].set_title("c1 über die Zeit" + (" (nach CMN)" if cmn_e.value else ""))
    _ax[1].legend(fontsize=8)
    _ax[2].plot(_zeiten, delta(_A)[1], label="sauber")
    _ax[2].plot(_zeiten, delta(_B)[1], label="mit Kanal", ls="--")
    _ax[2].set_xlabel("Zeit (s)")
    _ax[2].set_title("Delta von c1 (ohne CMN)")
    _ax[2].legend(fontsize=8)
    plt.tight_layout()

    _d_roh = np.mean(np.abs(_A[1:] - _B[1:]))
    _d_cmn = np.mean(np.abs((_A - _A.mean(1, keepdims=True))[1:] - (_B - _B.mean(1, keepdims=True))[1:]))
    _d0 = np.mean(np.abs(_A[0] - _B[0]))
    mo.vstack([
        _fig,
        mo.md(
            f"Mittlere Abweichung sauber gegen Kanal, Koeffizienten c1 bis c12: **{_d_roh:.2f}** ohne CMN, "
            f"**{_d_cmn:.2f}** mit CMN. Abweichung in c0: **{_d0:.2f}**."
        ),
        mo.hstack([mo.vstack([mo.md("**sauber**"), mo.audio(als_wav(stimme))]),
                   mo.vstack([mo.md("**mit Kanal** (Lautstärke für die Wiedergabe angeglichen)"), mo.audio(als_wav(_y))])]),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Was du sehen solltest:**

    - **Leiser:** Nur $c_0$ ändert sich, $c_1$ bis $c_{12}$ bleiben (fast) gleich. Genau wie vorhergesagt.
    - **Dumpfes Mikrofon:** Die Mittelwerte verschieben sich deutlich, besonders $c_1$ (mehr Neigung).
      Schalte CMN ein: Die Kurven von $c_1$ liegen danach fast aufeinander, die Abweichung sinkt stark.
    - **Telefon:** CMN hilft, aber nicht vollständig. Unterhalb von 300 Hz und oberhalb von 3400 Hz ist
      die Energie fast ganz weg; dort stösst man an die Rauschgrenze, und ein Logarithmus von fast nichts
      ist keine saubere Verschiebung mehr. Was ein Kanal **gelöscht** hat, kann keine Normierung
      zurückholen (Lektion 3 und 10).
    - Das Delta von $c_1$ ist in allen Fällen fast gleich, auch ohne CMN.

    ## 6. Wichtige Zahlen und Faustregeln

    | Grösse | Wert |
    |---|---|
    | Lage des F0-Gipfels | $1/F_0$: 100 Hz = 10 ms, 200 Hz = 5 ms, 300 Hz = 3,3 ms |
    | Suchbereich für F0 im Cepstrum | etwa 2,5 bis 20 ms (400 bis 50 Hz) |
    | Lifter-Grenze für die Hüllkurve | etwa 2 bis 3 ms bei Erwachsenen; muss unter $1/F_0$ liegen |
    | Rahmen für Cepstrum-F0 und CPP | länger als für MFCC, mindestens 3 Perioden (Lektion 8), z. B. 40 bis 64 ms |
    | CPP-Grenzwerte (Praat, Murton et al., 2020) | etwa 14,5 dB gehaltenes a, 9,3 dB Lesetext; nur mit gleichem Programm vergleichbar |
    | Mel-Filter für MFCC | 20 bis 40 (Davis & Mermelstein, 1980: 20) |
    | Anzahl MFCC | 12 bis 13 (mit $c_0$ oder Energie) |
    | Lifter (HTK) | $L = 22$ |
    | Delta-Fenster | $K = 2$, also plus minus 2 Rahmen |
    | klassischer Merkmalsvektor | 39 Zahlen pro Rahmen (13 MFCC, 13 Delta, 13 Delta-Delta) |
    | MFCC-Rahmen | 25 ms Fenster, 10 ms Schritt, also 100 Vektoren pro Sekunde |

    ## 7. Typische Fehler und Missverständnisse

    - **"MFCC sind Frequenzen."** Nein. $c_3$ ist keine Frequenz von 3 kHz, sondern das Mass für eine
      bestimmte Wellenform **über** die Mel-Bänder. Einzelne MFCC lassen sich kaum direkt deuten; nur $c_0$
      (Lautstärke) und $c_1$ (Neigung) haben eine einfache Bedeutung.
    - **"Die Quefrenz ist eine Frequenz."** Sie hat die Einheit Zeit. Der F0-Gipfel liegt bei der
      **Periodendauer**, nicht bei der Frequenz.
    - **Lifter-Grenze hinter dem F0-Gipfel:** Dann landen Harmonische in der "Hüllkurve". Besonders bei
      Kinder- und hohen Frauenstimmen liegt $1/F_0$ nahe am Formantbereich; die Trennung wird unsauber.
    - **$c_0$ als Stimmmerkmal deuten:** $c_0$ hängt vom Mikrofonabstand und der Verstärkung ab
      (Lektion 1 und 6). Viele Arbeiten lassen ihn deshalb weg oder normieren ihn.
    - **CMN über zu kurze Aufnahmen:** Bei einer Sekunde Sprache hängt der Mittelwert stark davon ab,
      **welche** Laute vorkommen. Dann zieht CMN Sprachinhalt mit ab.
    - **CMN als Allheilmittel:** Sie gleicht nur **konstante, multiplikative** Kanäle aus. Gegen
      Hintergrundlärm (additiv, Lektion 17) oder abgeschnittene Frequenzbänder (Telefon) hilft sie wenig.
    - **Programme mischen:** librosa (Slaney-Mel, dB-Skalierung), HTK und python_speech_features liefern
      unterschiedliche Zahlen für "MFCC". Einstellungen immer angeben (wie in Lektion 10 und 11).
    - **Cepstrum ohne Logarithmus:** Ohne Log bleibt es ein Produkt, und die Trennung funktioniert nicht.

    ## 8. Bezug zu anderen Lektionen und zur Klinik

    - **Lektion 2:** Quelle mal Filter; heute endlich mathematisch getrennt.
    - **Lektion 4:** Logarithmus und dB als Werkzeug zur Trennung.
    - **Lektion 7 bis 9:** Fourier, Fenster, Spektrum; das Cepstrum ist ein zweites Mal Fourier.
    - **Lektion 10 und 11:** Pre-Emphasis, Mel-Filterbank, Spektralneigung (jetzt sichtbar in $c_1$).
    - **Ausblick:** Lektion 13 (F0 mit Autokorrelation und YIN), Lektion 14 (LPC als zweiter Weg zur
      Hüllkurve), Lektion 15 (CPP zusammen mit Jitter, Shimmer, HNR), Lektion 18 (MFCC in eGeMAPS), Lektion 20
      (Datenlecks), Lektion 22 und 23 (neuronale Netze, die Log-Mel direkt oder rohe Wellenformen nutzen).

    **Sprache als Biomarker:**

    - **CPP** ist eines der am besten untersuchten akustischen Masse für Stimmstörungen (Hillenbrand et al.,
      1994; Murton et al., 2020) und wird von der ASHA empfohlen (Patel et al., 2018). Sie funktioniert auch
      in fortlaufender Sprache, braucht aber standardisierte Aufnahme und Software (Yanushevskaya & Kenny, 2025).
    - **MFCC bei Parkinson:** Jeancolas et al. (2017) übertrugen das klassische Verfahren der
      Sprechererkennung (MFCC plus Gauss-Mischmodelle) auf frühe Parkinson-Stadien und erreichten je nach
      Aufgabe und Geschlecht 60 bis 91 Prozent Genauigkeit, am besten beim Vorlesen. Tsanas et al. (2012)
      kombinierten 132 Stimmmasse, darunter MFCC, und kamen bei 43 Personen auf fast 99 Prozent.
    - **Vorsicht bei solchen Zahlen:** Viele MFCC-Studien haben 20 bis 50 Personen; einzelne berichten
      sogar 100 Prozent. Mit so wenigen Personen und mehreren Aufnahmen pro Person sind solche Werte oft zu
      optimistisch (Lektion 20 und 26).
    - **MFCC bei Depression:** In der Übersicht von Cummins et al. (2015) gehören MFCC zu den häufigsten und
      erfolgreichsten Merkmalen, sie sind aber schwer zu deuten: Man weiss oft nicht, **welche** Veränderung
      der Stimme das Modell nutzt.
    - **Der Kanal als Störfaktor:** Werden Patienten in der Klinik und Kontrollen zu Hause aufgenommen,
      unterscheiden sich ihre MFCC schon durch das Mikrofon. Ein Modell kann dann "Mikrofon" statt
      "Krankheit" lernen. CMN hilft gegen konstante Mikrofoneffekte, entfernt aber auch dauerhafte
      Stimmeigenschaften der Person. Am besten ist ein **gleiches Aufnahmeprotokoll** für alle (Lektion 28).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9. Übung: MFCC von Hand und Kanalausgleich

    Gegeben ist das Mel-Leistungsspektrum `E_uebung` unserer Aufnahme (26 Bänder mal Anzahl Rahmen),
    berechnet mit Pre-Emphasis, 25 ms Hann-Fenster, 10 ms Schritt und HTK-Mel-Filterbank.

    1. Berechne `mein_log_mel = 10 * log10(E_uebung + 1e-10)`.
    2. Berechne `meine_mfcc`: die orthonormierte DCT-II entlang der Bänder (`dct(..., type=2, norm="ortho",
       axis=0)`) und behalte nur die ersten 13 Zeilen.
    3. Berechne `meine_cmn`: Ziehe von jeder Zeile von `meine_mfcc` ihren Mittelwert über die Zeit ab
       (Tipp: `.mean(axis=1, keepdims=True)`).
    4. Die Zelle vergleicht mit `librosa.feature.mfcc` und prüft, ob nach CMN jede Zeile Mittelwert 0 hat.
    5. Bonus: Multipliziere `E_uebung` mit 0,25 (minus 6 dB in der Leistung) und berechne die MFCC neu.
       Welche Koeffizienten ändern sich, und um wie viel ändert sich $c_0$? Erkläre, warum.
    """)
    return


@app.cell
def _(N_MELS, SR, lfilter, librosa, np, stimme, warnings):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _fb = librosa.filters.mel(sr=SR, n_fft=512, n_mels=N_MELS, fmin=0, fmax=SR / 2, htk=True, norm=None)
    _x = lfilter([1.0, -0.97], [1.0], stimme)
    E_uebung = _fb @ (np.abs(librosa.stft(_x, n_fft=512, hop_length=160, win_length=400, window="hann")) ** 2)
    return (E_uebung,)


@app.cell
def _(E_uebung, dct, librosa, mo, np):
    # DEINE LÖSUNG
    mein_log_mel = None   # Schritt 1
    meine_mfcc = None     # Schritt 2: Form (13, Anzahl Rahmen)
    meine_cmn = None      # Schritt 3

    _ref = librosa.feature.mfcc(S=10 * np.log10(E_uebung + 1e-10), n_mfcc=13)
    if meine_mfcc is None:
        _ausgabe = mo.md("*Noch nicht ausgefüllt.*")
    else:
        _ok_mfcc = np.shape(meine_mfcc) == _ref.shape and np.allclose(meine_mfcc, _ref, atol=1e-4)
        _ok_cmn = meine_cmn is not None and np.allclose(np.mean(meine_cmn, axis=1), 0, atol=1e-6)
        _ausgabe = mo.md(
            f"Form: {np.shape(meine_mfcc)} (erwartet {_ref.shape})  \n"
            f"MFCC stimmen mit librosa überein: **{_ok_mfcc}**  \n"
            f"CMN korrekt (alle Mittelwerte 0): **{_ok_cmn}**"
        )
    _ausgabe
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion({
        "Lösung anzeigen": mo.md(r"""
```python
mein_log_mel = 10 * np.log10(E_uebung + 1e-10)
meine_mfcc = dct(mein_log_mel, type=2, norm="ortho", axis=0)[:13]
meine_cmn = meine_mfcc - meine_mfcc.mean(axis=1, keepdims=True)

# Bonus
leiser = dct(10 * np.log10(0.25 * E_uebung + 1e-10), type=2, norm="ortho", axis=0)[:13]
print(np.round((leiser - meine_mfcc).mean(axis=1), 3))
```

**Bonus, Erklärung:** Malnehmen mit 0,25 heisst im Logarithmus: Jedes Band verliert genau
$10 \cdot \log_{10}(0{,}25) \approx -6{,}02$ dB. Das ist eine **flache** Verschiebung über alle 26 Bänder.
Die flache Kosinus-Schablone ist nur $c_0$; alle anderen Schablonen haben Mittelwert null und "sehen" eine
Konstante nicht. Deshalb ändert sich nur $c_0$, und zwar um $-6{,}02 \cdot \sqrt{26} \approx -30{,}7$
(der Faktor $\sqrt{M}$ kommt von der orthonormierten DCT: $\sqrt{1/M}$ mal die Summe über $M$ gleiche
Werte). $c_1$ bis $c_{12}$ bleiben gleich (bis auf winzige Effekte durch das $10^{-10}$ in
fast stillen Bändern). Das ist der Grund, warum Lautstärke und Mikrofonabstand vor allem $c_0$ verfälschen.
""")
    })
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 10. Verständnisfragen

    Beantworte jede Frage **in eigenen Worten** und kopiere die Antworten danach in den Chat.

    **Frage 1.** Erkläre einem Freund ohne Technikhintergrund mit einer **eigenen** Analogie (nicht
    Wellblech auf Hügel), wie das Cepstrum Quelle und Filter einer Stimme auseinandernimmt. Erkläre dabei
    auch, warum dieser Trick ohne den Logarithmus nicht funktionieren würde.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_1 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_1, mo.accordion({"Hinweis": mo.md(
        "Suche ein Alltagsbild, in dem ein langsames, grosses Muster und ein schnelles, regelmässiges "
        "Muster übereinanderliegen. Was ist leichter auseinanderzunehmen: zwei Schichten, die "
        "übereinandergelegt (addiert) sind, oder zwei Zahlen, die miteinander malgenommen wurden?"
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Frage 2.** Eine Studie nimmt alle Parkinson-Patienten in der Klinik mit einem Headset auf, alle
    gesunden Kontrollpersonen zu Hause mit dem Laptop-Mikrofon. Ein Modell auf MFCC erreicht 95 Prozent.
    Was würde passieren, wenn man dieselben Patienten zu Hause aufnimmt? Welche MFCC sind vom
    Mikrofonunterschied betroffen, warum hilft Cepstral Mean Normalization, und welchen Preis zahlt man
    dafür?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_2 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_2, mo.accordion({"Hinweis": mo.md(
        "Ein Mikrofon ist ein Filter (Lektion 10). Was wird im log-Spektrum aus einem Filter, der sich "
        "während der Aufnahme nicht verändert? Was lernt ein Modell, wenn Gruppe und Mikrofon immer "
        "zusammenfallen? Probiere Demo E und überlege, was CMN mit einer dauerhaft anderen Stimme macht."
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Frage 3.** Bei einer stark behauchten Stimme (oder beim Flüstern) sinkt die CPP stark, und die
    F0-Schätzung aus dem Cepstrum wird unzuverlässig. Trotzdem können die ersten MFCC den Vokal noch gut
    erkennen. Warum ist das so? Erkläre es mit Quelle und Filter, und sage, woher beim Flüstern die
    Energie kommt.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_3 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_3, mo.accordion({"Hinweis": mo.md(
        "Welcher Teil des Cepstrums gehört zur Quelle, welcher zum Filter? Was verändert sich beim Hauch: "
        "die Hügel oder das Wellblech? Spiele in Demo B mit dem Hauch-Regler und beobachte Gipfel und "
        "Hüllkurve getrennt. Denke an Lektion 2 und 5: Ein Filter allein erzeugt keinen Ton."
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Literatur

    - Ahmed, N., Natarajan, T., & Rao, K. R. (1974). Discrete cosine transform. *IEEE Transactions on Computers, C-23*(1), 90 bis 93.
    - Atal, B. S. (1974). Effectiveness of linear prediction characteristics of the speech wave for automatic speaker identification and verification. *Journal of the Acoustical Society of America, 55*(6), 1304 bis 1312.
    - Bogert, B. P., Healy, M. J. R., & Tukey, J. W. (1963). The quefrency alanysis of time series for echoes: Cepstrum, pseudo-autocovariance, cross-cepstrum and saphe cracking. In M. Rosenblatt (Hrsg.), *Proceedings of the Symposium on Time Series Analysis* (S. 209 bis 243). New York: Wiley.
    - Cummins, N., Scherer, S., Krajewski, J., Schnieder, S., Epps, J., & Quatieri, T. F. (2015). A review of depression and suicide risk assessment using speech analysis. *Speech Communication, 71*, 10 bis 49.
    - Davis, S., & Mermelstein, P. (1980). Comparison of parametric representations for monosyllabic word recognition in continuously spoken sentences. *IEEE Transactions on Acoustics, Speech, and Signal Processing, 28*(4), 357 bis 366.
    - Fant, G. (1960). *Acoustic Theory of Speech Production.* Den Haag: Mouton.
    - Furui, S. (1981). Cepstral analysis technique for automatic speaker verification. *IEEE Transactions on Acoustics, Speech, and Signal Processing, 29*(2), 254 bis 272.
    - Furui, S. (1986). Speaker-independent isolated word recognition using dynamic features of speech spectrum. *IEEE Transactions on Acoustics, Speech, and Signal Processing, 34*(1), 52 bis 59.
    - Hillenbrand, J., Cleveland, R. A., & Erickson, R. L. (1994). Acoustic correlates of breathy vocal quality. *Journal of Speech and Hearing Research, 37*(4), 769 bis 778. doi:10.1044/jshr.3704.769
    - Jeancolas, L., Benali, H., Benkelfat, B.-E., et al. (2017). Automatic detection of early stages of Parkinson's disease through acoustic voice analysis with mel-frequency cepstral coefficients. *International Conference on Advanced Technologies for Signal and Image Processing (ATSIP).* doi:10.1109/ATSIP.2017.8075567
    - Juang, B.-H., Rabiner, L. R., & Wilpon, J. G. (1987). On the use of bandpass liftering in speech recognition. *IEEE Transactions on Acoustics, Speech, and Signal Processing, 35*(7), 947 bis 954.
    - McFee, B., Raffel, C., Liang, D., et al. (2015). librosa: Audio and music signal analysis in Python. *Proceedings of the 14th Python in Science Conference*, 18 bis 25.
    - Murton, O., Hillman, R., & Mehta, D. (2020). Cepstral peak prominence values for clinical voice evaluation. *American Journal of Speech-Language Pathology, 29*(3), 1596 bis 1607. doi:10.1044/2020_AJSLP-20-00001
    - Noll, A. M. (1967). Cepstrum pitch determination. *Journal of the Acoustical Society of America, 41*(2), 293 bis 309.
    - Oppenheim, A. V., & Schafer, R. W. (2004). From frequency to quefrency: A history of the cepstrum. *IEEE Signal Processing Magazine, 21*(5), 95 bis 106.
    - Patel, R. R., Awan, S. N., Barkmeier-Kraemer, J., et al. (2018). Recommended protocols for instrumental assessment of voice: American Speech-Language-Hearing Association expert panel to develop a protocol for instrumental assessment of vocal function. *American Journal of Speech-Language Pathology, 27*(3), 887 bis 905.
    - Peterson, G. E., & Barney, H. L. (1952). Control methods used in a study of the vowels. *Journal of the Acoustical Society of America, 24*(2), 175 bis 184.
    - Tsanas, A., Little, M. A., McSharry, P. E., Spielman, J., & Ramig, L. O. (2012). Novel speech signal processing algorithms for high-accuracy classification of Parkinson's disease. *IEEE Transactions on Biomedical Engineering, 59*(5), 1264 bis 1271. doi:10.1109/TBME.2012.2183367
    - Yanushevskaya, I., & Kenny, C. (2025). Cepstral peak prominence: Normative values for clinical voice assessment. A systematic review and meta-analysis. *Journal of Voice.* doi:10.1016/j.jvoice.2025.11.013
    - Young, S., Evermann, G., Gales, M., et al. (2006). *The HTK Book* (Version 3.4). Cambridge University Engineering Department.
    """)
    return


if __name__ == "__main__":
    app.run()
