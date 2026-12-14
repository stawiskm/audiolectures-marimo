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

    import librosa
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.io import wavfile
    from scipy.signal import lfilter

    # Chrome kennt den WAV-Namen von Python 3.14 nicht. Ohne diese Zeile bleiben die Töne stumm.
    mimetypes.add_type("audio/wav", ".wav")

    return io, lfilter, librosa, mo, np, plt, wavfile


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lektion 13: Die Grundfrequenz F0

    *Modul 3: Sprachmerkmale (Beginn)*

    **Rückblick:** In Lektion 12 haben wir mit dem **Cepstrum** Quelle und Filter getrennt: Der
    Logarithmus macht aus "Quelle mal Filter" eine Summe, und die Harmonischen der Quelle erzeugen im
    Cepstrum einen Gipfel bei $1/F_0$. Daraus wurden die **MFCC**, die vor allem den Filter beschreiben.
    Heute kümmern wir uns endlich um die **Quelle** selbst: Wie schnell schwingen die Stimmlippen, und wie
    misst man das zuverlässig?

    ## Lernziele

    Nach dieser Lektion kannst du

    1. in eigenen Worten erklären, was die **Grundfrequenz F0** ist und warum sie nicht dasselbe ist wie
       die gehörte **Tonhöhe**,
    2. die **Autokorrelation** als "Signal mit einer verschobenen Kopie von sich selbst vergleichen"
       beschreiben und daraus F0 bestimmen,
    3. erklären, was **YIN** (de Cheveigné & Kawahara, 2002) und der **Praat-Algorithmus** (Boersma, 1993)
       besser machen,
    4. **Oktavfehler** erkennen und sagen, wie **pitch floor**, **pitch ceiling** und **Fensterlänge** sie
       verursachen oder verhindern,
    5. F0 in **Halbtöne** umrechnen und begründen, warum man Monotonie (F0-Variabilität) bei Parkinson
       und Depression in Halbtönen statt in Hertz misst.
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

    def quelle(f0_kurve, grundton=1.0, hauch=0.0, seed=0, sr=SR):
        """Stimmlippen: Harmonische k*F0 mit Amplitude 1/k, F0 darf sich mit der Zeit ändern.
        grundton < 1 schwächt die erste Harmonische (wie beim Telefon, Lektion 10).
        hauch mischt Rauschen bei (behauchte Stimme, Lektion 2, 5, 12)."""
        f0_kurve = np.asarray(f0_kurve, dtype=float)
        n = len(f0_kurve)
        phase = np.cumsum(f0_kurve / sr)
        q = np.zeros(n)
        for k in range(1, int((sr / 2) / f0_kurve.max()) + 1):
            q += (grundton if k == 1 else 1.0) * np.cos(2 * np.pi * k * phase) / k
        q = q / np.std(q)
        return q + hauch * np.random.default_rng(seed).standard_normal(n)

    def vokal(f0_kurve, formanten, grundton=1.0, hauch=0.0, seed=0, sr=SR):
        x = quelle(f0_kurve, grundton, hauch, seed, sr)
        for fm in formanten:
            x = resonanz(x, fm)
        x = x / np.max(np.abs(x))
        n = len(x)
        rampe = np.minimum(1, np.minimum(np.arange(n), n - np.arange(n)) / (0.01 * sr))
        return x * rampe

    def konstant(f0, dauer, sr=SR):
        return np.full(int(dauer * sr), float(f0))

    def rauschen(dauer, tief, hoch, pegel, seed=0, sr=SR):
        """Stimmloser Laut: die Quelle ist Rauschen, es gibt KEINE F0 (Lektion 5)."""
        rng = np.random.default_rng(seed)
        n = int(dauer * sr)
        X = np.fft.rfft(rng.standard_normal(n))
        f = np.fft.rfftfreq(n, 1 / sr)
        X[(f < tief) | (f > hoch)] = 0
        x = np.fft.irfft(X, n)
        x = pegel * x / np.max(np.abs(x))
        rampe = np.minimum(1, np.minimum(np.arange(n), n - np.arange(n)) / (0.01 * sr))
        return x * rampe

    return FORMANTEN, SR, als_wav, konstant, rauschen, vokal


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Was ist F0, und was ist Tonhöhe?

    Bei stimmhaften Lauten öffnen und schliessen sich die Stimmlippen regelmässig (Lektion 2). Jedes Mal
    entsteht ein kleiner Luftstoss. Die **Grundfrequenz** $F_0$ ist die Anzahl dieser Zyklen pro Sekunde.
    Die Dauer eines Zyklus heisst **Periode** $T_0$:

    $$F_0 = \frac{1}{T_0}$$

    **In Worten:** Dauert ein Zyklus 8 ms, schwingen die Stimmlippen 125 Mal pro Sekunde, also
    $F_0 = 125$ Hz. Kurze Periode heisst hohe Stimme.

    **F0 ist eine physikalische Grösse, Tonhöhe (englisch pitch) eine Wahrnehmung.** Meist hängen beide
    eng zusammen, aber nicht immer. Das berühmte Beispiel kennst du aus Lektion 10: Am Telefon fehlt alles
    unter 300 Hz, also auch der Grundton einer Männerstimme bei 110 Hz. Trotzdem hören wir die Stimme nicht
    höher. Das Ohr rekonstruiert die Tonhöhe aus dem **Abstand der Harmonischen** (220, 330, 440 Hz ...
    haben alle den Abstand 110 Hz). Man nennt das den **fehlenden Grundton**. Wichtig für uns: Ein gutes
    F0-Verfahren darf sich nicht darauf verlassen, dass bei $F_0$ selbst Energie im Spektrum liegt.

    > **Alltagsbeispiel:** Wenn jemand eine Frage stellt ("Kommst du mit?"), steigt die Stimme am Ende.
    > Wenn jemand traurig oder müde ist, klingt die Stimme "flach". Beides ist F0 über die Zeit, die
    > sogenannte **Intonation** oder **Sprechmelodie**.

    **Typische Werte** (Titze, 1994; Baken & Orlikoff, 2000): erwachsene Männer im Mittel etwa 100 bis
    130 Hz, erwachsene Frauen etwa 190 bis 230 Hz, Kinder 250 bis 400 Hz. In einem normalen Satz bewegt
    sich F0 grob über eine Oktave. Mit dem Alter sinkt F0 bei Frauen deutlich, bei Männern bleibt sie lange
    stabil und steigt im hohen Alter leicht (Nishio & Niimi, 2008, 374 Personen).

    ## 2. Die Idee: Periodizität heisst Wiederholung

    Statt Energie bei einer bestimmten Frequenz zu suchen, fragen wir: **Nach wie vielen Millisekunden
    wiederholt sich das Signal?**

    > **Analogie: Tapezieren.** Gemusterte Tapete hat einen **Rapport**: Nach einer bestimmten Länge
    > wiederholt sich das Muster. Wer zwei Bahnen nebeneinander klebt, schiebt die zweite so lange nach
    > oben oder unten, bis das Muster passt. Die Verschiebung, bei der es zum ersten Mal passt, ist genau
    > der Rapport. Bei der Stimme ist der Rapport die Periode $T_0$.

    Die **Autokorrelation** macht genau das: Sie legt das Signal über eine um $\tau$ verschobene Kopie von
    sich selbst, multipliziert Punkt für Punkt und zählt zusammen:

    $$r(\tau) = \sum_{n} x[n]\cdot x[n+\tau]$$

    **In Worten:** Für jede Verschiebung $\tau$ fragen wir: "Wie gut passt das Signal zu sich selbst, wenn
    ich es um $\tau$ verschiebe?" Passen Berge auf Berge und Täler auf Täler, werden alle Produkte positiv
    und die Summe gross. Passen Berge auf Täler, wird sie negativ. Das ist dieselbe Idee "multiplizieren und
    aufsummieren" wie bei der Testwelle der Fourier-Transformation (Lektion 7), nur ist die Testwelle diesmal
    **das Signal selbst**. Man teilt meist durch $r(0)$, damit der Wert zwischen minus 1 und 1 liegt.

    Bei $\tau = 0$ passt alles perfekt ($r = 1$). Der **nächste grosse Gipfel** liegt bei $\tau = T_0$,
    und daraus folgt $F_0 = 1/T_0$.

    ### Demo A: Die Kopie verschieben

    Oben: ein Ausschnitt des Vokals (schwarz) und die verschobene Kopie (orange). Unten: die
    Autokorrelation für alle Verschiebungen, der rote Punkt ist deine aktuelle Verschiebung. Schiebe die
    Verschiebung langsam hoch, bis die beiden Kurven übereinanderliegen.
    """)
    return


@app.cell
def _(mo):
    f0_a = mo.ui.slider(80, 300, value=125, step=5, label="Grundfrequenz F0 (Hz)", show_value=True)
    tau_a = mo.ui.slider(0.0, 20.0, value=3.0, step=0.0625, label="Verschiebung tau (ms)", show_value=True)
    mo.hstack([f0_a, tau_a])
    return f0_a, tau_a


@app.cell
def _(FORMANTEN, SR, als_wav, f0_a, konstant, mo, np, plt, tau_a, vokal):
    _x = vokal(konstant(f0_a.value, 0.5), FORMANTEN["a"])
    _N = int(0.040 * SR)  # 40 ms Fenster
    _start = 3000
    _fr = _x[_start:_start + _N] - np.mean(_x[_start:_start + _N])
    _r = np.correlate(_fr, _fr, "full")[_N - 1:]
    _r = _r / _r[0]
    _lag = int(round(tau_a.value / 1000 * SR))
    _t_ms = np.arange(_N) / SR * 1000
    _kopie = _x[_start + _lag:_start + _lag + _N]

    _fig, _ax = plt.subplots(2, 1, figsize=(11, 6))
    _ax[0].plot(_t_ms, _fr, color="black", lw=1.2, label="Signal")
    _ax[0].plot(_t_ms, _kopie - np.mean(_kopie), color="tab:orange", lw=1.2, alpha=0.8,
                label=f"Kopie, um {tau_a.value:.2f} ms verschoben")
    _ax[0].set_xlabel("Zeit (ms)")
    _ax[0].set_title("Passt das Muster? (Tapete ausrichten)")
    _ax[0].legend(fontsize=8, loc="upper right")
    _zeig = _t_ms <= 20
    _ax[1].plot(_t_ms[_zeig], _r[_zeig], color="tab:blue")
    _ax[1].axvline(1000 / f0_a.value, color="tab:green", ls="--", label=f"Periode T0 = {1000 / f0_a.value:.2f} ms")
    if _lag < len(_r):
        _ax[1].plot(tau_a.value, _r[_lag], "o", color="tab:red", ms=10)
    _ax[1].axhline(0, color="gray", lw=0.5)
    _ax[1].set_xlabel("Verschiebung tau (ms)")
    _ax[1].set_ylabel("r(tau) / r(0)")
    _ax[1].set_title("Autokorrelation: Gipfel bei T0, 2·T0, 3·T0 ...")
    _ax[1].legend(fontsize=8)
    plt.tight_layout()
    _wert = _r[_lag] if _lag < len(_r) else float("nan")
    mo.vstack([
        _fig,
        mo.md(f"Übereinstimmung bei dieser Verschiebung: **r = {_wert:.2f}**"),
        mo.audio(als_wav(_x)),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Was du sehen solltest:** Bei $\tau = T_0$ (zum Beispiel 8 ms bei 125 Hz) liegen die Kurven fast
    genau aufeinander und $r$ ist nahe 1. Bei $2T_0$ und $3T_0$ passt es **auch**, nur etwas schlechter, weil
    weniger Signal überlappt. Genau hier liegt die Wurzel der **Oktavfehler**, die gleich kommen.

    ## 3. Autokorrelation in der Praxis: Suchbereich, Fenster, Oktavfehler

    Ein F0-Verfahren nach Rabiner (1977) arbeitet Rahmen für Rahmen (Lektion 8):

    1. Rahmen ausschneiden (zum Beispiel 40 ms), Mittelwert abziehen,
    2. Autokorrelation berechnen und durch $r(0)$ teilen,
    3. den höchsten Gipfel **nur im erlaubten Bereich** suchen: zwischen $\tau_{min} = 1/f_{max}$ und
       $\tau_{max} = 1/f_{min}$,
    4. $F_0 = 1/\tau_{Gipfel}$.

    Die Grenzen $f_{min}$ und $f_{max}$ heissen in Praat **pitch floor** und **pitch ceiling**. Sie sind keine
    Nebensache, sondern die häufigste Fehlerquelle.

    **Das Fenster muss lang genug sein.** Damit der Vergleich "Signal gegen verschobene Kopie" bei
    $\tau = T_0$ funktioniert, braucht der Rahmen mehrere Perioden. Boersma (1993) empfiehlt mindestens
    **drei Perioden des pitch floor**. Bei Praats Standard von 75 Hz sind das $3 / 75 = 40$ ms. Senkt man
    den floor auf 50 Hz, wächst das Fenster auf 60 ms, und schnelle Melodiebewegungen werden verwischt
    (Zeit gegen Frequenz, Lektion 8).

    **Auflösung.** Die Verschiebung geht in ganzen Abtastwerten. Bei 16 kHz ist ein Schritt 0,0625 ms. Bei
    120 Hz ($T_0$ = 8,33 ms) heisst das: 133 Abtastwerte ergeben 120,3 Hz, 134 ergeben 119,4 Hz. Die
    Messung springt also in Stufen von fast 1 Hz. Gute Verfahren legen deshalb eine kleine Parabel durch den
    Gipfel und seine Nachbarn (**Interpolation**), um zwischen den Abtastwerten zu messen. Das ist dasselbe
    Rundungsproblem wie beim Jitter in Lektion 3.

    ### Oktavfehler

    Ein **Oktavfehler** ist eine F0-Schätzung, die genau halb oder doppelt so hoch ist wie die wahre.

    - **Eine Oktave zu tief (Halbierung):** Bei $2T_0$ passt die Tapete ja auch. Wenn der Gipfel bei
      $T_0$ durch Rauschen oder unregelmässige Perioden geschwächt wird, oder wenn das **pitch ceiling zu
      tief** eingestellt ist, sodass $T_0$ gar nicht im Suchbereich liegt, gewinnt $2T_0$. Beispiel: eine
      Frau mit 220 Hz, gemessen mit ceiling 150 Hz, ergibt 110 Hz.
    - **Eine Oktave zu hoch (Verdoppelung):** Ist die zweite Harmonische sehr stark (etwa weil der erste
      Formant genau dort liegt), entsteht ein Gipfel bei $T_0/2$. Ist das **pitch floor zu hoch** eingestellt
      (eine Männerstimme bei 90 Hz mit floor 100 Hz), liegt $T_0$ ausserhalb und $T_0/2$ gewinnt.

    > **Faustregel:** Für Männer floor etwa 60 bis 75 Hz, ceiling etwa 300 Hz; für Frauen floor etwa 100 Hz,
    > ceiling etwa 500 Hz. Bei unbekannter Person lieber breit einstellen und danach die Kontur auf Sprünge
    > um den Faktor 2 prüfen.

    ### Demo B: Autokorrelation mit Einstellungen

    Spiele mit den Einstellungen und provoziere Oktavfehler. Der graue Bereich ist der erlaubte Suchbereich.
    """)
    return


@app.cell
def _(mo):
    f0_b = mo.ui.slider(70, 350, value=220, step=5, label="wahre F0 (Hz)", show_value=True)
    hauch_b = mo.ui.slider(0.0, 1.5, value=0.0, step=0.05, label="Hauch (Rauschen)", show_value=True)
    fenster_b = mo.ui.slider(5, 80, value=40, step=1, label="Fensterlänge (ms)", show_value=True)
    floor_b = mo.ui.slider(40, 200, value=75, step=5, label="pitch floor (Hz)", show_value=True)
    ceiling_b = mo.ui.slider(100, 600, value=150, step=10, label="pitch ceiling (Hz)", show_value=True)
    mo.vstack([mo.hstack([f0_b, hauch_b, fenster_b]), mo.hstack([floor_b, ceiling_b])])
    return ceiling_b, f0_b, fenster_b, floor_b, hauch_b


@app.cell
def _(SR, np):
    def autokorrelation(rahmen):
        """Normierte Autokorrelation eines Rahmens (Mittelwert abgezogen)."""
        rahmen = rahmen - np.mean(rahmen)
        n = len(rahmen)
        r = np.correlate(rahmen, rahmen, "full")[n - 1:]
        return r / max(r[0], 1e-12)

    def f0_autokorrelation(rahmen, floor, ceiling, sr=SR):
        """F0 aus dem höchsten Gipfel im Suchbereich, mit Parabel-Interpolation."""
        r = autokorrelation(rahmen)
        lo = max(int(np.floor(sr / ceiling)), 1)
        hi = min(int(np.ceil(sr / floor)), len(r) - 2)
        if hi <= lo:
            return np.nan, r, None
        k = lo + int(np.argmax(r[lo:hi + 1]))
        a, b, c = r[k - 1], r[k], r[k + 1]
        nenner = a - 2 * b + c
        versatz = 0.5 * (a - c) / nenner if abs(nenner) > 1e-12 else 0.0
        return sr / (k + versatz), r, k

    return autokorrelation, f0_autokorrelation


@app.cell
def _(
    FORMANTEN,
    SR,
    als_wav,
    ceiling_b,
    f0_autokorrelation,
    f0_b,
    fenster_b,
    floor_b,
    hauch_b,
    konstant,
    mo,
    np,
    plt,
    vokal,
):
    _x = vokal(konstant(f0_b.value, 0.6), FORMANTEN["a"], hauch=hauch_b.value, seed=4)
    _N = int(fenster_b.value / 1000 * SR)
    _rahmen = _x[4000:4000 + _N]
    _f0, _r, _k = f0_autokorrelation(_rahmen, floor_b.value, ceiling_b.value)
    _tau = np.arange(len(_r)) / SR * 1000

    _fig, _ax = plt.subplots(1, 1, figsize=(11, 3.8))
    _ax.plot(_tau, _r, color="tab:blue")
    _ax.axvspan(1000 / ceiling_b.value, 1000 / floor_b.value, color="gray", alpha=0.2, label="Suchbereich")
    for _m, _lab in [(0.5, "T0/2"), (1, "T0"), (2, "2·T0")]:
        _ax.axvline(_m * 1000 / f0_b.value, color="tab:green", ls="--", lw=1, alpha=0.7)
        _ax.text(_m * 1000 / f0_b.value, 1.02, _lab, color="tab:green", fontsize=8, ha="center")
    if _k is not None:
        _ax.plot(_tau[_k], _r[_k], "x", color="tab:red", ms=12, mew=2, label="gewählter Gipfel")
    _ax.set_xlim(0, max(30, 1000 / floor_b.value + 2))
    _ax.set_ylim(-1, 1.1)
    _ax.set_xlabel("Verschiebung tau (ms)")
    _ax.set_ylabel("r(tau) / r(0)")
    _ax.set_title(f"Autokorrelation über {fenster_b.value} ms")
    _ax.legend(fontsize=8, loc="lower right")
    plt.tight_layout()

    _verh = _f0 / f0_b.value if np.isfinite(_f0) else np.nan
    if not np.isfinite(_f0):
        _urteil = "Kein Ergebnis: Das Fenster ist kürzer als die längste erlaubte Periode."
    elif abs(_verh - 1) < 0.05:
        _urteil = "richtig"
    elif abs(_verh - 0.5) < 0.05:
        _urteil = "**Oktavfehler nach unten** (Halbierung)"
    elif abs(_verh - 2) < 0.1:
        _urteil = "**Oktavfehler nach oben** (Verdoppelung)"
    else:
        _urteil = "**falsch** (weder richtig noch eine saubere Oktave)"
    _perioden = fenster_b.value / (1000 / floor_b.value)
    mo.vstack([
        _fig,
        mo.md(
            f"Geschätzte F0: **{_f0:.1f} Hz** (wahr: {f0_b.value} Hz): {_urteil}.  \n"
            f"Das Fenster enthält **{_perioden:.1f} Perioden des pitch floor** "
            f"(Empfehlung nach Boersma, 1993: mindestens 3)."
        ),
        mo.audio(als_wav(_x)),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Probiere aus:**

    - Mit den Startwerten (F0 220 Hz, ceiling 150 Hz) entsteht sofort ein **Oktavfehler nach unten**: $T_0$
      liegt ausserhalb des grauen Bereichs, also gewinnt $2T_0$. Stelle das ceiling auf 500 Hz, und das
      Ergebnis stimmt.
    - Stelle F0 auf 90 Hz und den floor auf 120 Hz: **Oktavfehler nach oben** oder ein falscher Wert.
    - Verkürze das Fenster auf 8 ms bei F0 = 100 Hz: Das Fenster enthält weniger als eine Periode, der
      Vergleich mit der verschobenen Kopie funktioniert nicht mehr.
    - Drehe den Hauch hoch: Der Gipfel bei $T_0$ wird kleiner, aber er bleibt oft der höchste. Die
      Autokorrelation ist robuster gegen Rauschen als der Cepstrum-Gipfel aus Lektion 12, weil sie über
      viele Abtastwerte mittelt.

    ## 4. YIN: Unterschiede statt Übereinstimmung

    De Cheveigné und Kawahara (2002) haben die Autokorrelation in einigen Schritten verbessert und damit
    in ihrem Test die Fehlerrate gegenüber den besten damaligen Verfahren etwa **gedrittelt**. Der Name
    spielt auf Yin und Yang an: Autokorrelation und Differenz als zwei Seiten derselben Sache.

    **Schritt 1: Differenzfunktion.** Statt Produkte (Übereinstimmung) zu summieren, summiert YIN die
    quadrierten **Unterschiede**:

    $$d(\tau) = \sum_{n} \big(x[n] - x[n+\tau]\big)^2$$

    **In Worten:** Wie stark weicht das Signal von seiner um $\tau$ verschobenen Kopie ab? Bei der Periode
    ist die Abweichung fast null. Wir suchen also ein **Tal** statt eines Gipfels. Gegenüber der reinen
    Autokorrelation ist das unempfindlicher gegenüber Lautstärkeänderungen innerhalb des Fensters.

    **Schritt 2: Kumulative Normierung.** Problem: Bei $\tau = 0$ ist $d = 0$, und sehr kleine $\tau$ haben
    auch kleine Werte. YIN teilt deshalb jeden Wert durch den **Durchschnitt aller bisherigen Werte**:

    $$d'(\tau) = \frac{d(\tau)}{\frac{1}{\tau}\sum_{j=1}^{\tau} d(j)}, \qquad d'(0) = 1$$

    **In Worten:** "Ist das Tal hier deutlich tiefer als das, was ich bisher im Durchschnitt gesehen
    habe?" Dadurch startet die Kurve bei 1 und Täler werden vergleichbar.

    **Schritt 3: Schwelle (absolute threshold).** Nimm das **erste** Tal, das unter einer Schwelle liegt
    (typisch 0,1 bis 0,15), nicht das tiefste. Weil $T_0$ vor $2T_0$ kommt, verhindert das viele Oktavfehler
    nach unten.

    **Schritt 4: Feinarbeit.** Parabel-Interpolation für die genaue Lage und eine Suche in der Nähe nach
    einem noch besseren Wert.

    **pYIN** (Mauch & Dixon, 2014) macht daraus eine Wahrscheinlichkeitsrechnung: Statt einer Schwelle
    werden viele ausprobiert, jede liefert einen Kandidaten mit einer Wahrscheinlichkeit, und ein
    Hidden-Markov-Modell wählt den **glattesten plausiblen Pfad** über die Zeit. pYIN gibt zusätzlich für
    jeden Rahmen eine **Wahrscheinlichkeit für "stimmhaft"** aus. In librosa heisst die Funktion
    `librosa.pyin`.

    **Praat** (Boersma, 1993) nutzt ebenfalls die Autokorrelation, aber mit zwei Kniffen: Es teilt durch die
    Autokorrelation des Fensters selbst (damit der Gipfel bei $T_0$ nicht künstlich schrumpft), und es
    wählt über die ganze Äusserung den besten Pfad mit **Kosten für Oktavsprünge** (octave jump cost). Ein
    Sprung um den Faktor 2 muss also gut begründet sein.

    **Neuere Verfahren** wie CREPE (Kim et al., 2018) sind neuronale Netze, die direkt auf der Wellenform
    arbeiten und auf Musik mindestens so gut wie pYIN abschneiden. Für klinische Arbeit sind Praat und pYIN
    aber nach wie vor Standard, weil man ihr Verhalten versteht und die Einstellungen angeben kann.

    ### Demo C: Autokorrelation gegen YIN

    Links die Autokorrelation (Gipfel suchen), rechts die normierte YIN-Differenz $d'(\tau)$ (erstes Tal
    unter der Schwelle suchen). Der Regler **Grundton** schwächt die erste Harmonische, wie beim Telefon.
    """)
    return


@app.cell
def _(FORMANTEN, mo):
    f0_c = mo.ui.slider(70, 350, value=120, step=5, label="wahre F0 (Hz)", show_value=True)
    hauch_c = mo.ui.slider(0.0, 1.5, value=0.3, step=0.05, label="Hauch", show_value=True)
    grund_c = mo.ui.slider(0.0, 1.0, value=1.0, step=0.1, label="Stärke Grundton", show_value=True)
    schwelle_c = mo.ui.slider(0.02, 0.5, value=0.1, step=0.01, label="YIN-Schwelle", show_value=True)
    vokal_c = mo.ui.dropdown(list(FORMANTEN), value="u", label="Vokal")
    mo.vstack([mo.hstack([f0_c, hauch_c, grund_c]), mo.hstack([schwelle_c, vokal_c])])
    return f0_c, grund_c, hauch_c, schwelle_c, vokal_c


@app.cell
def _(SR, np):
    def yin_kurve(rahmen, tau_max):
        """Differenzfunktion d(tau) und kumulativ normierte d'(tau) nach de Cheveigné & Kawahara (2002)."""
        W = len(rahmen) - tau_max
        d = np.array([np.sum((rahmen[:W] - rahmen[t:t + W]) ** 2) for t in range(tau_max + 1)])
        dn = np.ones_like(d)
        summe = np.cumsum(d[1:])
        dn[1:] = d[1:] * np.arange(1, len(d)) / np.maximum(summe, 1e-12)
        return d, dn

    def f0_yin(rahmen, floor, ceiling, schwelle=0.1, sr=SR):
        tau_max = min(int(np.ceil(sr / floor)), len(rahmen) // 2)
        lo = max(int(np.floor(sr / ceiling)), 2)
        d, dn = yin_kurve(rahmen, tau_max)
        if tau_max <= lo + 1:
            return np.nan, dn, None
        unter = np.where(dn[lo:tau_max] < schwelle)[0]
        if len(unter):
            k = lo + int(unter[0])
            while k + 1 < tau_max and dn[k + 1] < dn[k]:
                k += 1  # bis zum Talboden weitergehen
        else:
            k = lo + int(np.argmin(dn[lo:tau_max]))  # Notlösung: tiefstes Tal
        a, b, c = dn[k - 1], dn[k], dn[min(k + 1, len(dn) - 1)]
        nenner = a - 2 * b + c
        versatz = 0.5 * (a - c) / nenner if abs(nenner) > 1e-12 else 0.0
        return sr / (k + versatz), dn, k

    return (f0_yin,)


@app.cell
def _(
    FORMANTEN,
    SR,
    als_wav,
    f0_autokorrelation,
    f0_c,
    f0_yin,
    grund_c,
    hauch_c,
    konstant,
    mo,
    np,
    plt,
    schwelle_c,
    vokal,
    vokal_c,
):
    _x = vokal(konstant(f0_c.value, 0.6), FORMANTEN[vokal_c.value], grundton=grund_c.value,
               hauch=hauch_c.value, seed=11)
    _N = int(0.050 * SR)
    _ergebnis_ak, _ergebnis_yin = [], []
    for _i, _start in enumerate(range(1000, len(_x) - _N - 1000, 160)):
        _ergebnis_ak.append(f0_autokorrelation(_x[_start:_start + _N], 60, 400)[0])
        _ergebnis_yin.append(f0_yin(_x[_start:_start + _N], 60, 400, schwelle_c.value)[0])
    _ergebnis_ak, _ergebnis_yin = np.array(_ergebnis_ak), np.array(_ergebnis_yin)

    _rahmen = _x[4000:4000 + _N]
    _f_ak, _r, _k_ak = f0_autokorrelation(_rahmen, 60, 400)
    _f_y, _dn, _k_y = f0_yin(_rahmen, 60, 400, schwelle_c.value)

    _fig, _ax = plt.subplots(1, 3, figsize=(13, 3.8))
    _tau_r = np.arange(len(_r)) / SR * 1000
    _ax[0].plot(_tau_r, _r, color="tab:blue")
    _ax[0].plot(_tau_r[_k_ak], _r[_k_ak], "x", color="tab:red", ms=12, mew=2)
    _ax[0].axvline(1000 / f0_c.value, color="tab:green", ls="--", lw=1)
    _ax[0].set_xlim(0, 20)
    _ax[0].set_title(f"Autokorrelation: {_f_ak:.1f} Hz")
    _ax[0].set_xlabel("tau (ms)")
    _tau_y = np.arange(len(_dn)) / SR * 1000
    _ax[1].plot(_tau_y, _dn, color="tab:purple")
    _ax[1].axhline(schwelle_c.value, color="gray", ls=":", label="Schwelle")
    if _k_y is not None:
        _ax[1].plot(_tau_y[_k_y], _dn[_k_y], "x", color="tab:red", ms=12, mew=2)
    _ax[1].axvline(1000 / f0_c.value, color="tab:green", ls="--", lw=1)
    _ax[1].set_xlim(0, 20)
    _ax[1].set_title(f"YIN d'(tau): {_f_y:.1f} Hz")
    _ax[1].set_xlabel("tau (ms)")
    _ax[1].legend(fontsize=8)
    _ax[2].hist([_ergebnis_ak / f0_c.value, _ergebnis_yin / f0_c.value], bins=np.linspace(0.3, 2.3, 41),
                label=["Autokorrelation", "YIN"], color=["tab:blue", "tab:purple"])
    _ax[2].set_xlabel("geschätzt / wahr (1 = richtig, 0,5 und 2 = Oktavfehler)")
    _ax[2].set_title("Alle Rahmen des Vokals")
    _ax[2].legend(fontsize=8)
    plt.tight_layout()

    def _quote(e):
        return 100 * np.mean(np.abs(e / f0_c.value - 1) > 0.05)

    mo.vstack([
        _fig,
        mo.md(
            f"Anteil grober Fehler (mehr als 5 Prozent daneben) über {len(_ergebnis_ak)} Rahmen: "
            f"Autokorrelation **{_quote(_ergebnis_ak):.0f} Prozent**, YIN **{_quote(_ergebnis_yin):.0f} Prozent**."
        ),
        mo.audio(als_wav(_x)),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Was du sehen solltest:**

    - Setze **Grundton** auf 0: Die erste Harmonische ist weg, trotzdem findet die Autokorrelation die
      richtige Periode. Das Signal wiederholt sich ja immer noch alle $T_0$. Das ist der fehlende Grundton aus
      Lektion 10, mit dem auch das Ohr klarkommt.
    - Stelle **Hauch** auf 1,2 (Vokal u): Das Tal bei $T_0$ ist durch das Rauschen nicht mehr tiefer als
      0,1. Kein Tal liegt unter der Schwelle, YIN fällt auf das **tiefste** Tal zurück, und das liegt oft bei
      $2T_0$. Im Histogramm erscheint ein Haufen bei 0,5: Oktavfehler nach unten. Erhöhe die Schwelle auf
      0,3 bis 0,4, und die Fehler verschwinden fast.
    - Stelle jetzt F0 auf 250 Hz, Vokal a, Hauch 1,0 und die Schwelle auf 0,5: Nun ist die Schwelle **zu
      grosszügig**, YIN nimmt zu früh ein flaches Tal, und die Fehler steigen wieder. Es gibt also keine
      Schwelle, die für alle Stimmen passt. Genau deshalb probiert **pYIN** viele Schwellen gleichzeitig und
      lässt den glattesten Pfad über die Zeit entscheiden (Mauch & Dixon, 2014).
    - **Ehrliche Anmerkung:** In dieser Demo schneidet die einfache Autokorrelation oft genauso gut oder
      besser ab als unser nacktes YIN. Das liegt an den idealisierten künstlichen Vokalen: Perioden sind
      exakt gleich, die Lautstärke ist konstant, und die gewöhnliche Autokorrelation bevorzugt durch die
      schrumpfende Überlappung von selbst kleine Verschiebungen, also $T_0$ vor $2T_0$. Den Vorteil von YIN
      haben de Cheveigné und Kawahara (2002) an **echter** Sprache gemessen, mit schwankender Lautstärke,
      wechselnder F0 und einem Laryngographen als Referenz. Eine Demo ist kein Wettbewerb unter echten
      Bedingungen.

    ## 5. Stimmhaft oder stimmlos? Und die F0-Kontur

    Ein F0-Verfahren liefert für **jeden** Rahmen eine Zahl, auch wenn gar keine Stimme da ist. Bei einem s
    oder beim Flüstern ist die Quelle **Rauschen** (turbulente Luft, Lektion 2 und 5), es gibt keine
    Periode und damit **keine F0**. Ein gutes Verfahren muss deshalb zuerst entscheiden: **stimmhaft oder
    stimmlos?** Hinweise dafür:

    - Höhe des Gipfels (Autokorrelation nahe 1) oder Tiefe des Tals (YIN $d'$ nahe 0): klare Periodizität,
    - Energie (RMS, Lektion 6): Stille hat keine F0,
    - Nulldurchgangsrate (ZCR, Lektion 6): hoch bei Rauschen.

    Praat nutzt eine **voicing threshold** (Standard 0,45) für die Gipfelhöhe; pYIN gibt eine
    Wahrscheinlichkeit aus. Stimmlose Rahmen werden als "keine Messung" (NaN) markiert, nicht als 0 Hz.

    ### Halbtöne statt Hertz

    Aus Lektion 11 weisst du: Das Ohr hört **Verhältnisse**. Ein Sprung von 100 auf 200 Hz klingt gleich
    gross wie von 200 auf 400 Hz (jeweils eine Oktave). Für die Sprechmelodie rechnet man deshalb in
    **Halbtönen** (englisch semitones, st) relativ zu einer Bezugsfrequenz $f_{ref}$:

    $$\text{st} = 12 \cdot \log_2\!\left(\frac{F_0}{f_{ref}}\right)$$

    **In Worten:** Wie viele Klaviertasten liegt $F_0$ über der Bezugsfrequenz? Eine Verdoppelung ergibt
    12 Halbtöne (eine Oktave). Als Bezug nimmt man oft 100 Hz oder den Mittelwert der Person.
    Hermes und van Gestel (1991) zeigten, dass Hörer Intonationsbewegungen bei Männern und Frauen auf einer
    logarithmischen oder ERB-ähnlichen Skala als gleich gross beurteilen, nicht in Hertz.

    **Warum das klinisch wichtig ist:** Eine Frau (210 Hz) und ein Mann (110 Hz) machen beide eine
    gleich lebhafte Melodie von plus minus 2 Halbtönen. In Hertz schwankt die Frau fast doppelt so stark.
    Wer die Standardabweichung in Hertz vergleicht, hält Männer für monotoner, nur weil ihre Stimme tiefer
    ist.

    ### Demo D: F0-Kontur einer Äusserung mit pYIN

    Die künstliche Äusserung besteht aus einem Vokal mit fallender Melodie, einem s (stimmlos) und einem
    Vokal mit steigender Melodie (wie eine Frage). Mit **Startfrequenz** wählst du, ob ein Mann oder eine
    Frau spricht. Stelle floor und ceiling absichtlich falsch ein und beobachte die Oktavfehler.
    """)
    return


@app.cell
def _(mo):
    start_d = mo.ui.slider(90, 260, value=120, step=5, label="Startfrequenz der Äusserung (Hz)", show_value=True)
    floor_d = mo.ui.slider(40, 200, value=60, step=5, label="fmin / pitch floor (Hz)", show_value=True)
    ceiling_d = mo.ui.slider(100, 600, value=400, step=10, label="fmax / pitch ceiling (Hz)", show_value=True)
    mo.vstack([start_d, mo.hstack([floor_d, ceiling_d])])
    return ceiling_d, floor_d, start_d


@app.cell
def _(FORMANTEN, SR, np, rauschen, start_d, vokal):
    def aeusserung(f_start, sr=SR):
        """Vokal a mit fallender F0, dann s, dann Vokal i mit steigender F0 (Frage)."""
        n1, n3 = int(0.6 * sr), int(0.6 * sr)
        k1 = f_start * 2 ** (np.linspace(2, -2, n1) / 12)   # von +2 auf -2 Halbtöne
        k3 = f_start * 2 ** (np.linspace(-2, 5, n3) / 12)   # Frage: steigt um 7 Halbtöne
        teil1 = vokal(k1, FORMANTEN["a"])
        teil2 = rauschen(0.25, 4000, 7800, 0.35, seed=2)
        teil3 = vokal(k3, FORMANTEN["i"])
        stille = np.zeros(int(0.1 * sr))
        x = np.concatenate([stille, teil1, teil2, teil3, stille])
        wahr = np.concatenate([np.full(len(stille), np.nan), k1, np.full(len(teil2), np.nan), k3,
                               np.full(len(stille), np.nan)])
        return x + 1e-4 * np.random.default_rng(5).standard_normal(len(x)), wahr

    satz, satz_wahr = aeusserung(start_d.value)
    return aeusserung, satz, satz_wahr


@app.cell
def _(SR, als_wav, ceiling_d, floor_d, librosa, mo, np, plt, satz, satz_wahr):
    _fmin, _fmax = floor_d.value, max(ceiling_d.value, floor_d.value + 20)
    _f0, _stimmhaft, _wkeit = librosa.pyin(satz, fmin=_fmin, fmax=_fmax, sr=SR, frame_length=1024,
                                           hop_length=160)
    _t = librosa.times_like(_f0, sr=SR, hop_length=160)
    _t_wahr = np.arange(len(satz)) / SR

    _fig, _ax = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    _ax[0].plot(_t_wahr, satz, color="gray", lw=0.5)
    _ax[0].set_title("Wellenform: a (fallend), s (stimmlos), i (steigend)")
    _ax[1].plot(_t_wahr, satz_wahr, color="tab:green", lw=4, alpha=0.4, label="wahre F0")
    _ax[1].plot(_t, _f0, ".", color="tab:red", ms=4, label="pYIN")
    _ax[1].axhline(_fmin, color="gray", ls=":", lw=1)
    _ax[1].axhline(_fmax, color="gray", ls=":", lw=1)
    _ax[1].set_ylabel("F0 (Hz)")
    _ax[1].set_title("F0-Kontur in Hertz (gepunktet: floor und ceiling)")
    _ax[1].legend(fontsize=8)
    _ax[2].plot(_t, _wkeit, color="tab:purple")
    _ax[2].set_ylim(0, 1.05)
    _ax[2].set_ylabel("P(stimmhaft)")
    _ax[2].set_xlabel("Zeit (s)")
    _ax[2].set_title("Wahrscheinlichkeit für stimmhaft: im s und in der Stille niedrig")
    plt.tight_layout()

    _gueltig = np.isfinite(_f0)
    _wahr_r = np.interp(_t, _t_wahr, np.nan_to_num(satz_wahr, nan=0))
    _vergleich = _gueltig & (_wahr_r > 0)
    _okt = np.mean(np.abs(np.log2(_f0[_vergleich] / _wahr_r[_vergleich])) > 0.5) * 100 if _vergleich.any() else 0
    _st = 12 * np.log2(_f0[_gueltig] / 100) if _gueltig.any() else np.array([np.nan])
    mo.vstack([
        _fig,
        mo.md(
            f"Stimmhafte Rahmen: **{_gueltig.sum()}** von {len(_f0)}. "
            f"Mittelwert **{np.nanmean(_f0):.0f} Hz**, Standardabweichung **{np.nanstd(_f0):.1f} Hz** "
            f"bzw. **{np.std(_st):.2f} Halbtöne**. "
            f"Anteil Oktavfehler: **{_okt:.0f} Prozent**."
        ),
        mo.audio(als_wav(satz)),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Probiere aus:**

    - Mit den Startwerten folgt die rote Kontur der grünen. Im s und in der Stille gibt es keine Punkte.
    - Startfrequenz 220 Hz (Frau) und ceiling 200 Hz: Teile der Kontur fallen eine Oktave nach unten.
    - Startfrequenz 120 Hz und floor 130 Hz: Die Kontur springt nach oben oder verschwindet.
    - Vergleiche Mann (120 Hz) und Frau (220 Hz) mit richtigen Einstellungen: Die Standardabweichung in
      **Hertz** ist bei der Frau viel grösser, in **Halbtönen** fast gleich. Die Melodie ist ja identisch.

    ## 6. Klinische Anwendung: F0 als Biomarker

    **Mittlere F0** hängt vor allem von Geschlecht, Alter und Kehlkopfgrösse ab und ist deshalb allein ein
    schwacher Krankheitsmarker. Wenn überhaupt, vergleicht man mit alters- und geschlechtsspezifischen
    Normwerten (Nishio & Niimi, 2008).

    **F0-Variabilität** ist viel interessanter. Sie misst, wie lebhaft die Sprechmelodie ist. Üblich ist
    die **Standardabweichung von F0 in Halbtönen** über einen gelesenen Text oder einen Monolog. Eine
    kleine Standardabweichung heisst **Monotonie** (englisch monopitch).

    - **Parkinson:** Rusz et al. (2011) untersuchten 46 tschechische Sprecher, davon 23 mit früher,
      noch unbehandelter Parkinson-Krankheit. Unter 19 akustischen Massen trennte die **F0-Variation** in
      Monolog und gelesenem Text gesunde und erkrankte Personen am besten; insgesamt zeigten 78 Prozent der
      Erkrankten eine Auffälligkeit der Stimme. Eine Fallstudie mit Fernsehaufnahmen über 11 Jahre fand
      eine abnehmende F0-Variabilität schon etwa **5 Jahre vor der Diagnose** (Harel, Cannizzaro & Snyder,
      2004). Das ist nur eine einzige Person, aber es zeigt, warum Stimme als Frühmarker gilt.
    - **Depression:** In der Übersicht von Cummins et al. (2015) gehören eine geringere F0-Variabilität und
      ein eingeengter Tonhöhenumfang zu den am häufigsten berichteten Veränderungen ("flache" Stimme).
      Mundt et al. (2012) zeigten bei 105 Personen, dass sich akustische Sprachmerkmale aus automatischen
      Telefonaufnahmen mit dem Ansprechen auf die Behandlung veränderten.
    - **Warum Halbtöne?** Weil sonst Geschlecht und mittlere Stimmlage das Ergebnis verzerren (Demo D und
      Demo E). Wenn in einer Studie die Patientengruppe mehr Männer enthält, sieht sie in Hertz monotoner aus,
      auch wenn sie es nicht ist.
    - **Messfehler als Falle:** Ein einziger Oktavfehler (110 statt 220 Hz) ist ein Sprung von 12 Halbtönen.
      Schon wenige solcher Rahmen blähen die Standardabweichung auf und lassen eine monotone Stimme lebhaft
      erscheinen. Bei behauchten oder rauen Stimmen, also genau bei Patienten, passieren Oktavfehler häufiger.
      Deshalb: Einstellungen pro Person anpassen, Kontur ansehen, Ausreisser prüfen.
    - Auch **Jitter** (Lektion 15) beruht auf F0, und zwar Periode für Periode. Was hier schiefgeht, geht dort
      erst recht schief.

    ### Demo E: Monotonie in Hertz und in Halbtönen

    Zwei künstliche Sprecher, ein Mann und eine Frau, sprechen mit **genau derselben** Melodie in Halbtönen.
    Mit dem Regler stellst du ein, wie lebhaft. Mit **Oktavfehler** baust du ein paar falsch halbierte
    Rahmen ein, wie sie ein schlecht eingestellter Tracker liefert.
    """)
    return


@app.cell
def _(mo):
    umfang_e = mo.ui.slider(0.5, 6.0, value=2.0, step=0.25, label="Melodieumfang (Standardabweichung, Halbtöne)",
                            show_value=True)
    fehler_e = mo.ui.slider(0, 10, value=0, step=1, label="Oktavfehler (Prozent der Rahmen)", show_value=True)
    mo.hstack([umfang_e, fehler_e])
    return fehler_e, umfang_e


@app.cell
def _(fehler_e, mo, np, plt, umfang_e):
    _rng = np.random.default_rng(1)
    _n = 300  # 3 Sekunden mit 10 ms Schritt
    # glatte Melodie: Summe langsamer Wellen, auf die gewählte Standardabweichung skaliert
    _melodie = sum(np.sin(2 * np.pi * _f * np.arange(_n) / 100 + _p)
                   for _f, _p in [(0.4, 0.3), (0.9, 1.1), (1.7, 2.0)])
    _melodie = _melodie / np.std(_melodie) * umfang_e.value
    _fehler = _rng.random(_n) < fehler_e.value / 100
    _ergebnis = {}
    for _name, _mittel in [("Mann", 115.0), ("Frau", 215.0)]:
        _f0 = _mittel * 2 ** (_melodie / 12)
        _f0 = np.where(_fehler, _f0 / 2, _f0)
        _ergebnis[_name] = _f0

    _fig, _ax = plt.subplots(1, 2, figsize=(12, 3.8))
    _t = np.arange(_n) / 100
    for _name, _farbe in [("Mann", "tab:blue"), ("Frau", "tab:red")]:
        _ax[0].plot(_t, _ergebnis[_name], color=_farbe, label=_name)
        _ax[1].plot(_t, 12 * np.log2(_ergebnis[_name] / np.median(_ergebnis[_name])), color=_farbe, label=_name)
    _ax[0].set_title("F0 in Hertz")
    _ax[0].set_ylabel("Hz")
    _ax[1].set_title("F0 in Halbtönen relativ zum eigenen Median")
    _ax[1].set_ylabel("st")
    for _a in _ax:
        _a.set_xlabel("Zeit (s)")
        _a.legend(fontsize=8)
    plt.tight_layout()

    def _sd_st(f):
        return np.std(12 * np.log2(f / np.median(f)))

    mo.vstack([
        _fig,
        mo.md(
            "| | Standardabweichung in Hz | Standardabweichung in Halbtönen |\n|---|---|---|\n"
            f"| Mann | {np.std(_ergebnis['Mann']):.1f} | {_sd_st(_ergebnis['Mann']):.2f} |\n"
            f"| Frau | {np.std(_ergebnis['Frau']):.1f} | {_sd_st(_ergebnis['Frau']):.2f} |\n\n"
            f"Eingestellt waren **{umfang_e.value} Halbtöne** für beide."
        ),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Was du sehen solltest:** Ohne Oktavfehler ist die Standardabweichung in Halbtönen für beide gleich,
    in Hertz bei der Frau fast doppelt so gross. Schon **3 Prozent** Oktavfehler verdoppeln oder
    verdreifachen die gemessene Variabilität bei einem eher monotonen Sprecher (Umfang 1 Halbton). Eine
    Messung, die "lebhafte Melodie" meldet, kann also einfach "schlecht eingestellter Tracker" bedeuten.

    ## 7. Wichtige Zahlen und Faustregeln

    | Grösse | Wert |
    |---|---|
    | Zusammenhang | $F_0 = 1/T_0$; 100 Hz = 10 ms, 200 Hz = 5 ms |
    | mittlere F0 Erwachsene | Männer etwa 100 bis 130 Hz, Frauen etwa 190 bis 230 Hz, Kinder 250 bis 400 Hz |
    | pitch floor / ceiling | Männer etwa 60 bis 75 / 300 Hz, Frauen etwa 100 / 500 Hz |
    | Fensterlänge | mindestens 3 Perioden des floor: 75 Hz ergibt 40 ms (Boersma, 1993) |
    | Lag-Auflösung | 1 Abtastwert = 0,0625 ms bei 16 kHz; Interpolation nötig |
    | YIN-Schwelle | etwa 0,1 bis 0,15 |
    | Praat voicing threshold | 0,45 (Standard) |
    | Halbtöne | $12 \cdot \log_2(F_0 / f_{ref})$; Oktave = 12 Halbtöne; Faktor 2 = 12 st |
    | Oktavfehler | Faktor 0,5 oder 2, entspricht minus oder plus 12 Halbtönen |
    | Monotonie-Mass | Standardabweichung von F0 in Halbtönen über Text oder Monolog |

    ## 8. Typische Fehler und Missverständnisse

    - **"F0 ist die tiefste Frequenz mit Energie im Spektrum."** Nein. Beim Telefon fehlt der Grundton,
      F0 ist trotzdem da. F0 ist die **Wiederholrate**, nicht ein Gipfel im Spektrum.
    - **"F0 und Tonhöhe sind dasselbe."** F0 ist gemessen, Tonhöhe gehört. Meist passen sie, aber nicht immer.
    - **"Ein s hat eine sehr hohe F0."** Nein. Ein s hat **keine** F0. Die Quelle ist Rauschen (Lektion 2, 5).
      Ein hoher Wert in der Kontur beim s ist ein Messfehler. Genauso beim Flüstern.
    - **Standardeinstellungen blind übernehmen:** Praats Standard (75 bis 600 Hz bzw. je nach Version
      500 Hz) passt nicht zu jeder Stimme. Zu enge Grenzen erzeugen Oktavfehler.
    - **Stimmlose Rahmen als 0 Hz mitteln:** Das zieht den Mittelwert nach unten. Immer als "fehlt" (NaN)
      behandeln.
    - **F0-Variabilität in Hertz zwischen Männern und Frauen vergleichen:** Halbtöne verwenden.
    - **Oktavfehler nicht prüfen:** Ein paar Ausreisser verfälschen Standardabweichung und Jitter stark.
    - **Fenster zu kurz für tiefe Stimmen:** Bei 60 Hz und 25 ms passt nicht einmal eine Periode und
      eine halbe ins Fenster (Lektion 8, Frage 3).

    ## 9. Bezug zu anderen Lektionen und zur Klinik

    - **Lektion 2:** Quelle-Filter-Modell. Heute messen wir die Quelle (Schwingung der Stimmlippen).
    - **Lektion 3:** Abtastung begrenzt die Zeitauflösung der Periode; dasselbe Rundungsproblem wie beim
      Jitter.
    - **Lektion 5 und 6:** Stimmhaft gegen stimmlos, RMS und ZCR als Hilfe für die Voicing-Entscheidung.
    - **Lektion 7:** Autokorrelation nutzt "multiplizieren und aufsummieren" wie die Testwelle.
    - **Lektion 8:** Fensterlänge mindestens drei Perioden; Kompromiss Zeit gegen Frequenz.
    - **Lektion 10:** Fehlender Grundton beim Telefon.
    - **Lektion 11:** Halbtöne als logarithmische Skala, wie Mel und ERB (Hermes & van Gestel, 1991).
    - **Lektion 12:** Cepstrum-F0 (Noll, 1967) als erster Weg; heute robustere Verfahren.
    - **Ausblick:** Lektion 15 (Jitter, Shimmer, HNR bauen auf F0 auf), Lektion 16 (Prosodie: Intonation,
      Sprechrate, Pausen), Lektion 18 (F0-Merkmale in eGeMAPS), Lektion 19 (F0 mit Praat und parselmouth).

    **Sprache als Biomarker:** F0-Variabilität in Halbtönen ist eines der robustesten Stimmzeichen bei früher
    Parkinson-Krankheit (Rusz et al., 2011; Harel et al., 2004) und bei Depression (Cummins et al., 2015;
    Mundt et al., 2012). Sie ist aber nur so gut wie die F0-Messung darunter: passende Einstellungen pro
    Person, Kontrolle auf Oktavfehler, Halbtöne statt Hertz, gleiche Sprechaufgabe für alle.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 10. Übung: Dein eigener F0-Tracker

    Gegeben ist die Äusserung `satz_uebung` (Männerstimme, 120 Hz Start, a fallend, s, i steigend).
    Schreibe die Funktion `mein_f0(rahmen, floor, ceiling)`:

    1. Mittelwert des Rahmens abziehen.
    2. Autokorrelation berechnen: `np.correlate(rahmen, rahmen, "full")[len(rahmen) - 1:]`, durch den
       ersten Wert teilen.
    3. Suchbereich in Abtastwerten: `lo = int(SR / ceiling)`, `hi = int(SR / floor)`.
    4. Index `k` des höchsten Wertes zwischen `lo` und `hi` finden.
    5. **Stimmhaft-Entscheidung:** Ist der Gipfel `r[k]` kleiner als 0,5, gib `np.nan` zurück
       (keine klare Periode), sonst `SR / k`.

    Danach läuft die Zelle über alle Rahmen (40 ms, Schritt 10 ms) und berechnet die
    **Standardabweichung in Halbtönen** (Bezug 100 Hz). Prüfe: Bekommt das s NaN? Wie nah liegst du an
    pYIN?

    **Bonus:** Setze `ceiling` auf 100 Hz. Was passiert mit der Kontur, mit der Zahl der stimmhaften
    Rahmen und mit der Standardabweichung in Halbtönen? Erkläre, warum sich die mittlere F0 stark ändert,
    die Standardabweichung aber kaum.
    """)
    return


@app.cell
def _(aeusserung):
    satz_uebung, satz_uebung_wahr = aeusserung(120)
    return (satz_uebung,)


@app.cell
def _(SR, librosa, mo, np, plt, satz_uebung):
    # DEINE LÖSUNG
    def mein_f0(rahmen, floor, ceiling):
        return None  # hier ausfüllen

    _N, _hop = int(0.040 * SR), 160
    _werte = []
    for _s in range(0, len(satz_uebung) - _N, _hop):
        _werte.append(mein_f0(satz_uebung[_s:_s + _N], 60, 400))

    if any(w is None for w in _werte):
        _ausgabe = mo.md("*Noch nicht ausgefüllt.*")
    else:
        _werte = np.array(_werte, dtype=float)
        _ref, _, _ = librosa.pyin(satz_uebung, fmin=60, fmax=400, sr=SR, frame_length=1024, hop_length=160)
        _fig, _ax = plt.subplots(figsize=(11, 3.5))
        _ax.plot(np.arange(len(_ref)) * _hop / SR, _ref, ".", color="gray", label="pYIN (Referenz)")
        _ax.plot((np.arange(len(_werte)) * _hop + _N / 2) / SR, _werte, ".", color="tab:red", label="dein Tracker")
        _ax.set_xlabel("Zeit (s)")
        _ax.set_ylabel("F0 (Hz)")
        _ax.legend(fontsize=8)
        plt.tight_layout()
        _st = 12 * np.log2(_werte[np.isfinite(_werte)] / 100)
        _ausgabe = mo.vstack([
            _fig,
            mo.md(f"Stimmhafte Rahmen: **{np.isfinite(_werte).sum()}** von {len(_werte)}. "
                  f"Standardabweichung: **{np.std(_st):.2f} Halbtöne** "
                  f"(pYIN: {np.nanstd(12 * np.log2(_ref / 100)):.2f})."),
        ])
    _ausgabe
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion({
        "Lösung anzeigen": mo.md(r"""
```python
def mein_f0(rahmen, floor, ceiling):
    rahmen = rahmen - np.mean(rahmen)
    n = len(rahmen)
    r = np.correlate(rahmen, rahmen, "full")[n - 1:]
    if r[0] <= 0:
        return np.nan            # absolute Stille
    r = r / r[0]
    lo = int(SR / ceiling)
    hi = min(int(SR / floor), n - 1)
    k = lo + int(np.argmax(r[lo:hi + 1]))
    if r[k] < 0.5:
        return np.nan            # keine klare Periode: stimmlos oder Stille
    return SR / k
```

**Bonus, Erklärung:** Mit `ceiling = 100` liegt die wahre Periode (etwa 7 bis 10 ms bei 100 bis 140 Hz)
grösstenteils **ausserhalb** des Suchbereichs, der jetzt erst bei 10 ms beginnt. Der Tracker nimmt den
nächsten passenden Gipfel, also $2T_0$: Die ganze Kontur liegt eine Oktave zu tief (Median etwa 65 statt
etwa 124 Hz). Ausserdem werden weniger Rahmen als stimmhaft erkannt, weil der Gipfel bei $2T_0$ niedriger
ist als der bei $T_0$ und öfter unter 0,5 fällt.

Die Standardabweichung in Halbtönen ändert sich dagegen **wenig** (in unserem Test sogar etwas kleiner).
Warum? Wenn **jeder** Rahmen gleich falsch ist (alle halbiert), verschiebt sich die Kontur in Halbtönen nur
um minus 12, und eine Verschiebung ändert die Streuung nicht. Gefährlich wird es, wenn der Tracker
**hin und her springt**, also manche Rahmen richtig und manche halbiert sind (Demo E). Dann kommt jedes Mal
ein Sprung von 12 Halbtönen dazu, und die Standardabweichung explodiert. Merke: Ein konstanter Oktavfehler
verfälscht vor allem die **mittlere F0**, ein springender vor allem die **Variabilität**.
""")
    })
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 11. Verständnisfragen

    Beantworte jede Frage **in eigenen Worten** und kopiere die Antworten danach in den Chat.

    **Frage 1.** Erkläre einem Kollegen ohne Technikhintergrund mit einer **eigenen** Analogie (nicht
    Tapete), wie die Autokorrelation die Grundfrequenz findet. Erkläre dabei auch, warum das Verfahren
    manchmal genau die Hälfte der wahren F0 meldet.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_1 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_1, mo.accordion({"Hinweis": mo.md(
        "Denke an etwas im Alltag, das sich regelmässig wiederholt und bei dem man prüft, nach welchem "
        "Abstand es wieder 'passt'. Passt es nach zwei Wiederholungen auch? Was müsste passieren, damit "
        "der zweite Treffer besser aussieht als der erste? Demo A und B helfen."
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Frage 2.** Eine Studie vergleicht die F0-Standardabweichung in **Hertz** zwischen einer
    Parkinson-Gruppe (überwiegend Männer) und einer Kontrollgruppe (überwiegend Frauen) und findet die
    Patienten "monotoner". Zudem wurde Praat für alle mit denselben Einstellungen (floor 75 Hz, ceiling
    150 Hz) benutzt. Warum ist das Ergebnis fragwürdig? Nenne beide Probleme und was du anders machen
    würdest.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_2 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_2, mo.accordion({"Hinweis": mo.md(
        "Wie hört das Ohr Tonhöhenschritte: als Differenz oder als Verhältnis (Lektion 11)? Wo liegt die "
        "F0 einer typischen Frau, und was passiert, wenn das ceiling darunter liegt? Wie wirkt sich ein "
        "Sprung um eine Oktave auf eine Standardabweichung aus? Probiere Demo D und E."
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Frage 3.** Ein F0-Tracker ohne Stimmhaft-Entscheidung liefert beim Wort "Sonne" für das s einen Wert
    von 3800 Hz und beim Flüstern von "Hallo" eine unruhige Kontur um 400 Hz. Was ist an diesen Werten
    falsch? Erkläre mit dem Quelle-Filter-Modell, woher beim s und beim Flüstern die Energie kommt und warum
    es dort keine F0 geben kann. Was würde mit der mittleren F0 der Person passieren, wenn man diese Werte
    mitrechnet?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_3 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_3, mo.accordion({"Hinweis": mo.md(
        "F0 ist eine Wiederholrate. Wiederholt sich Rauschen? Was schwingt beim Flüstern, und was nicht "
        "(Lektion 2 und 5)? Ein Filter formt Klang, erzeugt aber keinen. Schau in Demo D, was pYIN im s macht."
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Literatur

    - Baken, R. J., & Orlikoff, R. F. (2000). *Clinical Measurement of Speech and Voice* (2. Aufl.). San Diego: Singular.
    - Boersma, P. (1993). Accurate short-term analysis of the fundamental frequency and the harmonics-to-noise ratio of a sampled sound. *Proceedings of the Institute of Phonetic Sciences, University of Amsterdam, 17*, 97 bis 110.
    - Cummins, N., Scherer, S., Krajewski, J., Schnieder, S., Epps, J., & Quatieri, T. F. (2015). A review of depression and suicide risk assessment using speech analysis. *Speech Communication, 71*, 10 bis 49.
    - de Cheveigné, A., & Kawahara, H. (2002). YIN, a fundamental frequency estimator for speech and music. *Journal of the Acoustical Society of America, 111*(4), 1917 bis 1930. doi:10.1121/1.1458024
    - Harel, B., Cannizzaro, M., & Snyder, P. J. (2004). Variability in fundamental frequency during speech in prodromal and incipient Parkinson's disease: A longitudinal case study. *Brain and Cognition, 56*(1), 24 bis 29. doi:10.1016/j.bandc.2004.05.002
    - Hermes, D. J., & van Gestel, J. C. (1991). The frequency scale of speech intonation. *Journal of the Acoustical Society of America, 90*(1), 97 bis 102.
    - Kim, J. W., Salamon, J., Li, P., & Bello, J. P. (2018). CREPE: A convolutional representation for pitch estimation. *IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)*, 161 bis 165. doi:10.1109/ICASSP.2018.8461329
    - Mauch, M., & Dixon, S. (2014). pYIN: A fundamental frequency estimator using probabilistic threshold distributions. *IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)*, 659 bis 663. doi:10.1109/ICASSP.2014.6853678
    - McFee, B., Raffel, C., Liang, D., et al. (2015). librosa: Audio and music signal analysis in Python. *Proceedings of the 14th Python in Science Conference*, 18 bis 25.
    - Mundt, J. C., Vogel, A. P., Feltner, D. E., & Lenderking, W. R. (2012). Vocal acoustic biomarkers of depression severity and treatment response. *Biological Psychiatry, 72*(7), 580 bis 587. doi:10.1016/j.biopsych.2012.03.015
    - Nishio, M., & Niimi, S. (2008). Changes in speaking fundamental frequency characteristics with aging. *Folia Phoniatrica et Logopaedica, 60*(3), 120 bis 127. doi:10.1159/000118510
    - Noll, A. M. (1967). Cepstrum pitch determination. *Journal of the Acoustical Society of America, 41*(2), 293 bis 309.
    - Peterson, G. E., & Barney, H. L. (1952). Control methods used in a study of the vowels. *Journal of the Acoustical Society of America, 24*(2), 175 bis 184.
    - Rabiner, L. R. (1977). On the use of autocorrelation analysis for pitch detection. *IEEE Transactions on Acoustics, Speech, and Signal Processing, 25*(1), 24 bis 33.
    - Rusz, J., Cmejla, R., Ruzickova, H., & Ruzicka, E. (2011). Quantitative acoustic measurements for characterization of speech and voice disorders in early untreated Parkinson's disease. *Journal of the Acoustical Society of America, 129*(1), 350 bis 367. doi:10.1121/1.3514381
    - Titze, I. R. (1994). *Principles of Voice Production.* Englewood Cliffs: Prentice Hall.
    """)
    return


if __name__ == "__main__":
    app.run()
