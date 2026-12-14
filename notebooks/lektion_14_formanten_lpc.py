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
    from scipy.signal import freqz, lfilter

    # Chrome kennt den WAV-Namen von Python 3.14 nicht. Ohne diese Zeile bleiben die Töne stumm.
    mimetypes.add_type("audio/wav", ".wav")

    return freqz, io, lfilter, librosa, mo, np, plt, wavfile


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lektion 14: Formanten und lineare Prädiktion (LPC)

    *Modul 3: Sprachmerkmale*

    **Rückblick:** In Lektion 13 haben wir die **Quelle** gemessen: die Grundfrequenz F0, gefunden über
    die Autokorrelation (Signal mit einer verschobenen Kopie von sich selbst vergleichen) und über YIN.
    Heute wechseln wir zum **Filter**: Wo liegen die Resonanzen des Vokaltrakts, die **Formanten**, und wie
    misst man sie zuverlässig?

    ## Lernziele

    Nach dieser Lektion kannst du

    1. in eigenen Worten erklären, was **lineare Prädiktion** ist: den nächsten Abtastwert aus den
       vorherigen vorhersagen (Atal & Hanauer, 1971; Makhoul, 1975),
    2. begründen, warum der **Vorhersagefehler** die Quelle und die **Koeffizienten** den Filter verraten,
    3. aus den LPC-Koeffizienten **Formanten** bestimmen (Pole, Frequenz, Bandbreite) und die
       **Ordnung** mit der Faustregel $2 + f_s/1000$ wählen,
    4. erkennen, warum LPC bei **hohen Stimmen** (Frauen, Kinder) systematische Fehler macht
       (Vallabha & Tuller, 2002),
    5. das **Vokaldreieck** aus F1 und F2 aufbauen und erklären, warum **Vokalraumfläche (VSA)**,
       **FCR** und **VAI** als Biomarker für Artikulation bei Parkinson dienen
       (Sapir et al., 2010; Skodda et al., 2011; Rusz et al., 2013).
    """)
    return


@app.cell
def _(io, lfilter, librosa, np, wavfile):
    SR = 16000

    # Formanten F1 bis F4 nach Peterson & Barney (1952)
    FORMANTEN = {
        "a": (730, 1090, 2440, 3400),
        "i": (270, 2290, 3010, 3600),
        "u": (300, 870, 2240, 3300),
    }
    FORMANTEN_FRAU = {
        "a": (850, 1220, 2810, 3900),
        "i": (310, 2790, 3310, 4100),
        "u": (370, 950, 2670, 3800),
    }

    def als_wav(x, sr=SR):
        puffer = io.BytesIO()
        x = x / max(np.max(np.abs(x)), 1e-9) * 0.8
        wavfile.write(puffer, sr, (x * 32767).astype(np.int16))
        return puffer.getvalue()

    def resonanz(x, fm, bw=90, sr=SR):
        """Eine Resonanz (ein Formant) als Filter mit zwei Polen."""
        r = np.exp(-np.pi * bw / sr)
        th = 2 * np.pi * fm / sr
        return lfilter([1 - r], [1, -2 * r * np.cos(th), r * r], x)

    def quelle(f0, n, hauch=0.0, seed=0, sr=SR):
        """Stimmlippen: Harmonische k*F0 mit Amplitude 1/k (Lektion 2), optional Hauch."""
        phase = np.arange(n) * f0 / sr
        q = np.zeros(n)
        for k in range(1, int((sr / 2) / f0) + 1):
            q += np.cos(2 * np.pi * k * phase) / k
        q = q / np.std(q)
        return q + hauch * np.random.default_rng(seed).standard_normal(n)

    def vokal(f0, formanten, dauer=0.5, gefluestert=False, hauch=0.0, seed=0, sr=SR):
        """Quelle durch die Formantfilter schicken. Geflüstert: Quelle ist Rauschen, keine F0."""
        n = int(dauer * sr)
        if gefluestert:
            x = np.random.default_rng(seed).standard_normal(n)
        else:
            x = quelle(f0, n, hauch, seed, sr)
        for fm in formanten:
            x = resonanz(x, fm)
        x = x / np.max(np.abs(x))
        rampe = np.minimum(1, np.minimum(np.arange(n), n - np.arange(n)) / (0.01 * sr))
        return x * rampe

    def lpc_analyse(rahmen, ordnung, pre=0.97, sr=SR):
        """LPC nach Burg (librosa), danach Pole in Formanten umrechnen.
        Gibt Koeffizienten a, Formantfrequenzen und Bandbreiten zurück (nach Frequenz sortiert)."""
        y = lfilter([1, -pre], [1], rahmen) if pre > 0 else rahmen.copy()
        y = y * np.hamming(len(y))
        a = librosa.lpc(y, order=ordnung)
        pole = np.roots(a)
        pole = pole[np.imag(pole) > 0]                    # jede Resonanz erscheint als Paar, eine Hälfte genügt
        f = np.angle(pole) * sr / (2 * np.pi)              # Winkel des Pols -> Frequenz
        b = -np.log(np.abs(pole)) * sr / np.pi             # Abstand zum Kreis -> Bandbreite
        ordnung_idx = np.argsort(f)
        return a, f[ordnung_idx], b[ordnung_idx], pole[ordnung_idx]

    def formanten_aus(f, b, fmin=90, bmax=400):
        """Nur schmale Resonanzen oberhalb von fmin zählen als Formanten (übliche Praxis)."""
        ok = (f > fmin) & (b < bmax)
        return f[ok], b[ok]

    return (
        FORMANTEN,
        FORMANTEN_FRAU,
        SR,
        als_wav,
        formanten_aus,
        lpc_analyse,
        vokal,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Was sind Formanten noch einmal?

    Aus Lektion 2 kennst du das **Quelle-Filter-Modell** (Fant, 1960): Die Stimmlippen erzeugen einen
    Klang mit vielen **Harmonischen** (Vielfache von F0), und der Vokaltrakt (Rachen, Mund, Lippen) wirkt
    als **Filter**, der manche Frequenzbereiche verstärkt. Diese verstärkten Bereiche heissen **Formanten**:
    F1, F2, F3 und so weiter. In Lektion 9 hast du sie im Spektrogramm als dunkle, breite Bänder gesehen.

    **Wichtigste Unterscheidung der ganzen Lektion:** Harmonische gehören zur **Quelle**, Formanten zum
    **Filter**. Die Harmonischen liegen wie Zaunlatten im Abstand F0 nebeneinander. Die Formanten sind die
    **Hügel der Hüllkurve**, die festlegt, wie hoch jede Latte ist. Ändert jemand die Tonhöhe, rücken die
    Latten zusammen oder auseinander, die Hügel bleiben. Ändert jemand den Vokal (a zu i), verschieben sich
    die Hügel, die Latten bleiben.

    Was die Formanten verraten (Peterson & Barney, 1952; Ladefoged & Johnson, 2014):

    - **F1** hängt vor allem von der **Mundöffnung** ab: offener Mund (a) ergibt hohes F1 (etwa 700 Hz),
      geschlossener Mund (i, u) tiefes F1 (etwa 300 Hz).
    - **F2** hängt vor allem von der **Zungenposition vorne oder hinten** ab: Zunge vorne (i) ergibt hohes F2
      (etwa 2300 Hz), Zunge hinten (u) tiefes F2 (etwa 900 Hz).

    > **Alltagsbeispiel:** Wenn du beim Zahnarzt mit weit offenem Mund sprechen sollst, klingt jedes Wort
    > nach "a". Der Kiefer ist festgelegt, F1 bleibt hoch, und die Vokale lassen sich kaum unterscheiden.
    > Genau diese Fähigkeit, Vokale weit auseinanderzuhalten, messen wir am Ende der Lektion klinisch.

    **Zwei Wege zur Hüllkurve.** In Lektion 12 hast du den ersten Weg kennengelernt: Cepstrum berechnen,
    die schnellen Rillen (Harmonische) mit dem **Lifter** wegschneiden, und übrig bleibt die glatte
    Hüllkurve. Heute lernst du den zweiten, in der Praxis für Formanten wichtigeren Weg: die **lineare
    Prädiktion** (englisch linear predictive coding, **LPC**). Praat benutzt sie, wenn du "To Formant
    (burg)" anklickst.

    ## 2. Die Idee: den nächsten Abtastwert vorhersagen

    > **Analogie: die Schaukel.** Stell dir ein Kind auf einer Schaukel vor. Wenn du die letzten paar
    > Positionen der Schaukel kennst, kannst du ziemlich genau sagen, wo sie im nächsten Augenblick ist. Eine
    > Schaukel schwingt nach eigenen Regeln, die durch ihre Bauart (Länge der Ketten) festgelegt sind.
    > **Nur in einem Moment liegst du daneben: wenn jemand anschubst.** Der Anschub kommt von aussen, den
    > kann man aus der Vergangenheit nicht vorhersagen.

    Bei der Stimme ist der Vokaltrakt die Schaukel (er "klingt nach" mit seinen Resonanzen), und die
    Stimmlippen geben bei jeder Periode einen Anschub. Die **lineare Prädiktion** sagt jeden Abtastwert
    als gewichtete Summe der $p$ vorherigen voraus:

    $$\hat{x}[n] = -\sum_{k=1}^{p} a_k \, x[n-k]$$

    **In Worten:** Der geschätzte nächste Wert $\hat{x}[n]$ ist eine Mischung aus den letzten $p$ Werten.
    Jeder alte Wert bekommt ein eigenes Gewicht $a_k$. Das Minuszeichen ist nur eine Schreibkonvention.
    $p$ heisst **Ordnung** und sagt, wie weit wir zurückschauen.

    Die Gewichte $a_k$ werden so gewählt, dass der **Vorhersagefehler**

    $$e[n] = x[n] - \hat{x}[n]$$

    über den ganzen Rahmen **möglichst klein** wird (kleinste Quadrate, genau wie eine Ausgleichsgerade,
    nur mit $p$ Gewichten). Das Rechenverfahren dafür nutzt, Überraschung, die **Autokorrelation** aus
    Lektion 13 (Autokorrelationsmethode mit dem Levinson-Durbin-Verfahren; Makhoul, 1975). Praat und
    librosa verwenden eine Variante namens **Burg-Verfahren**, die auch bei kurzen Rahmen stabile
    Ergebnisse liefert (Burg, 1975).

    **Das Schöne daran: LPC trennt Quelle und Filter von selbst.**

    - Die **Gewichte** $a_k$ beschreiben, wie die Schaukel von selbst schwingt, also den **Filter**
      (Vokaltrakt).
    - Der **Vorhersagefehler** $e[n]$ ist das, was nicht vorhersagbar war: die **Anschübe**, also die
      **Quelle**. Bei stimmhafter Sprache sieht er aus wie ein Pulszug mit einem Puls pro Periode.

    Atal und Hanauer (1971) haben genau so Sprache analysiert und wieder synthetisiert: Gewichte plus
    Pulszug (oder Rauschen) ergaben verständliche Sprache. Das Prinzip steckt bis heute in Mobilfunk-Codecs.

    ### Demo A: Vorhersagen und Fehler

    Oben siehst du einen Ausschnitt eines Vokals (schwarz) und die LPC-Vorhersage (orange). Unten den
    Vorhersagefehler. Erhöhe die Ordnung langsam von 1 an.
    """)
    return


@app.cell
def _(FORMANTEN, mo):
    ordnung_a = mo.ui.slider(1, 30, value=2, step=1, label="Ordnung p", show_value=True)
    f0_a = mo.ui.slider(80, 300, value=120, step=5, label="F0 (Hz)", show_value=True)
    vokal_a = mo.ui.dropdown(list(FORMANTEN), value="a", label="Vokal")
    mo.hstack([ordnung_a, f0_a, vokal_a])
    return f0_a, ordnung_a, vokal_a


@app.cell
def _(
    FORMANTEN,
    SR,
    als_wav,
    f0_a,
    lfilter,
    librosa,
    mo,
    np,
    ordnung_a,
    plt,
    vokal,
    vokal_a,
):
    _x = vokal(f0_a.value, FORMANTEN[vokal_a.value], dauer=0.5)
    _N = int(0.030 * SR)
    _rahmen = _x[3000:3000 + _N]
    _a = librosa.lpc(_rahmen * np.hamming(_N), order=ordnung_a.value)
    _fehler = lfilter(_a, [1], _rahmen)         # e[n] = x[n] + sum a_k x[n-k]
    _vorhersage = _rahmen - _fehler
    _t = np.arange(_N) / SR * 1000
    _gewinn = 10 * np.log10(np.sum(_rahmen[40:] ** 2) / max(np.sum(_fehler[40:] ** 2), 1e-12))

    _fig, _ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    _ax[0].plot(_t, _rahmen, color="black", lw=1.4, label="Signal x[n]")
    _ax[0].plot(_t, _vorhersage, color="tab:orange", lw=1.2, alpha=0.8, label="Vorhersage")
    _ax[0].set_title(f"Vorhersage aus den letzten {ordnung_a.value} Werten")
    _ax[0].legend(fontsize=8, loc="upper right")
    _ax[1].plot(_t, _fehler, color="tab:red", lw=1)
    for _p in np.arange(0, _N / SR, 1 / f0_a.value) * 1000:
        _ax[1].axvline(_p, color="tab:green", ls=":", lw=0.8)
    _ax[1].set_title("Vorhersagefehler e[n] (grün gepunktet: Abstand einer Periode)")
    _ax[1].set_xlabel("Zeit (ms)")
    plt.tight_layout()
    mo.vstack([
        _fig,
        mo.md(f"Vorhersagegewinn: Der Fehler hat **{_gewinn:.1f} dB** weniger Energie als das Signal."),
        mo.hstack([mo.md("Original:"), mo.audio(als_wav(_x)),
                   mo.md("Fehlersignal des ganzen Vokals:"),
                   mo.audio(als_wav(lfilter(_a, [1], _x)))]),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Was du sehen solltest:**

    - Bei **Ordnung 1 oder 2** ist die Vorhersage grob, der Fehler sieht fast noch aus wie das Signal.
    - Ab etwa **Ordnung 10 bis 18** liegt die orange Kurve fast auf der schwarzen. Der Fehler wird klein
      und zeigt **einen spitzen Ausschlag pro Periode** (an den grünen Linien): die Anschübe der
      Stimmlippen. Die Quelle ist sichtbar geworden.
    - Hör dir das Fehlersignal an: Es klingt wie ein **Summen ohne Vokalfarbe**. Die Tonhöhe ist noch da
      (Quelle), aber ob a, i oder u, hört man kaum noch, denn das steckt in den Gewichten (Filter).
    - Mehr Ordnung hilft immer weniger. Das ist ein erster Hinweis darauf, dass es eine **sinnvolle
      Ordnung** gibt.

    ## 3. Vom Vorhersager zum Filter: das Allpol-Modell

    Man kann die Gleichung umdrehen: Das Signal entsteht, wenn man den Fehler (die Quelle) durch einen
    Filter schickt, der nur aus "Nachklingen" besteht:

    $$x[n] = e[n] - \sum_{k=1}^{p} a_k \, x[n-k] \quad\Longleftrightarrow\quad H(z) = \frac{1}{A(z)} = \frac{1}{1 + \sum_{k=1}^{p} a_k z^{-k}}$$

    **In Worten:** Jeder neue Wert ist der neue Anschub plus ein Nachhall der alten Werte. So ein Filter,
    der nur aus Rückkopplung besteht, heisst **Allpol-Filter**. Es kann **Resonanzen** (Gipfel) erzeugen,
    aber keine **Antiresonanzen** (Täler). Das $z$ musst du nicht im Detail verstehen; es ist nur die
    Schreibweise, mit der man aus den Gewichten den Frequenzgang (Lektion 10) ausrechnet.

    **Warum passt das zur Sprache?** Fant (1960) modellierte den Vokaltrakt bei Vokalen als eine Röhre,
    die am einen Ende (Stimmlippen) fast geschlossen und am anderen Ende (Lippen) offen ist. So eine Röhre
    hat **nur Resonanzen**, keine Täler. Das Allpol-Modell ist also für Vokale physikalisch gut begründet.
    Für **Nasale** (m, n) und nasalierte Vokale stimmt es nicht ganz: Der Nasenraum erzeugt zusätzliche
    Täler, die LPC nicht abbilden kann.

    ### Von den Polen zu den Formanten

    Die Gleichung $A(z) = 0$ hat $p$ Lösungen, die **Pole**. Man kann sie als Punkte in einem Kreis
    zeichnen (Demo B rechts). Für jeden Pol gilt:

    $$F = \frac{\theta}{2\pi} \cdot f_s \qquad\qquad B = -\frac{\ln r}{\pi} \cdot f_s$$

    **In Worten:**

    - Der **Winkel** $\theta$ des Pols legt die **Frequenz** der Resonanz fest. Ein Viertel des
      Halbkreises entspricht einem Viertel von $f_s/2$. Bei 16 kHz liegt ein Pol bei 90 Grad also bei 4000 Hz.
    - Der **Abstand zum Kreisrand** ($r$ ist der Radius, 1 wäre genau auf dem Rand) legt die
      **Bandbreite** fest. Nahe am Rand: schmaler, spitzer Gipfel, ein echter Formant. Weit innen: breiter,
      flacher Buckel, meist nur die allgemeine Neigung des Spektrums.

    Jede Resonanz braucht ein **Polpaar** (oben und unten gespiegelt), also **zwei Gewichte**. Übliche
    Praxis: Als Formanten zählen nur Pole mit einer Bandbreite unter etwa 400 Hz und einer Frequenz über
    etwa 90 Hz (Markel & Gray, 1976; Rabiner & Schafer, 2010).

    ### Wie gross muss die Ordnung sein?

    Ein Vokaltrakt eines Mannes ist etwa 17 bis 17,5 cm lang. Eine einseitig offene Röhre dieser Länge hat
    ungefähr **eine Resonanz pro 1000 Hz** (500, 1500, 2500 Hz ... bei der neutralen Röhre, also beim
    Schwa-Laut). Daraus folgt die **Faustregel** (Markel & Gray, 1976; Rabiner & Schafer, 2010):

    $$p \approx 2 + \frac{f_s}{1000}$$

    **In Worten:** Bis zur Nyquist-Frequenz $f_s/2$ (Lektion 3) liegen etwa $f_s/2000$ Formanten. Jeder
    braucht zwei Gewichte, das ergibt $f_s/1000$. Dazu kommen **zwei Reserve-Gewichte** für die allgemeine
    Neigung des Spektrums (Stimmlippenpuls und Abstrahlung an den Lippen, die etwa minus 6 dB pro Oktave
    aus Lektion 10). Bei 16 kHz also etwa **18**, bei 10 kHz etwa **12**.

    **Pre-Emphasis** (Lektion 10) vor der LPC-Analyse hebt die Höhen an. Dann muss LPC weniger Pole für
    die Neigung verschwenden, und F3 und F4 werden zuverlässiger gefunden.

    **Praat** macht es etwas anders: Du gibst die **höchste Formantfrequenz** an (Standard 5500 Hz für
    Frauen, 5000 Hz für Männer, bis 8000 Hz für kleine Kinder) und die **Anzahl der Formanten** (Standard 5).
    Praat tastet das Signal auf das Doppelte der Höchstfrequenz um und rechnet mit Ordnung $2 \times 5 = 10$
    (Boersma & Weenink, 2024). Die Idee ist dieselbe: so viele Polpaare, wie Formanten in den Bereich
    passen.

    ### Demo B: LPC-Hüllkurve, Ordnung und Pole

    Links: Spektrum eines Rahmens (grau, mit Harmonischen) und die LPC-Hüllkurve (blau). Die roten Striche
    sind die gefundenen Formanten, die grünen die wahren. Rechts: die Pole im Kreis. Grosse Punkte sind
    schmale Resonanzen (Formanten), kleine Punkte breite Buckel.
    """)
    return


@app.cell
def _(FORMANTEN, mo):
    ordnung_b = mo.ui.slider(2, 40, value=18, step=2, label="Ordnung p", show_value=True)
    f0_b = mo.ui.slider(80, 400, value=120, step=5, label="F0 (Hz)", show_value=True)
    vokal_b = mo.ui.dropdown(list(FORMANTEN), value="a", label="Vokal")
    pre_b = mo.ui.checkbox(value=True, label="Pre-Emphasis 0,97")
    mo.vstack([mo.hstack([ordnung_b, f0_b]), mo.hstack([vokal_b, pre_b])])
    return f0_b, ordnung_b, pre_b, vokal_b


@app.cell
def _(
    FORMANTEN,
    SR,
    als_wav,
    f0_b,
    formanten_aus,
    freqz,
    lpc_analyse,
    mo,
    np,
    ordnung_b,
    plt,
    pre_b,
    vokal,
    vokal_b,
):
    _wahr = FORMANTEN[vokal_b.value]
    _x = vokal(f0_b.value, _wahr, dauer=0.5)
    _N = int(0.025 * SR)
    _rahmen = _x[3000:3000 + _N]
    _a, _f, _b, _pole = lpc_analyse(_rahmen, ordnung_b.value, pre=0.97 if pre_b.value else 0.0)
    _ff, _bb = formanten_aus(_f, _b)

    _spek = np.fft.rfft(_rahmen * np.hanning(_N), 2048)
    _fr = np.fft.rfftfreq(2048, 1 / SR)
    _db = 20 * np.log10(np.abs(_spek) + 1e-9)
    _w, _h = freqz(1, _a, worN=1024, fs=SR)
    _hdb = 20 * np.log10(np.abs(_h) + 1e-9)
    if pre_b.value:  # Pre-Emphasis für die Anzeige wieder herausrechnen
        _, _pe = freqz([1, -0.97], 1, worN=1024, fs=SR)
        _hdb = _hdb - 20 * np.log10(np.abs(_pe) + 1e-9)
    _hdb = _hdb - _hdb.max() + _db.max()

    _fig, _ax = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [2.2, 1]})
    _ax[0].plot(_fr, _db, color="gray", lw=0.8, label="Spektrum (Harmonische = Quelle)")
    _ax[0].plot(_w, _hdb, color="tab:blue", lw=2, label="LPC-Hüllkurve (Filter)")
    for _i, _fm in enumerate(_wahr):
        _ax[0].axvline(_fm, color="tab:green", ls="--", lw=1, label="wahre Formanten" if _i == 0 else None)
    for _i, _fm in enumerate(_ff):
        _ax[0].axvline(_fm, ymin=0.85, ymax=1, color="tab:red", lw=3, label="LPC-Formanten" if _i == 0 else None)
    _ax[0].set_xlim(0, 5000)
    _ax[0].set_ylim(_db.max() - 70, _db.max() + 8)
    _ax[0].set_xlabel("Frequenz (Hz)")
    _ax[0].set_ylabel("dB")
    _ax[0].legend(fontsize=7, loc="lower left")
    _ax[0].set_title(f"Vokal {vokal_b.value}, F0 = {f0_b.value} Hz, Ordnung {ordnung_b.value}")

    _kreis = np.linspace(0, 2 * np.pi, 200)
    _ax[1].plot(np.cos(_kreis), np.sin(_kreis), color="gray", lw=0.8)
    _alle = np.concatenate([_pole, np.conj(_pole)])
    _schmal = (-np.log(np.abs(_alle)) * SR / np.pi) < 400
    _ax[1].plot(np.real(_alle[~_schmal]), np.imag(_alle[~_schmal]), "o", color="tab:blue", ms=4)
    _ax[1].plot(np.real(_alle[_schmal]), np.imag(_alle[_schmal]), "o", color="tab:red", ms=9)
    for _fk in (1000, 2000, 3000, 4000, 6000):
        _th = 2 * np.pi * _fk / SR
        _ax[1].plot([0, np.cos(_th)], [0, np.sin(_th)], color="lightgray", lw=0.6)
        _ax[1].text(1.08 * np.cos(_th), 1.08 * np.sin(_th), f"{_fk // 1000} kHz", fontsize=7, ha="center")
    _ax[1].set_aspect("equal")
    _ax[1].set_xlim(-1.25, 1.25)
    _ax[1].set_ylim(-1.25, 1.25)
    _ax[1].set_title("Pole: Winkel = Frequenz, Nähe zum Rand = schmal")
    _ax[1].axis("off")
    plt.tight_layout()

    _zeilen = "| | F1 | F2 | F3 | F4 |\n|---|---|---|---|---|\n"
    _zeilen += "| wahr | " + " | ".join(f"{v}" for v in _wahr) + " |\n"
    _gef = [f"{v:.0f}" for v in _ff[:4]] + ["fehlt"] * max(0, 4 - len(_ff))
    _zeilen += "| LPC | " + " | ".join(_gef[:4]) + " |\n"
    mo.vstack([
        _fig,
        mo.md(_zeilen + f"\nFaustregel für {SR} Hz: Ordnung etwa **{2 + SR // 1000}**. "
              f"Gefundene schmale Resonanzen: **{len(_ff)}**."),
        mo.audio(als_wav(_x)),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Probiere aus:**

    - **Ordnung 4 bis 8:** Zu wenige Polpaare. LPC kann nicht alle Hügel abbilden und legt einen Pol
      **zwischen** zwei Formanten (beim a verschmelzen F1 und F2 zu einem breiten Buckel), oder F3 und F4
      fehlen.
    - **Ordnung 18 (Faustregel):** Die blaue Kurve folgt der Hüllkurve, die roten Striche treffen die
      grünen.
    - **Ordnung 36 bis 40:** Zu viele Polpaare. LPC hat "Reserve" und beginnt, einzelne **Harmonische**
      nachzuzeichnen. Besonders beim u entstehen zusätzliche schmale Gipfel, die keine Formanten sind
      (etwa bei 240 und 410 Hz). Die Hüllkurve
      wird wellig.
    - **Pre-Emphasis aus:** Ein Teil der Pole wird für die Neigung des Spektrums verbraucht, besonders F3
      und F4 werden unsicherer.
    - **F0 auf 350 bis 400 Hz:** Die Harmonischen liegen weit auseinander. Schau, wo die blaue Kurve ihre
      Gipfel hinlegt. Darum geht es im nächsten Abschnitt.

    ## 4. Was schiefgehen kann: hohe Stimmen und andere Fallen

    ### Das Problem der hohen Stimme

    LPC sieht nicht die Hüllkurve, sondern nur die **Harmonischen**. Bei einer Männerstimme (F0 = 100 Hz)
    liegen sie alle 100 Hz, die Hüllkurve ist dicht "abgetastet", und LPC findet die Hügel genau. Bei
    einem Kind (F0 = 350 Hz) liegen sie nur alle 350 Hz. Ein Formant bei 300 Hz hat dann vielleicht nur
    **eine einzige Harmonische** in seiner Nähe, und LPC legt den Gipfel **auf diese Harmonische** statt auf
    die wahre Resonanz.

    > **Analogie:** Stell dir vor, du sollst die Form eines Hügels erraten, siehst aber nur die Höhe von
    > Zaunpfählen, die darauf stehen. Stehen die Pfähle alle 10 Meter, erkennst du den Gipfel gut. Stehen
    > sie alle 100 Meter, glaubst du, der Gipfel sei dort, wo zufällig der höchste Pfahl steht.

    Vallabha und Tuller (2002) haben das systematisch untersucht: Die Fehler bei LPC-Formanten sind nicht
    zufällig, sondern **ziehen in Richtung der nächsten Harmonischen**, und sie werden mit steigender F0
    grösser. Für die Klinik heisst das: Formantwerte von Frauen und Kindern sind **weniger genau** als die
    von Männern, und ein Teil der Unterschiede zwischen Gruppen kann einfach Messfehler sein.

    ### Weitere Fallen

    - **Ordnung falsch:** zu niedrig verschmilzt Formanten, zu hoch erfindet Formanten (Demo B). Bei
      Frauen und Kindern liegen die Formanten höher, also passen weniger in denselben Bereich: In Praat
      dafür die höchste Formantfrequenz erhöhen (5500 statt 5000 Hz).
    - **F1 und F2 dicht beieinander** (beim u, beim o): LPC kann beide zu einem Pol verschmelzen. Dann
      "fehlt" F2, und alle weiteren Formanten rutschen eine Nummer nach unten (der echte F3 wird als F2
      gemeldet). Immer im Spektrogramm prüfen.
    - **Nasale:** Das Allpol-Modell kann die Täler (Antiresonanzen) nicht abbilden; Formantwerte in
      nasalen Abschnitten sind unzuverlässig.
    - **Stimmlose Laute** wie s: Hier gibt es zwar Resonanzen, aber F1 und F2 im Vokalsinn sind nicht
      definiert. Formantmessungen gehören in die **stabile Mitte eines Vokals**.

    ### Demo C: F1-Fehler in Abhängigkeit von F0

    Für jede F0 von 80 bis 420 Hz wird derselbe Vokal erzeugt und F1 mit LPC gemessen. Die grauen Linien
    sind die Harmonischen ($k \cdot F_0$). Beobachte, wie der gemessene Wert (rot) bei hohen Stimmen an den
    grauen Linien "klebt".
    """)
    return


@app.cell
def _(FORMANTEN, mo):
    vokal_c = mo.ui.dropdown(list(FORMANTEN), value="i", label="Vokal")
    ordnung_c = mo.ui.slider(8, 30, value=18, step=2, label="Ordnung p", show_value=True)
    fenster_c = mo.ui.slider(15, 50, value=25, step=5, label="Fensterlänge (ms)", show_value=True)
    mo.hstack([vokal_c, ordnung_c, fenster_c])
    return fenster_c, ordnung_c, vokal_c


@app.cell
def _(
    FORMANTEN,
    SR,
    fenster_c,
    formanten_aus,
    lpc_analyse,
    mo,
    np,
    ordnung_c,
    plt,
    vokal,
    vokal_c,
):
    _wahr = FORMANTEN[vokal_c.value]
    _f0s = np.arange(80, 425, 10)
    _N = int(fenster_c.value / 1000 * SR)
    _f1 = []
    for _f0 in _f0s:
        _x = vokal(_f0, _wahr, dauer=0.2)
        _f, _b = formanten_aus(*lpc_analyse(_x[1200:1200 + _N], ordnung_c.value)[1:3])
        _f1.append(_f[0] if len(_f) else np.nan)
    _f1 = np.array(_f1)
    _fehler = _f1 - _wahr[0]

    _fig, _ax = plt.subplots(1, 1, figsize=(11, 4.2))
    for _k in range(1, 6):
        _ax.plot(_f0s, _k * _f0s, color="lightgray", lw=1)
        _ax.text(_f0s[-1] + 3, min(_k * _f0s[-1], 1450), f"{_k}·F0", fontsize=7, color="gray")
    _ax.axhline(_wahr[0], color="tab:green", ls="--", label=f"wahres F1 = {_wahr[0]} Hz")
    _ax.plot(_f0s, _f1, "o-", color="tab:red", ms=4, label="LPC-F1")
    _ax.axvspan(80, 160, color="tab:blue", alpha=0.07)
    _ax.axvspan(170, 260, color="tab:orange", alpha=0.07)
    _ax.axvspan(260, 420, color="tab:purple", alpha=0.07)
    _ax.text(90, 1400, "Männer", fontsize=8)
    _ax.text(180, 1400, "Frauen", fontsize=8)
    _ax.text(300, 1400, "Kinder", fontsize=8)
    _ax.set_ylim(0, 1500)
    _ax.set_xlabel("F0 (Hz)")
    _ax.set_ylabel("Frequenz (Hz)")
    _ax.set_title(f"F1 des Vokals {vokal_c.value}: gemessen gegen wahr")
    _ax.legend(fontsize=8, loc="upper left")
    plt.tight_layout()

    def _mittel(lo, hi):
        _m = (_f0s >= lo) & (_f0s <= hi)
        return np.nanmean(np.abs(_fehler[_m]))

    mo.vstack([
        _fig,
        mo.md(
            "Mittlerer absoluter F1-Fehler: "
            f"Männerbereich **{_mittel(80, 160):.0f} Hz**, "
            f"Frauenbereich **{_mittel(170, 260):.0f} Hz**, "
            f"Kinderbereich **{_mittel(270, 420):.0f} Hz**."
        ),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Was du sehen solltest:** Im Männerbereich liegt die rote Kurve fast auf der grünen. Je höher F0,
    desto mehr springt sie und folgt dabei auffällig oft einer grauen Linie: Beim i (F1 = 270 Hz) mit
    F0 = 300 Hz wird F1 auf etwa 300 Hz gezogen, bei F0 = 400 Hz auf etwa 400 Hz. Das ist der Effekt, den
    Vallabha und Tuller (2002) beschreiben. Ein längeres Fenster hilft kaum, denn das Problem ist nicht die
    Frequenzauflösung, sondern dass zwischen den Harmonischen **gar keine Information über die Hüllkurve
    da ist**. Die Ordnung zu erhöhen macht es sogar schlimmer, weil LPC dann die Harmonischen noch genauer
    nachzeichnet.

    **Anknüpfung an Lektion 13:** Der Fehler hängt von F0 ab. Wer Formanten misst, sollte deshalb immer
    auch F0 kennen und angeben.

    ## 5. Formanten ohne F0: das Flüstern

    Beim Flüstern schwingen die Stimmlippen **nicht**. Die Quelle ist **Rauschen**, das durch turbulente
    Luft an der leicht geöffneten Stimmritze entsteht (Lektion 2 und 5). Es gibt also **keine F0**
    (Lektion 13). Der Vokaltrakt ist aber **genau derselbe Filter**: Mund, Zunge und Lippen formen ihn wie
    beim normalen Sprechen. Deshalb versteht man geflüsterte Vokale und Wörter, nur die Melodie fehlt.

    Für LPC ist das sogar ein **leichterer** Fall: Rauschen hat Energie bei **allen** Frequenzen, nicht nur
    bei den Harmonischen. Die Hüllkurve ist lückenlos "abgetastet", und das Problem aus Abschnitt 4
    verschwindet. Der Vorhersagefehler ist beim Flüstern kein Pulszug, sondern wieder **Rauschen**: Die
    Quelle bleibt sichtbar, nur eben als Rauschen.

    Einschränkung: Beim Flüstern verschieben sich F1 und F2 leicht nach oben, weil die offene Stimmritze die
    Röhre akustisch verändert. Geflüsterte und normal gesprochene Formanten sind also nicht exakt gleich,
    aber eindeutig vorhanden und messbar.

    ### Demo D: Stimmhaft, behaucht, geflüstert

    Derselbe Vokal mit drei verschiedenen Quellen. Oben das Spektrum mit LPC-Hüllkurve, unten der
    Vorhersagefehler (die geschätzte Quelle).
    """)
    return


@app.cell
def _(FORMANTEN, mo):
    quelle_d = mo.ui.radio(["stimmhaft", "behaucht", "geflüstert"], value="geflüstert", label="Quelle",
                           inline=True)
    vokal_d = mo.ui.dropdown(list(FORMANTEN), value="a", label="Vokal")
    f0_d = mo.ui.slider(80, 400, value=300, step=10, label="F0 (Hz, nur für stimmhaft/behaucht)",
                        show_value=True)
    mo.hstack([quelle_d, vokal_d, f0_d])
    return f0_d, quelle_d, vokal_d


@app.cell
def _(
    FORMANTEN,
    SR,
    als_wav,
    f0_d,
    formanten_aus,
    freqz,
    lfilter,
    lpc_analyse,
    mo,
    np,
    plt,
    quelle_d,
    vokal,
    vokal_d,
):
    _wahr = FORMANTEN[vokal_d.value]
    _x = vokal(f0_d.value, _wahr, dauer=0.6,
               gefluestert=quelle_d.value == "geflüstert",
               hauch=0.8 if quelle_d.value == "behaucht" else 0.0, seed=3)
    _N = int(0.025 * SR)
    _rahmen = _x[4000:4000 + _N]
    _a, _f, _b, _ = lpc_analyse(_rahmen, 18)
    _ff, _ = formanten_aus(_f, _b)
    _spek = 20 * np.log10(np.abs(np.fft.rfft(_rahmen * np.hanning(_N), 2048)) + 1e-9)
    _fr = np.fft.rfftfreq(2048, 1 / SR)
    _w, _h = freqz(1, _a, worN=1024, fs=SR)
    _, _pe = freqz([1, -0.97], 1, worN=1024, fs=SR)
    _hdb = 20 * np.log10(np.abs(_h) + 1e-9) - 20 * np.log10(np.abs(_pe) + 1e-9)
    _hdb = _hdb - _hdb.max() + _spek.max()
    _y = lfilter([1, -0.97], [1], _x)
    _fehl = lfilter(_a, [1], _y)[4000:4000 + 3 * _N]

    _fig, _ax = plt.subplots(2, 1, figsize=(11, 6))
    _ax[0].plot(_fr, _spek, color="gray", lw=0.8)
    _ax[0].plot(_w, _hdb, color="tab:blue", lw=2)
    for _fm in _wahr:
        _ax[0].axvline(_fm, color="tab:green", ls="--", lw=1)
    for _fm in _ff[:4]:
        _ax[0].axvline(_fm, ymin=0.85, ymax=1, color="tab:red", lw=3)
    _ax[0].set_xlim(0, 5000)
    _ax[0].set_ylim(_spek.max() - 60, _spek.max() + 8)
    _ax[0].set_title(f"{quelle_d.value}: Spektrum, LPC-Hüllkurve, grün wahr, rot gemessen")
    _ax[0].set_xlabel("Frequenz (Hz)")
    _ax[1].plot(np.arange(len(_fehl)) / SR * 1000, _fehl, color="tab:red", lw=0.8)
    _ax[1].set_title("Vorhersagefehler = geschätzte Quelle")
    _ax[1].set_xlabel("Zeit (ms)")
    plt.tight_layout()
    _gef = ", ".join(f"{v:.0f}" for v in _ff[:4])
    mo.vstack([
        _fig,
        mo.md(f"Wahre Formanten: {', '.join(str(v) for v in _wahr)} Hz. Gemessen: **{_gef}** Hz."),
        mo.audio(als_wav(_x)),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Was du sehen solltest:** Bei **stimmhaft** mit F0 = 300 Hz siehst du einzelne Harmonische mit grossen
    Lücken, und die gemessenen Formanten weichen ab. Bei **geflüstert** ist das Spektrum lückenlos,
    die LPC-Hüllkurve trifft die Formanten gut, und der Vorhersagefehler ist **Rauschen ohne Pulse**.
    Bei **behaucht** ist beides gemischt: Pulse plus Rauschen. Merke: **Keine F0 heisst nicht kein Filter.**
    Der Filter formt den Klang, erzeugt ihn aber nicht; die Energie kommt beim Flüstern aus dem Rauschen.

    ## 6. Das Vokaldreieck und die Klinik

    Trägt man für jeden Vokal F1 (nach unten) gegen F2 (nach links) auf, entsteht das **Vokaldreieck**
    (bzw. Vokalviereck, wenn mehr Vokale dabei sind; Peterson & Barney, 1952; Hillenbrand et al., 1995).
    Die drei **Eckvokale** sind a (Mund weit offen), i (Zunge vorne oben) und u (Zunge hinten oben, Lippen
    gerundet). Sie spannen den Raum auf, in dem alle anderen Vokale liegen. Die Achsen sind so gedreht,
    dass das Bild ungefähr der Lage der Zunge im Mund entspricht.

    **Vokalraumfläche (vowel space area, VSA):** die Fläche dieses Dreiecks in $\text{Hz}^2$:

    $$\text{VSA} = \tfrac{1}{2}\,\big|\,F1_i(F2_a - F2_u) + F1_a(F2_u - F2_i) + F1_u(F2_i - F2_a)\,\big|$$

    **In Worten:** Wie gross ist das Dreieck zwischen a, i und u? Grosse Fläche heisst: Die Person bewegt
    Kiefer und Zunge weit, die Vokale sind deutlich verschieden. Kleine Fläche heisst: Die Vokale rutschen
    zur Mitte, Richtung Schwa (dem neutralen "e" in "bitte"). Man nennt das **Zentralisierung**.

    > **Analogie:** Eine Person, die deutlich artikuliert, malt mit der Zunge ein grosses Dreieck. Eine
    > Person mit verminderter Beweglichkeit malt ein kleines, verschmiertes Dreieck in der Mitte. Ein
    > Nuscheln, das man messen kann.

    **Das Problem der VSA:** Frauen haben einen kürzeren Vokaltrakt, also höhere Formanten und damit
    automatisch ein **grösseres** Dreieck. Die VSA hängt stark vom Geschlecht und von der Person ab.

    **Formant Centralization Ratio (FCR)** nach Sapir et al. (2010) löst das mit einem **Verhältnis**:

    $$\text{FCR} = \frac{F2_u + F2_a + F1_i + F1_u}{F2_i + F1_a}$$

    **In Worten:** Im **Zähler** stehen Formanten, die bei **Zentralisierung steigen** (F2 von u und a, F1
    von i und u wandern zur Mitte, also nach oben). Im **Nenner** stehen Formanten, die bei Zentralisierung
    **fallen** (F2 von i und F1 von a). Je stärker zentralisiert, desto grösser der Zähler und kleiner der
    Nenner: Die FCR **steigt**. Weil alle Formanten einer Person ungefähr im gleichen Verhältnis grösser oder
    kleiner sind, kürzt sich der Geschlechtsunterschied weitgehend heraus. Der **Vowel Articulation Index
    (VAI)** ist einfach der Kehrwert, $\text{VAI} = 1/\text{FCR}$: Er **sinkt** bei Zentralisierung.

    **Befunde:**

    - **Sapir et al. (2010):** 38 Personen mit Parkinson und Dysarthrie, 14 gesunde Kontrollen. Die FCR
      (und das Verhältnis $F2_i/F2_u$) trennte Kranke und Gesunde **robust und ohne Geschlechtseffekt**, die
      VSA nicht. Nach einem Monat intensiver Sprechtherapie (LSVT LOUD) verbesserten sich alle Masse.
    - **Skodda et al. (2011):** 68 Personen mit Parkinson und nur **leichter** Dysarthrie, 32 Kontrollen,
      Lesetext. Der VAI war bei Männern und Frauen reduziert, die VSA nur bei Männern. Der VAI fand
      Veränderungen, **obwohl die Verständlichkeit noch normal war**.
    - **Rusz et al. (2013):** 20 Personen mit früher, noch unbehandelter Parkinson-Krankheit, 15
      Kontrollen, vier Sprechaufgaben. Im **ausgehaltenen Vokal** ("aaaa") zeigte sich **kein** Unterschied,
      im **Monolog** der grösste (Klassifikation bis 80 Prozent). Grund: Beim ausgehaltenen Vokal hat man
      Zeit, die Zunge perfekt zu platzieren; im freien Sprechen muss sie schnell von Ziel zu Ziel, und
      genau da zeigt sich die verminderte Beweglichkeit (Hypokinese).

    **Klinische Fallen:** gleiche Sprechaufgabe für alle (Rusz et al., 2013), Geschlecht berücksichtigen
    oder Verhältnismasse verwenden (Sapir et al., 2010), Messfehler bei hohen Stimmen (Abschnitt 4),
    Formantspuren immer im Spektrogramm kontrollieren, Vokale aus der stabilen Mitte messen, und
    Aufnahmekanal konstant halten (Telefon schneidet F3 und mehr ab, Lektion 10).

    ### Demo E: Zentralisierung, VSA und FCR

    Der Regler **Zentralisierung** schiebt alle drei Eckvokale zur Mitte des Dreiecks (0 = gesund, 1 = alles
    in der Mitte). Vergleiche Mann und Frau mit gleicher Zentralisierung.
    """)
    return


@app.cell
def _(mo):
    zentral_e = mo.ui.slider(0.0, 0.8, value=0.0, step=0.05, label="Zentralisierung", show_value=True)
    mo.hstack([zentral_e])
    return (zentral_e,)


@app.cell
def _(FORMANTEN, FORMANTEN_FRAU, mo, np, plt, zentral_e):
    def _zentralisiere(tab, z):
        _pkt = {v: np.array(tab[v][:2], dtype=float) for v in ("a", "i", "u")}
        _mitte = np.mean(list(_pkt.values()), axis=0)
        return {v: p + z * (_mitte - p) for v, p in _pkt.items()}

    def _vsa(p):
        return 0.5 * abs(p["i"][0] * (p["a"][1] - p["u"][1]) + p["a"][0] * (p["u"][1] - p["i"][1])
                         + p["u"][0] * (p["i"][1] - p["a"][1]))

    def _fcr(p):
        return (p["u"][1] + p["a"][1] + p["i"][0] + p["u"][0]) / (p["i"][1] + p["a"][0])

    _fig, _ax = plt.subplots(1, 1, figsize=(8, 5.5))
    _zeilen = "| Sprecher | Zentralisierung | VSA (Hz²) | FCR | VAI |\n|---|---|---|---|---|\n"
    for _name, _tab, _farbe in [("Mann", FORMANTEN, "tab:blue"), ("Frau", FORMANTEN_FRAU, "tab:red")]:
        for _z, _stil in [(0.0, "--"), (zentral_e.value, "-")]:
            _p = _zentralisiere(_tab, _z)
            _xs = [_p[v][1] for v in ("i", "a", "u", "i")]
            _ys = [_p[v][0] for v in ("i", "a", "u", "i")]
            _ax.plot(_xs, _ys, _stil, color=_farbe, lw=2 if _stil == "-" else 1, alpha=1 if _stil == "-" else 0.5,
                     label=f"{_name}, Zentralisierung {_z:.2f}")
            if _stil == "-":
                for _v in ("a", "i", "u"):
                    _ax.text(_p[_v][1], _p[_v][0], f" {_v}", color=_farbe, fontsize=11)
            _zeilen += f"| {_name} | {_z:.2f} | {_vsa(_p):,.0f} | {_fcr(_p):.3f} | {1 / _fcr(_p):.3f} |\n"
    _ax.invert_xaxis()
    _ax.invert_yaxis()
    _ax.set_xlabel("F2 (Hz)   <- vorne ... hinten ->")
    _ax.set_ylabel("F1 (Hz)   (oben = Mund geschlossen)")
    _ax.set_title("Vokaldreieck (Achsen gedreht wie die Zunge im Mund)")
    _ax.legend(fontsize=8, loc="lower left")
    plt.tight_layout()
    mo.vstack([_fig, mo.md(_zeilen.replace(",", " "))])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Was du sehen solltest:** Ohne Zentralisierung hat die Frau eine um etwa **45 Prozent grössere VSA**
    als der Mann, obwohl beide gleich deutlich sprechen. Die FCR ist dagegen fast gleich (etwa 0,84 und
    0,78). Ein Mann, der leicht zentralisiert, kann eine kleinere VSA haben als eine Frau mit deutlicher
    Zentralisierung. Mit der VSA allein würde man die beiden also falsch einordnen. Mit der FCR steigen beide
    gleichmässig an, wenn die Zentralisierung zunimmt. Genau das ist das Argument von Sapir et al. (2010).

    ## 7. Wichtige Zahlen und Faustregeln

    | Grösse | Wert |
    |---|---|
    | LPC-Ordnung | etwa $2 + f_s/1000$: 16 kHz ergibt 18, 10 kHz ergibt 12 |
    | Praat Standard | 5 Formanten, Höchstfrequenz 5000 Hz (Männer), 5500 Hz (Frauen), bis 8000 Hz (kleine Kinder) |
    | Formanten pro kHz | etwa einer (Vokaltrakt etwa 17,5 cm, Mann) |
    | Neutrale Röhre (Schwa, Mann) | etwa 500, 1500, 2500 Hz |
    | Pol zu Formant | $F = \theta f_s / 2\pi$, $B = -\ln(r) f_s / \pi$ |
    | Formant zählt, wenn | Bandbreite unter etwa 400 Hz, Frequenz über etwa 90 Hz |
    | Pre-Emphasis | Faktor 0,97 vor der Analyse |
    | Rahmen | 20 bis 30 ms, Mitte des Vokals |
    | Männer (Peterson & Barney) | a 730/1090, i 270/2290, u 300/870 Hz (F1/F2) |
    | Frauen (Peterson & Barney) | a 850/1220, i 310/2790, u 370/950 Hz (F1/F2) |
    | FCR | steigt bei Zentralisierung; VAI = 1/FCR sinkt |

    ## 8. Typische Fehler und Missverständnisse

    - **"Formanten sind die stärksten Harmonischen."** Nein. Formanten sind Eigenschaften des Filters, die
      Harmonischen der Quelle. Ein Formant kann zwischen zwei Harmonischen liegen.
    - **"Mehr Ordnung ist immer genauer."** Nein. Zu hohe Ordnung zeichnet Harmonische nach und erfindet
      Formanten.
    - **"Ohne F0 keine Formanten."** Falsch. Beim Flüstern ist die Quelle Rauschen, der Filter bleibt, und
      Formanten sind sogar gut messbar.
    - **"LPC misst bei allen Stimmen gleich gut."** Bei hohen Stimmen werden Formanten zur nächsten
      Harmonischen gezogen (Vallabha & Tuller, 2002).
    - **Nummern verrutschen:** Verschmelzen F1 und F2 beim u, wird F3 als F2 gemeldet. Immer im
      Spektrogramm prüfen.
    - **Gleiche Praat-Einstellungen für alle:** Frauen brauchen eine höhere Höchstfrequenz als Männer.
    - **VSA zwischen gemischten Gruppen vergleichen:** Geschlechtseffekt. Besser FCR oder VAI.
    - **Ausgehaltene Vokale für Artikulation:** zeigen bei früher Parkinson-Krankheit kaum etwas; Monolog
      oder Lesetext verwenden (Rusz et al., 2013).

    ## 9. Bezug zu anderen Lektionen und zur Klinik

    - **Lektion 2:** Quelle-Filter-Modell, Röhre mit Resonanzen (Fant, 1960). LPC ist dieses Modell als
      Rechenverfahren.
    - **Lektion 3:** Nyquist begrenzt, wie viele Formanten bis $f_s/2$ passen; daraus die Ordnung.
    - **Lektion 5 und 9:** F1 = Mundöffnung, F2 = Zunge vorne oder hinten; Formanten im Spektrogramm.
    - **Lektion 8:** Rahmen von 20 bis 30 ms, Fensterung vor der Analyse.
    - **Lektion 10:** Pre-Emphasis, Allpol-Filter als IIR-Filter, Telefon schneidet hohe Formanten ab.
    - **Lektion 12:** Cepstrum mit Lifter als erster Weg zur Hüllkurve; LPC als zweiter. MFCC beschreiben
      die Hüllkurve ebenfalls, aber ohne Formanten einzeln zu benennen.
    - **Lektion 13:** Autokorrelation wird auch für LPC gebraucht; F0 bestimmt, wie genau Formanten
      messbar sind.
    - **Ausblick:** Lektion 15 (HNR: Verhältnis Harmonische zu Rauschen), Lektion 18 (F1 bis F3 und
      Bandbreiten in eGeMAPS; Eyben et al., 2016), Lektion 19 (Formanten mit Praat und parselmouth).

    **Sprache als Biomarker:** Die Formanten der Eckvokale messen, wie weit und präzise Kiefer, Zunge und
    Lippen sich bewegen. Bei Parkinson (Hypokinese) und anderen Dysarthrien rücken die Vokale zur Mitte.
    FCR und VAI erkennen das auch bei leichter Dysarthrie mit normaler Verständlichkeit (Sapir et al., 2010;
    Skodda et al., 2011), besonders im freien Sprechen (Rusz et al., 2013), und sie zeigen Therapieeffekte.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 10. Übung: Dein eigener Formant-Messer und die FCR

    Gegeben sind drei künstliche Vokale `uebung_vokale["a"]`, `["i"]`, `["u"]` einer Person, deren
    Formanten du nicht kennst (F0 = 110 Hz, 16 kHz).

    Schreibe die Funktion `meine_formanten(rahmen, ordnung)`:

    1. Pre-Emphasis: `y = lfilter([1, -0.97], [1], rahmen)`.
    2. Hamming-Fenster: `y = y * np.hamming(len(y))`.
    3. LPC-Koeffizienten: `a = librosa.lpc(y, order=ordnung)`.
    4. Pole: `pole = np.roots(a)`, davon nur die mit positivem Imaginärteil behalten.
    5. Frequenz `f = np.angle(pole) * SR / (2 * np.pi)` und Bandbreite
       `b = -np.log(np.abs(pole)) * SR / np.pi`.
    6. Nur Pole mit `f > 90` und `b < 400` behalten, nach Frequenz sortieren, die Frequenzen zurückgeben.

    Die Zelle misst dann F1 und F2 aus einem 25-ms-Rahmen in der Mitte jedes Vokals und berechnet **FCR**
    und **VAI**. Wähle die Ordnung nach der Faustregel.

    **Bonus:** Ist diese Person eher zentralisiert? Vergleiche mit den Werten aus Demo E (Mann ohne
    Zentralisierung: FCR etwa 0,84). Setze danach die Ordnung auf 6. Was passiert mit den gemessenen
    Formanten und mit der FCR, und warum?
    """)
    return


@app.cell
def _(vokal):
    # geheime Formanten: Mann mit deutlicher Zentralisierung
    _geheim = {"a": (650, 1180, 2450, 3400), "i": (340, 2000, 2900, 3550), "u": (360, 1050, 2300, 3300)}
    uebung_vokale = {v: vokal(110, f, dauer=0.4) for v, f in _geheim.items()}
    return (uebung_vokale,)


@app.cell
def _(SR, lfilter, librosa, mo, np, uebung_vokale):
    # DEINE LÖSUNG
    def meine_formanten(rahmen, ordnung):
        return None  # hier ausfüllen

    ORDNUNG = 18  # Faustregel: 2 + SR / 1000

    _N = int(0.025 * SR)
    _ergebnis = {}
    for _v, _x in uebung_vokale.items():
        _mitte = len(_x) // 2
        _ergebnis[_v] = meine_formanten(_x[_mitte - _N // 2:_mitte + _N // 2], ORDNUNG)

    if any(r is None for r in _ergebnis.values()):
        _ausgabe = mo.md("*Noch nicht ausgefüllt.*")
    else:
        _F = {v: (r[0], r[1]) for v, r in _ergebnis.items()}
        _fcr = (_F["u"][1] + _F["a"][1] + _F["i"][0] + _F["u"][0]) / (_F["i"][1] + _F["a"][0])
        _tab = "| Vokal | F1 | F2 |\n|---|---|---|\n" + "".join(
            f"| {v} | {_F[v][0]:.0f} | {_F[v][1]:.0f} |\n" for v in ("a", "i", "u"))
        _ausgabe = mo.md(_tab + f"\nFCR = **{_fcr:.3f}**, VAI = **{1 / _fcr:.3f}**")
    _ausgabe
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion({
        "Lösung anzeigen": mo.md(r"""
```python
def meine_formanten(rahmen, ordnung):
    y = lfilter([1, -0.97], [1], rahmen)
    y = y * np.hamming(len(y))
    a = librosa.lpc(y, order=ordnung)
    pole = np.roots(a)
    pole = pole[np.imag(pole) > 0]
    f = np.angle(pole) * SR / (2 * np.pi)
    b = -np.log(np.abs(pole)) * SR / np.pi
    ok = (f > 90) & (b < 400)
    return np.sort(f[ok])
```

Mit Ordnung 18 erhältst du ungefähr a = 670/1200, i = 330/2000, u = 360/1070 Hz und eine
**FCR von etwa 1,1** (VAI etwa 0,9). Das ist deutlich höher als beim deutlich sprechenden Mann aus
Demo E (etwa 0,84): Die Vokale sind zur Mitte gerutscht, besonders F2 von i (2000 statt 2290 Hz) und F2
von u (1050 statt 870 Hz). Die Zunge bewegt sich weniger weit nach vorne und hinten.

**Bonus, Ordnung 6:** Drei Polpaare reichen nicht für vier Formanten plus Spektralneigung. Beim **a**
verschmelzen F1 und F2 zu einem einzigen Pol bei etwa 765 Hz, und F3 (etwa 2970 Hz) wird als F2 gemeldet.
Beim **u** wird F2 nicht gefunden, stattdessen erscheint ein Pol bei etwa 2780 Hz als "F2". Beim **i** fehlt
F1, weil LPC dort nur einen breiten Buckel legt, der aussortiert wird; der echte F2 rutscht auf Platz 1.
Die FCR springt auf etwa 2,1 und ist völlig sinnlos. Faustregel und Kontrolle im Spektrum sind also keine
Formalität.
""")
    })
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 11. Verständnisfragen

    Beantworte jede Frage **in eigenen Worten** und kopiere die Antworten danach in den Chat.

    **Frage 1.** Erkläre einem Kollegen ohne Technikhintergrund mit einer **eigenen** Analogie (nicht die
    Schaukel), was lineare Prädiktion macht. Erkläre dabei, warum am Ende die **Gewichte** etwas über den
    Vokaltrakt (Filter) verraten und der **Vorhersagefehler** etwas über die Stimmlippen (Quelle).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_1 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_1, mo.accordion({"Hinweis": mo.md(
        "Suche etwas im Alltag, das nach eigenen Regeln weiterläuft, bis es von aussen einen Stoss bekommt. "
        "Was kann man aus der Vergangenheit vorhersagen, was nicht? Schau dir in Demo A an, wo der Fehler "
        "gross ist, und hör dir das Fehlersignal an."
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Frage 2.** Eine Logopädin misst mit LPC die Formanten eines Kindes (F0 etwa 350 Hz). F1 beim i
    springt von Rahmen zu Rahmen zwischen etwa 350 und 700 Hz. Warum gerade diese Werte? Warum ist das
    gefährlich, wenn man danach die Vokalraumfläche von Kindern und Erwachsenen vergleicht? Was würdest du
    tun, um das Problem zu erkennen oder zu verringern?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_2 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_2, mo.accordion({"Hinweis": mo.md(
        "Was ist 350 Hz, was ist 700 Hz, bezogen auf F0? Was sieht LPC eigentlich, die Hüllkurve oder nur "
        "einzelne Punkte darauf? Demo C zeigt das Verhalten. Denk auch daran, dass Messfehler bei einer Gruppe "
        "grösser sind als bei der anderen."
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Frage 3.** Ein Kollege sagt: "Beim Flüstern gibt es keine F0, also gibt es auch keine Formanten, und
    eine Vokalraumfläche aus geflüsterten Aufnahmen ist sinnlos." Was stimmt an dieser Aussage, was nicht?
    Begründe mit dem Quelle-Filter-Modell: Woher kommt beim Flüstern die Energie, was formt sie, und wie
    sieht der LPC-Vorhersagefehler beim Flüstern aus?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_3 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_3, mo.accordion({"Hinweis": mo.md(
        "Trenne sauber: Was gehört zur Quelle, was zum Filter? Was ändert sich beim Flüstern an der Quelle, "
        "was am Vokaltrakt? Warum versteht man geflüsterte Wörter? Probiere Demo D mit 'geflüstert'."
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Literatur

    - Atal, B. S., & Hanauer, S. L. (1971). Speech analysis and synthesis by linear prediction of the speech wave. *Journal of the Acoustical Society of America, 50*(2B), 637 bis 655. doi:10.1121/1.1912679
    - Boersma, P., & Weenink, D. (2024). *Praat: doing phonetics by computer* (Computerprogramm). www.praat.org
    - Burg, J. P. (1975). *Maximum Entropy Spectral Analysis.* Dissertation, Stanford University.
    - Eyben, F., Scherer, K. R., Schuller, B. W., et al. (2016). The Geneva Minimalistic Acoustic Parameter Set (GeMAPS) for voice research and affective computing. *IEEE Transactions on Affective Computing, 7*(2), 190 bis 202.
    - Fant, G. (1960). *Acoustic Theory of Speech Production.* Den Haag: Mouton.
    - Hillenbrand, J., Getty, L. A., Clark, M. J., & Wheeler, K. (1995). Acoustic characteristics of American English vowels. *Journal of the Acoustical Society of America, 97*(5), 3099 bis 3111.
    - Ladefoged, P., & Johnson, K. (2014). *A Course in Phonetics* (7. Aufl.). Stamford: Cengage.
    - Makhoul, J. (1975). Linear prediction: A tutorial review. *Proceedings of the IEEE, 63*(4), 561 bis 580. doi:10.1109/PROC.1975.9792
    - Markel, J. D., & Gray, A. H. (1976). *Linear Prediction of Speech.* Berlin: Springer.
    - McFee, B., Raffel, C., Liang, D., et al. (2015). librosa: Audio and music signal analysis in Python. *Proceedings of the 14th Python in Science Conference*, 18 bis 25.
    - Peterson, G. E., & Barney, H. L. (1952). Control methods used in a study of the vowels. *Journal of the Acoustical Society of America, 24*(2), 175 bis 184.
    - Rabiner, L. R., & Schafer, R. W. (2010). *Theory and Applications of Digital Speech Processing.* Upper Saddle River: Pearson.
    - Rusz, J., Cmejla, R., Tykalova, T., Ruzickova, H., Klempir, J., Majerova, V., Picmausova, J., Roth, J., & Ruzicka, E. (2013). Imprecise vowel articulation as a potential early marker of Parkinson's disease: Effect of speaking task. *Journal of the Acoustical Society of America, 134*(3), 2171 bis 2181. doi:10.1121/1.4816541
    - Sapir, S., Ramig, L. O., Spielman, J. L., & Fox, C. (2010). Formant centralization ratio: A proposal for a new acoustic measure of dysarthric speech. *Journal of Speech, Language, and Hearing Research, 53*(1), 114 bis 125. doi:10.1044/1092-4388(2009/08-0184)
    - Skodda, S., Visser, W., & Schlegel, U. (2011). Vowel articulation in Parkinson's disease. *Journal of Voice, 25*(4), 467 bis 472. doi:10.1016/j.jvoice.2010.01.009
    - Vallabha, G. K., & Tuller, B. (2002). Systematic errors in the formant analysis of steady-state vowels. *Speech Communication, 38*(1 bis 2), 141 bis 160.
    """)
    return


if __name__ == "__main__":
    app.run()
