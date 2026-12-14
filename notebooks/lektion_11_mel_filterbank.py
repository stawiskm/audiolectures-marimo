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
    from scipy.io import wavfile
    from scipy.signal import lfilter

    # Chrome kennt den WAV-Namen von Python 3.14 nicht. Ohne diese Zeile bleiben die Töne stumm.
    mimetypes.add_type("audio/wav", ".wav")

    return io, lfilter, librosa, mo, np, plt, warnings, wavfile


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lektion 11: Die Mel-Skala und Filterbänke

    *Modul 2: Signalverarbeitung*

    **Rückblick:** In Lektion 10 haben wir Filter gebaut: Tiefpass, Hochpass, Bandpass und die
    Pre-Emphasis, die die blassen hohen Frequenzen anhebt. Heute stellen wir **viele Bandpässe
    nebeneinander** und verteilen sie so über die Frequenzachse, wie unser Ohr hört: eng gepackt bei
    tiefen Frequenzen, weit auseinander bei hohen. Das ist die **Mel-Filterbank**.

    ## Lernziele

    Nach dieser Lektion kannst du

    1. in eigenen Worten erklären, warum das Ohr tiefe Frequenzen fein und hohe Frequenzen grob auflöst,
    2. die **Mel-Skala** beschreiben: woher sie kommt (Stevens, Volkmann & Newman, 1937), was die Formel macht und wo sie fast linear oder fast logarithmisch ist,
    3. eine **Mel-Filterbank** aus Dreiecksfiltern aufbauen und erklären, wie daraus ein **Log-Mel-Spektrogramm** entsteht,
    4. begründen, welche Information dabei verloren geht (feine Details bei hohen Frequenzen) und wann das für eine Messung ein Problem ist,
    5. die Mel-Skala von verwandten Skalen (Bark, ERB) abgrenzen und typische Einstellfehler (zu viele Bänder, leere Filter) erkennen.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Das Ohr ist kein Lineal

    Ein Spektrogramm aus Lektion 9 hat eine **lineare** Frequenzachse: Der Abstand von 100 zu 200 Hz
    ist genauso gross gezeichnet wie der von 7900 zu 8000 Hz. Unser Gehör sieht das ganz anders.

    > **Alltagsbeispiel:** das Klavier. Von einem tiefen A (110 Hz) zum nächsten A eine Oktave höher
    > (220 Hz) sind es 110 Hz. Ganz oben auf der Tastatur, von 3520 Hz zu 7040 Hz, sind es 3520 Hz.
    > Trotzdem klingen beide Schritte für uns gleich gross: eine Oktave. Das Ohr hört **Verhältnisse**,
    > nicht Differenzen in Hertz, zumindest oberhalb von etwa 500 bis 1000 Hz.

    > **Analogie:** Geld. Bekommst du 50 Euro mehr Taschengeld bei 100 Euro im Monat, ist das riesig.
    > Bekommst du 50 Euro mehr bei 5000 Euro Gehalt, merkst du es kaum. Derselbe Betrag zählt unten viel,
    > oben wenig. Genauso zählen 100 Hz bei 200 Hz viel und bei 5000 Hz fast nichts.

    **Warum ist das so?** Im Innenohr liegt die **Hörschnecke** (Cochlea) mit der **Basilarmembran**,
    einem etwa 3,5 cm langen Band. Jede Stelle darauf schwingt bei einer anderen Frequenz am stärksten:
    am Eingang die hohen, an der Spitze die tiefen Frequenzen. Das Ohr ist also selbst eine Art
    **Filterbank** aus vielen überlappenden Bandpässen. Die Zuordnung von Ort zu Frequenz ist nicht
    linear: Für die tiefen Frequenzen steht pro Hertz viel mehr Membranlänge zur Verfügung als für die
    hohen (Greenwood, 1990). Deshalb unterscheiden wir unten feinere Unterschiede.

    Messbar wird das über die **kritischen Bänder** (Fletcher, 1940): Zwei Töne, die so nahe beieinander
    liegen, dass sie im selben "Fach" der Basilarmembran landen, stören und verdecken sich gegenseitig.
    Diese Fächer sind bei tiefen Frequenzen schmal (etwa 100 Hz) und bei hohen Frequenzen breit (mehrere
    hundert bis über tausend Hertz).

    ## 2. Die Mel-Skala

    Stevens, Volkmann und Newman (1937) haben fünf Versuchspersonen Töne vorgespielt und sie gebeten,
    einen zweiten Ton so einzustellen, dass er **halb so hoch** klingt. Aus vielen solchen Urteilen
    entstand eine Skala der **empfundenen Tonhöhe**. Die Einheit nannten sie **Mel** (von *Melodie*).
    Festgelegt wurde: ein Ton von 1000 Hz hat 1000 Mel. Ein Ton, der doppelt so hoch klingt, hat
    2000 Mel, liegt aber nicht bei 2000 Hz, sondern bei über 3000 Hz.

    Heute verwendet man meist eine Näherungsformel (O'Shaughnessy, 1987; in HTK, Young et al., 2006):

    $$m = 2595 \cdot \log_{10}\!\left(1 + \frac{f}{700}\right)$$

    **In Worten:** Teile die Frequenz $f$ in Hertz durch 700 und zähle 1 dazu. Davon nimmst du den
    Logarithmus und multiplizierst mit 2595. Die Zahl 700 ist der **Knick**: Ist $f$ viel kleiner als
    700 Hz, dann ist $f/700$ klein und der Logarithmus wächst fast **gleichmässig** mit $f$ (fast linear).
    Ist $f$ viel grösser als 700 Hz, dann zählt die 1 kaum noch, und die Skala wächst wie ein
    **Logarithmus**: Jede Verdopplung der Frequenz bringt ungefähr gleich viele Mel dazu. Die Zahl 2595
    ist nur so gewählt, dass 1000 Hz genau 1000 Mel ergeben.

    Umgekehrt, von Mel zurück nach Hertz:

    $$f = 700 \cdot \left(10^{\,m/2595} - 1\right)$$

    **In Worten:** dieselbe Rechnung rückwärts. Diese Umkehrung brauchen wir gleich, um die Filter zu platzieren.

    | Frequenz | Mel | Schritt von 100 Hz an dieser Stelle |
    |---|---|---|
    | 100 Hz | 150 | 100 auf 200 Hz: **133 Mel** |
    | 1000 Hz | 1000 | |
    | 4000 Hz | 2146 | |
    | 5000 Hz | 2364 | 5000 auf 5100 Hz: **20 Mel** |
    | 8000 Hz | 2840 | |

    Derselbe Schritt von 100 Hz ist unten also etwa **sechsmal grösser** als bei 5 kHz.

    ### Verwandte Skalen: Bark und ERB

    Die Mel-Skala ist nicht die einzige "Ohr-Skala":

    - **Bark** (Zwicker, 1961): teilt den Hörbereich in **24 kritische Bänder**. Eine Bark entspricht
      einem kritischen Band. Eine bequeme Formel stammt von Traunmüller (1990).
    - **ERB-Skala** (Glasberg & Moore, 1990): misst die Bandbreite der Hörfilter genauer, mit
      "äquivalenten Rechteckbandbreiten". Die Filter sind bei tiefen Frequenzen noch schmaler als bei
      Bark: etwa 35 Hz bei 100 Hz, 133 Hz bei 1000 Hz und 456 Hz bei 4000 Hz. Für die Wahrnehmung von
      Intonation in Sprache passt die ERB-Skala besser als Hertz oder Halbtöne (Hermes & van Gestel, 1991).

    Alle drei haben dieselbe Grundform: unten fast linear, oben fast logarithmisch. In der
    Sprachverarbeitung hat sich die Mel-Skala durchgesetzt, vor allem durch die MFCC (Davis &
    Mermelstein, 1980; Lektion 12).

    **Ehrliche Einordnung:** Die Mel-Skala beruht auf sehr wenigen Versuchspersonen und einer schwierigen
    Aufgabe ("halb so hoch"). Stevens und Volkmann (1940) haben sie selbst überarbeitet, und spätere
    Versuche zeigten grosse Unterschiede zwischen Personen. Sie ist also **kein Naturgesetz**, sondern
    eine nützliche Konvention. Es gibt sogar mehrere Varianten: librosa verwendet standardmässig die
    Variante nach Slaney (1998), die unter 1000 Hz exakt linear ist; mit `htk=True` bekommt man die
    Formel oben.

    ### Demo A: Hörst du den Unterschied?

    Links stellst du einen Frequenzschritt $\Delta f$ ein. Er wird einmal **unten** (ab 200 Hz) und einmal
    **oben** (ab der zweiten Frequenz) abgespielt. Höre dir beide an und vergleiche mit den Mel-Abständen.
    Der Plot zeigt die Mel-, Bark- und ERB-Skala im Vergleich zu einer linearen und einer rein
    logarithmischen Achse (alle so skaliert, dass 8000 Hz den Wert 1 hat).
    """)
    return


@app.cell
def _(io, np, wavfile):
    SR = 16000

    def hz_zu_mel(f):
        return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=float) / 700.0)

    def mel_zu_hz(m):
        return 700.0 * (10.0 ** (np.asarray(m, dtype=float) / 2595.0) - 1.0)

    def hz_zu_bark(f):
        # Traunmüller (1990)
        f = np.asarray(f, dtype=float)
        return 26.81 * f / (1960.0 + f) - 0.53

    def hz_zu_erb_rate(f):
        # Glasberg & Moore (1990)
        return 21.4 * np.log10(1.0 + 0.00437 * np.asarray(f, dtype=float))

    def als_wav(x, sr=SR):
        puffer = io.BytesIO()
        x = x / max(np.max(np.abs(x)), 1e-9) * 0.8
        wavfile.write(puffer, sr, (x * 32767).astype(np.int16))
        return puffer.getvalue()

    return SR, als_wav, hz_zu_bark, hz_zu_erb_rate, hz_zu_mel, mel_zu_hz


@app.cell
def _(mo):
    delta_f = mo.ui.slider(10, 400, value=100, step=10, label="Frequenzschritt Δf (Hz)", show_value=True)
    f_hoch = mo.ui.slider(1000, 7000, value=5000, step=100, label="Startfrequenz oben (Hz)", show_value=True)
    mo.hstack([delta_f, f_hoch])
    return delta_f, f_hoch


@app.cell
def _(
    SR,
    als_wav,
    delta_f,
    f_hoch,
    hz_zu_bark,
    hz_zu_erb_rate,
    hz_zu_mel,
    mo,
    np,
    plt,
):
    _f_tief = 200
    _paare = [(_f_tief, _f_tief + delta_f.value), (f_hoch.value, f_hoch.value + delta_f.value)]

    _f = np.linspace(1, 8000, 2000)
    _fig, _ax = plt.subplots(1, 2, figsize=(11, 4))
    _ax[0].plot(_f, _f / 8000, label="linear (Hz)", color="gray", ls=":")
    _ax[0].plot(_f, np.log2(_f / 50).clip(0) / np.log2(8000 / 50), label="logarithmisch (ab 50 Hz)", color="gray", ls="--")
    _ax[0].plot(_f, hz_zu_mel(_f) / hz_zu_mel(8000), label="Mel", lw=2)
    _ax[0].plot(_f, hz_zu_bark(_f) / hz_zu_bark(8000), label="Bark")
    _ax[0].plot(_f, hz_zu_erb_rate(_f) / hz_zu_erb_rate(8000), label="ERB-Rate")
    for _a, _b in _paare:
        _ax[0].axvspan(_a, _b, color="tab:red", alpha=0.25)
    _ax[0].set_xlabel("Frequenz (Hz)")
    _ax[0].set_ylabel("Position auf der Skala (8000 Hz = 1)")
    _ax[0].set_title("Ohr-Skalen: unten steil, oben flach")
    _ax[0].legend(fontsize=8)

    _namen = ["unten", "oben"]
    _mel_d = [hz_zu_mel(_b) - hz_zu_mel(_a) for _a, _b in _paare]
    _erb_d = [hz_zu_erb_rate(_b) - hz_zu_erb_rate(_a) for _a, _b in _paare]
    _x = np.arange(2)
    _ax[1].bar(_x - 0.2, _mel_d, width=0.4, label="Abstand in Mel")
    _ax2 = _ax[1].twinx()
    _ax2.bar(_x + 0.2, _erb_d, width=0.4, color="tab:green", label="Abstand in ERB")
    _ax[1].set_xticks(_x, [f"{_n}: {_a} auf {_b} Hz" for _n, (_a, _b) in zip(_namen, _paare)])
    _ax[1].set_ylabel("Mel")
    _ax2.set_ylabel("ERB-Einheiten")
    _ax[1].set_title(f"Gleicher Schritt Δf = {delta_f.value} Hz, ungleich gross gehört")
    plt.tight_layout()

    def _tonfolge(a, b, dauer=0.4):
        _t = np.arange(int(dauer * SR)) / SR
        _rampe = np.minimum(1, np.minimum(np.arange(len(_t)), len(_t) - np.arange(len(_t))) / (0.02 * SR))
        _stille = np.zeros(int(0.15 * SR))
        return np.concatenate([np.sin(2 * np.pi * a * _t) * _rampe, _stille, np.sin(2 * np.pi * b * _t) * _rampe])

    mo.vstack([
        _fig,
        mo.md(
            f"| Paar | Abstand in Hz | in Mel | in ERB-Einheiten |\n|---|---|---|---|\n"
            + "\n".join(
                f"| {_n}: {_a} auf {_b} Hz | {delta_f.value} | {_m:.0f} | {_e:.2f} |"
                for _n, (_a, _b), _m, _e in zip(_namen, _paare, _mel_d, _erb_d)
            )
            + f"\n\nDer untere Schritt ist auf der Mel-Skala etwa **{_mel_d[0] / max(_mel_d[1], 1e-9):.1f}-mal** so gross wie der obere."
        ),
        mo.hstack([
            mo.vstack([mo.md("**unten**"), mo.audio(als_wav(_tonfolge(*_paare[0])))]),
            mo.vstack([mo.md("**oben**"), mo.audio(als_wav(_tonfolge(*_paare[1])))]),
        ]),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Was du hören und sehen solltest:** Bei $\Delta f = 100$ Hz ist der Sprung unten (200 auf 300 Hz)
    deutlich, oben (5000 auf 5100 Hz) kaum hörbar. Stell $\Delta f$ auf 20 Hz: Unten ist der Unterschied
    gerade noch zu hören, oben nicht mehr. Die Mel-Kurve links liegt zwischen der linearen und der
    logarithmischen Achse: unten folgt sie eher der Geraden, oben eher dem Logarithmus.

    *Hinweis zum Hören:* Kleine Laptoplautsprecher geben 200 Hz schwach wieder (Lektion 10: Hochpass).
    Mit Kopfhörern ist der Vergleich fairer.

    ## 3. Die Mel-Filterbank

    Jetzt bauen wir das Ohr nach, ganz grob. Statt jede der 257 Frequenzlinien einer FFT (Lektion 7, bei
    512 Punkten) einzeln zu behalten, **fassen wir benachbarte Linien zu Bändern zusammen**, und zwar
    so, dass die Bänder auf der **Mel-Skala gleich breit** sind. In Hertz heisst das: unten schmal,
    oben breit.

    > **Analogie:** die Sortierfächer in einer Poststelle. Für die eigene Stadt gibt es ein Fach pro
    > Strasse (fein sortiert), für das eigene Land ein Fach pro Region, für das Ausland ein Fach pro
    > Kontinent. Wo es wichtig ist, wird fein unterschieden; wo es weniger wichtig ist, wird grob
    > zusammengelegt. Die Mel-Filterbank sortiert die Energie eines Rahmens genauso in Fächer.

    ### Aufbau Schritt für Schritt

    1. **Bereich wählen:** untere Grenze $f_{min}$ (oft 0 Hz) und obere Grenze $f_{max}$ (höchstens die
       Nyquist-Frequenz $f_s/2$, Lektion 3).
    2. **In Mel umrechnen** und den Bereich in $M + 2$ **gleich weit auseinanderliegende** Punkte teilen
       ($M$ = Anzahl Filter). Diese Punkte zurück in Hertz rechnen.
    3. **Dreiecke bauen:** Filter $m$ beginnt bei Punkt $m-1$ (Gewicht 0), steigt bis Punkt $m$
       (Gewicht 1, Mittenfrequenz) und fällt bis Punkt $m+1$ wieder auf 0. Jedes Dreieck reicht also
       genau bis zur Mitte seiner Nachbarn: Die Filter **überlappen** zur Hälfte.

    Als Formel für das Gewicht des Filters $m$ bei der Frequenz $f$:

    $$H_m(f) = \begin{cases}
    \dfrac{f - f_{m-1}}{f_m - f_{m-1}} & \text{für } f_{m-1} \le f \le f_m \\[2ex]
    \dfrac{f_{m+1} - f}{f_{m+1} - f_m} & \text{für } f_m \le f \le f_{m+1} \\[2ex]
    0 & \text{sonst}
    \end{cases}$$

    **In Worten:** Auf der linken Flanke wächst das Gewicht gleichmässig von 0 auf 1, je näher $f$ an die
    Mitte $f_m$ kommt. Auf der rechten Flanke fällt es gleichmässig wieder auf 0. Ausserhalb des Dreiecks
    zählt die Frequenz für dieses Filter gar nicht.

    4. **Energie pro Band:** Für jeden Rahmen (Lektion 8) nimmt man das Leistungsspektrum $|X(k)|^2$,
       multipliziert es mit jedem Dreieck und summiert:

    $$E_m = \sum_{k} H_m(f_k)\,|X(k)|^2$$

    **In Worten:** Die Energie im Band $m$ ist eine gewichtete Summe der Energien aller FFT-Linien, die
    in sein Dreieck fallen. Linien in der Mitte zählen voll, Linien am Rand nur teilweise. Jedes Filter ist
    also ein **Bandpass** aus Lektion 10, nur sehr einfach gebaut, direkt im Spektrum.

    **Was dabei herauskommt:** Statt 257 Zahlen pro Rahmen nur noch $M$ Zahlen, typisch 20 bis 40 für MFCC
    (Davis & Mermelstein, 1980, verwendeten 20) und 64 bis 128 für neuronale Netze. Das ist eine starke
    **Datenreduktion**, die vor allem oben spart, wo das Ohr ohnehin grob hört.

    ### Demo B: Baue deine eigene Filterbank

    Stelle Anzahl der Filter, FFT-Länge und obere Grenze ein. Mit "linear" siehst du zum Vergleich gleich
    breite Filter in Hertz. Achte auf die Warnung zu **leeren Filtern**: Wenn ein Dreieck schmaler ist als
    der Abstand zwischen zwei FFT-Linien ($f_s / N_{FFT}$), kann es zwischen zwei Linien fallen und
    bekommt nie Energie.
    """)
    return


@app.cell
def _(mo):
    n_mels_b = mo.ui.slider(8, 128, value=26, step=1, label="Anzahl Filter M", show_value=True)
    n_fft_b = mo.ui.dropdown(["256", "512", "1024", "2048"], value="512", label="FFT-Länge N_FFT")
    fmax_b = mo.ui.slider(2000, 8000, value=8000, step=100, label="obere Grenze f_max (Hz)", show_value=True)
    abstand_b = mo.ui.dropdown(["Mel", "linear"], value="Mel", label="Verteilung der Filter")
    mo.vstack([mo.hstack([n_mels_b, fmax_b]), mo.hstack([n_fft_b, abstand_b])])
    return abstand_b, fmax_b, n_fft_b, n_mels_b


@app.cell
def _(SR, abstand_b, fmax_b, hz_zu_mel, mel_zu_hz, mo, n_fft_b, n_mels_b, np, plt):
    _nfft = int(n_fft_b.value)
    _M = n_mels_b.value
    _freqs = np.linspace(0, SR / 2, _nfft // 2 + 1)
    if abstand_b.value == "Mel":
        _punkte = mel_zu_hz(np.linspace(hz_zu_mel(0), hz_zu_mel(fmax_b.value), _M + 2))
    else:
        _punkte = np.linspace(0, fmax_b.value, _M + 2)

    _fb = np.zeros((_M, len(_freqs)))
    for _m in range(_M):
        _lo, _mi, _hi = _punkte[_m], _punkte[_m + 1], _punkte[_m + 2]
        _links = (_freqs - _lo) / (_mi - _lo)
        _rechts = (_hi - _freqs) / (_hi - _mi)
        _fb[_m] = np.maximum(0, np.minimum(_links, _rechts))

    _leer = int(np.sum(_fb.max(axis=1) == 0))
    _breiten = _punkte[2:] - _punkte[:-2]

    _fig, _ax = plt.subplots(2, 1, figsize=(11, 6), gridspec_kw={"height_ratios": [2, 1]})
    for _m in range(_M):
        _ax[0].plot(_freqs, _fb[_m], color="tab:red" if _fb[_m].max() == 0 else f"C{_m % 10}", lw=1)
    _ax[0].plot(_freqs, np.zeros_like(_freqs), "k|", ms=6, label=f"FFT-Linien (Abstand {SR / _nfft:.1f} Hz)")
    _ax[0].set_xlim(0, SR / 2)
    _ax[0].set_xlabel("Frequenz (Hz)")
    _ax[0].set_ylabel("Gewicht")
    _ax[0].set_title(f"{_M} Dreiecksfilter, verteilt nach {abstand_b.value}, abgetastet an {len(_freqs)} FFT-Linien")
    _ax[0].legend(loc="upper right", fontsize=8)

    _ax[1].bar(np.arange(_M), _breiten, color="tab:blue")
    _ax[1].axhline(SR / _nfft, color="tab:red", ls="--", label="Abstand der FFT-Linien")
    _ax[1].set_xlabel("Filternummer m")
    _ax[1].set_ylabel("Breite (Hz)")
    _ax[1].set_title("Breite jedes Dreiecks (Fuss zu Fuss)")
    _ax[1].legend(fontsize=8)
    plt.tight_layout()

    _hinweis = (
        f"**Achtung: {_leer} leere Filter** (rot, flach auf null). Sie liegen zwischen zwei FFT-Linien und "
        f"bekommen nie Energie. Weniger Filter oder eine längere FFT wählen."
        if _leer > 0 else "Keine leeren Filter."
    )
    mo.vstack([
        _fig,
        mo.md(
            f"Schmalstes Filter: **{_breiten.min():.0f} Hz**, breitestes Filter: **{_breiten.max():.0f} Hz**. "
            f"Aus {len(_freqs)} Zahlen pro Rahmen werden {_M}.  \n" + _hinweis
        ),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Was du sehen solltest:** Bei 26 Mel-Filtern bis 8000 Hz ist das unterste Dreieck nur etwa
    140 Hz breit, das oberste fast 1500 Hz. Bei "linear" sind alle gleich breit. Stell 128 Filter und
    $N_{FFT} = 256$ ein: Unten werden mehrere Filter rot, weil der Linienabstand von 62,5 Hz grösser ist
    als ihre Breite. librosa warnt in diesem Fall mit *"Empty filters detected"*.

    ## 4. Vom Spektrogramm zum Log-Mel-Spektrogramm

    Macht man Schritt 4 für **jeden Rahmen**, entsteht das **Mel-Spektrogramm**: Zeit nach rechts, Mel-Bänder
    nach oben, Farbe = Energie. Fast immer nimmt man danach den **Logarithmus** (in dB, Lektion 4):

    $$\text{LogMel}_m = 10 \cdot \log_{10}\!\left(E_m + \varepsilon\right)$$

    **In Worten:** Die Bandenergie wird in Dezibel umgerechnet. Das kleine $\varepsilon$ (zum Beispiel
    $10^{-10}$) verhindert, dass bei völliger Stille der Logarithmus von null berechnet wird, der minus
    unendlich wäre.

    **Warum der Logarithmus?** Aus zwei Gründen:

    1. **Wie wir hören:** Auch die Lautstärke empfinden wir ungefähr logarithmisch (Lektion 4, Dezibel).
       Ohne Logarithmus würden die lauten Vokale alles überstrahlen.
    2. **Quelle und Filter werden addiert statt multipliziert:** Im Spektrum ist Sprache Quelle **mal**
       Filter (Lektion 2). Der Logarithmus macht daraus Quelle **plus** Filter. Diese Trennung nutzt das
       Cepstrum in Lektion 12.

    **Pre-Emphasis davor:** Weil das Sprachspektrum um etwa 6 dB pro Oktave abfällt (Lektion 10), wird vor
    der Filterbank oft eine Pre-Emphasis mit 0,97 angewendet, damit die oberen Bänder nicht nur Rauschen
    zeigen (Young et al., 2006).

    ### Was geht verloren?

    - **Oben verschmiert:** Ein Mel-Filter bei 6 kHz ist über 1000 Hz breit. Alles, was darin passiert,
      wird zu **einer Zahl**. Einzelne Harmonische oder feine Strukturen im Rauschen eines s sieht man dort
      nicht mehr.
    - **Unten bleibt Feinstruktur:** Bei vielen Filtern sind die unteren Bänder schmaler als der
      Harmonischenabstand (F0 etwa 100 bis 250 Hz). Dann sieht man dort die einzelnen Harmonischen noch.
      Das Mel-Spektrogramm enthält dann also **noch etwas Quelle**, nicht nur Filter. Wer nur die
      Formanten will, nimmt weniger, breitere Bänder.
    - **Die Phase** (Lektion 7) wird weggeworfen, es bleibt nur die Energie.
    - **Kein F0-Messgerät:** Die Mel-Skala beschreibt, wie die **Frequenzachse** eingeteilt wird. Sie
      misst nicht die Tonhöhe der Stimme. F0 bestimmt man mit eigenen Verfahren (Lektion 13).

    ### Demo C: Spektrogramm gegen Mel-Spektrogramm

    Unsere künstliche Aufnahme aus Lektion 10 (Vokal a, dann s, dann Vokal i, Männerstimme um 110 Hz).
    Oben links das gewöhnliche Spektrogramm mit linearer Achse, oben rechts das Log-Mel-Spektrogramm.
    Unten ein **einzelner Rahmen**: graue Linie das FFT-Spektrum, rote Punkte die Mel-Bänder (mittlere
    Leistung im Band, an ihrer Mittenfrequenz gezeichnet). Verschiebe den Rahmen und ändere die Anzahl
    der Bänder.
    """)
    return


@app.cell
def _(SR, lfilter, np):
    def _resonanz(x, fm, bw=90, sr=SR):
        r = np.exp(-np.pi * bw / sr)
        th = 2 * np.pi * fm / sr
        return lfilter([1 - r], [1, -2 * r * np.cos(th), r * r], x)

    def vokal(dauer, f0_start, f0_ende, formanten, sr=SR):
        # Quelle: Pulsfolge (Stimmlippen), Filter: Formanten (Quelle-Filter-Modell, Lektion 2)
        n = int(dauer * sr)
        f0 = np.linspace(f0_start, f0_ende, n)
        phase = np.cumsum(f0 / sr)
        q = (np.diff(np.floor(phase), prepend=0) > 0).astype(float)
        x = lfilter([1.0], [1.0, -0.97], q)
        for fm in formanten:
            x = _resonanz(x, fm)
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
        x = pegel * x / np.max(np.abs(x))
        rampe = np.minimum(1, np.minimum(np.arange(n), n - np.arange(n)) / (0.01 * sr))
        return x * rampe

    # Formanten nach Peterson & Barney (1952), Männerstimme
    _A = (730, 1090, 2440, 3400)
    _I = (270, 2290, 3010, 3600)
    stimme = np.concatenate([
        vokal(0.6, 110, 120, _A),
        rauschen(0.25, 4000, 7800, 0.35, seed=1),
        vokal(0.5, 120, 100, _I),
    ])
    return (stimme,)


@app.cell
def _(mo):
    n_mels_c = mo.ui.slider(10, 100, value=40, step=1, label="Anzahl Mel-Bänder", show_value=True)
    rahmen_zeit = mo.ui.slider(0.05, 1.30, value=0.30, step=0.01, label="Zeitpunkt des Rahmens (s)", show_value=True)
    pre_c = mo.ui.switch(label="Pre-Emphasis 0,97 vor der Filterbank", value=True)
    mo.vstack([mo.hstack([n_mels_c, rahmen_zeit]), pre_c])
    return n_mels_c, pre_c, rahmen_zeit


@app.cell
def _(
    SR,
    als_wav,
    librosa,
    lfilter,
    mo,
    n_mels_c,
    np,
    plt,
    pre_c,
    rahmen_zeit,
    stimme,
    warnings,
):
    _N_FFT, _WIN, _HOP = 512, 400, 160  # 32 ms FFT, 25 ms Fenster, 10 ms Schritt (Lektion 8)
    _x = lfilter([1.0, -0.97], [1.0], stimme) if pre_c.value else stimme
    _S = np.abs(librosa.stft(_x, n_fft=_N_FFT, hop_length=_HOP, win_length=_WIN, window="hann", center=True)) ** 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _fb = librosa.filters.mel(sr=SR, n_fft=_N_FFT, n_mels=n_mels_c.value, fmin=0, fmax=SR / 2, htk=True, norm=None)
    _E = _fb @ _S
    _mitten = librosa.mel_frequencies(n_mels=n_mels_c.value + 2, fmin=0, fmax=SR / 2, htk=True)[1:-1]
    _freqs = librosa.fft_frequencies(sr=SR, n_fft=_N_FFT)
    _zeiten = librosa.frames_to_time(np.arange(_S.shape[1]), sr=SR, hop_length=_HOP)
    _ref = _S.max()
    _S_db = 10 * np.log10(_S / _ref + 1e-10)
    _E_db = 10 * np.log10(_E / _E.max() + 1e-10)

    _fig, _ax = plt.subplots(2, 2, figsize=(11, 7.5))
    _ax[0, 0].pcolormesh(_zeiten, _freqs, _S_db, vmin=-70, vmax=0, shading="auto", cmap="Greys")
    _ax[0, 0].axvline(rahmen_zeit.value, color="tab:red", ls="--")
    _ax[0, 0].set_xlabel("Zeit (s)")
    _ax[0, 0].set_ylabel("Frequenz (Hz, linear)")
    _ax[0, 0].set_title(f"Spektrogramm: {_S.shape[0]} Frequenzlinien pro Rahmen")

    _ax[0, 1].pcolormesh(_zeiten, np.arange(n_mels_c.value), _E_db, vmin=-70, vmax=0, shading="auto", cmap="Greys")
    _ax[0, 1].axvline(rahmen_zeit.value, color="tab:red", ls="--")
    _ticks = [t for t in (100, 500, 1000, 2000, 4000, 8000) if t <= _mitten.max() + 1]
    _ax[0, 1].set_yticks(np.interp(_ticks, _mitten, np.arange(n_mels_c.value)), [str(t) for t in _ticks])
    _ax[0, 1].set_xlabel("Zeit (s)")
    _ax[0, 1].set_ylabel("Mel-Band (beschriftet in Hz)")
    _ax[0, 1].set_title(f"Log-Mel-Spektrogramm: {n_mels_c.value} Bänder pro Rahmen")

    _k = int(np.argmin(np.abs(_zeiten - rahmen_zeit.value)))
    _mittel = _E[:, _k] / np.maximum(_fb.sum(axis=1), 1e-12)
    _ax[1, 0].plot(_freqs, 10 * np.log10(_S[:, _k] / _ref + 1e-10), color="gray", lw=1, label="FFT-Spektrum")
    _ax[1, 0].plot(_mitten, 10 * np.log10(_mittel / _ref + 1e-10), "o-", color="tab:red", ms=4, label="Mel-Bänder")
    _ax[1, 0].set_xlim(0, SR / 2)
    _ax[1, 0].set_ylim(-90, 5)
    _ax[1, 0].set_xlabel("Frequenz (Hz, linear)")
    _ax[1, 0].set_ylabel("Leistung (dB)")
    _ax[1, 0].set_title(f"Ein Rahmen bei {_zeiten[_k]:.2f} s")
    _ax[1, 0].legend(fontsize=8)

    _ax[1, 1].plot(_freqs, 10 * np.log10(_S[:, _k] / _ref + 1e-10), color="gray", lw=1)
    _ax[1, 1].plot(_mitten, 10 * np.log10(_mittel / _ref + 1e-10), "o-", color="tab:red", ms=4)
    _ax[1, 1].set_xlim(0, 1500)
    _ax[1, 1].set_ylim(-90, 5)
    _ax[1, 1].set_xlabel("Frequenz (Hz), Ausschnitt bis 1500 Hz")
    _ax[1, 1].set_title("Zoom: sieht man unten noch Harmonische?")
    plt.tight_layout()

    _anteil_unter_1k = np.mean(_mitten < 1000)
    mo.vstack([
        _fig,
        mo.md(
            f"Datenmenge: {_S.shape[0]} Zahlen pro Rahmen im Spektrogramm, **{n_mels_c.value}** im "
            f"Mel-Spektrogramm (Faktor {_S.shape[0] / n_mels_c.value:.1f} weniger). "
            f"**{_anteil_unter_1k:.0%}** der Mel-Bänder liegen unter 1000 Hz, obwohl das nur "
            f"{1000 / (SR / 2):.0%} des Frequenzbereichs ist."
        ),
        mo.audio(als_wav(_x)),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Was du sehen solltest:**

    - Im Log-Mel-Spektrogramm nimmt der Bereich unter 1000 Hz etwa ein Drittel der Höhe ein, im linearen
      Spektrogramm nur ein Achtel. Die Mel-Achse **zoomt** auf das Gebiet von F0 und F1.
    - Setz den Rahmen in das a (0,3 s) und schau in den Zoom: Bei 80 Bändern folgen die roten Punkte unten
      noch den einzelnen Harmonischen im Abstand von etwa 115 Hz. Bei 20 Bändern sieht man nur noch die
      **Hüllkurve**, also die Formanten.
    - Setz den Rahmen in das s (etwa 0,7 s): Das breite Rauschen oberhalb von 4 kHz wird von wenigen, sehr
      breiten Bändern zusammengefasst. Feine Unterschiede im Rauschen gehen dort verloren.
    - Schalte die Pre-Emphasis aus: Die oberen Bänder werden deutlich dunkler bzw. schwächer.

    ## 5. Wichtige Zahlen und Faustregeln

    | Grösse | Wert |
    |---|---|
    | Bezugspunkt der Mel-Skala | 1000 Hz = 1000 Mel |
    | Formel (HTK) | $m = 2595 \log_{10}(1 + f/700)$; Knick bei etwa 700 Hz |
    | 8000 Hz | etwa 2840 Mel |
    | gleicher Schritt 100 Hz | bei 100 Hz etwa 133 Mel, bei 5000 Hz etwa 20 Mel |
    | Breite der Hörfilter (ERB) | etwa 35 Hz bei 100 Hz, 133 Hz bei 1 kHz, 456 Hz bei 4 kHz (Glasberg & Moore, 1990) |
    | kritische Bänder (Bark) | 24 über den Hörbereich (Zwicker, 1961) |
    | Anzahl Mel-Filter | 20 bis 40 für MFCC, 64 bis 128 für Deep Learning |
    | 40 Filter bis 8 kHz | unterstes etwa 90 Hz breit, oberstes etwa 1000 Hz breit |
    | Linienabstand der FFT | $f_s / N_{FFT}$; bei 16 kHz und 512 Punkten 31,25 Hz |
    | Faustregel leere Filter | unterstes Filter muss breiter sein als etwa zwei FFT-Linienabstände |
    | typische Einstellung Sprache 16 kHz | Fenster 25 ms, Schritt 10 ms, $N_{FFT}$ 512, 40 bis 80 Bänder, $f_{max}$ 8000 Hz |

    ## 6. Typische Fehler und Missverständnisse

    - **"Die Mel-Skala misst die Tonhöhe der Stimme."** Nein. Sie teilt die Frequenzachse ein. Ein
      Mel-Spektrogramm zeigt Energie in Bändern, F0 muss man getrennt bestimmen (Lektion 13).
    - **Zu viele Bänder für eine kurze FFT:** Unten entstehen leere Filter (Demo B). Die Werte dort sind
      dann immer null bzw. nach dem Logarithmus konstant sehr klein, und ein Modell lernt Unsinn.
    - **$f_{max}$ über $f_s/2$:** Oberhalb der Nyquist-Frequenz gibt es keine Information (Lektion 3).
      Bei Telefonaufnahmen (8 kHz Abtastung) ist sogar alles über etwa 3400 Hz leer (Lektion 10).
    - **Verschiedene Mel-Varianten mischen:** HTK-Formel und Slaney-Variante liefern verschiedene
      Filtermitten, und librosa normiert standardmässig die Fläche der Dreiecke (`norm="slaney"`), HTK
      nicht. Merkmale aus verschiedenen Programmen sind deshalb nicht direkt vergleichbar.
    - **Logarithmus ohne $\varepsilon$:** In stillen Abschnitten entsteht minus unendlich.
    - **"Mel ist für Maschinen immer besser."** Mel ist eine **Datenreduktion nach dem Vorbild des Ohrs**.
      Wenn die wichtige Information bei hohen Frequenzen in feinen Details steckt, wirft die Mel-Skala
      genau diese weg. Ein Messgerät muss nicht hören wie ein Mensch.
    - **Mel-Filterbank mit Fensterung verwechseln:** Das Fenster schneidet in der **Zeit** (Lektion 8),
      die Filterbank fasst in der **Frequenz** zusammen.

    ## 7. Bezug zu anderen Lektionen und zur Klinik

    - **Lektion 2:** Quelle mal Filter; das Log-Mel-Spektrogramm zeigt vor allem die Filter-Hüllkurve
      (Formanten), bei vielen Bändern unten auch noch Harmonische der Quelle.
    - **Lektion 4:** Der Logarithmus ist die dB-Umrechnung.
    - **Lektion 7 bis 9:** Die Filterbank arbeitet auf dem Leistungsspektrum jedes STFT-Rahmens.
    - **Lektion 10:** Jedes Mel-Filter ist ein Bandpass; Pre-Emphasis kommt davor.
    - **Ausblick:** Lektion 12 macht aus dem Log-Mel-Spektrum mit einer weiteren Transformation die
      **MFCC** (Davis & Mermelstein, 1980). Lektion 22 nutzt Log-Mel-Spektrogramme als "Bilder" für
      neuronale Netze (SpecAugment, Park et al., 2019).

    **Sprache als Biomarker:**

    - Log-Mel-Spektrogramme sind heute die häufigste Eingabe für Deep-Learning-Modelle, die Parkinson an der
      Stimme erkennen sollen. Rahmatallah et al. (2025) verglichen mit vortrainierten neuronalen Netzen
      lineare und Mel-Spektrogramme eines gehaltenen a und fanden für Mel nur einen **kleinen**, aber
      statistisch signifikanten Vorteil. Mel ist also kein Zaubertrick, sondern eine Designentscheidung.
    - Dieselben Autoren warnen vor zwei Fallstricken, die mit der Filterbank nichts zu tun haben, aber die
      Ergebnisse stark beschönigen können: Altersunterschiede zwischen Patienten und Kontrollen und
      Ausschnitte derselben Person in Trainings- und Testdaten (Identitätsverwechslung; mehr dazu in
      Lektion 20).
    - Viele Stimmstörungen zeigen sich als **Rauschen bei hohen Frequenzen**, zum Beispiel eine behauchte
      Stimme (Patman et al., 2025). Genau dort fasst die Mel-Filterbank sehr breit zusammen. Wer gezielt
      solche Merkmale untersucht, sollte prüfen, ob mehr Bänder, eine lineare Achse oder spezielle
      Stimmqualitätsmasse (Lektion 15) besser passen.
    - Die Mel-Skala stammt aus Hörversuchen mit wenigen normalhörenden Personen. Für die Wahrnehmung von
      Intonation passt die ERB-Skala besser (Hermes & van Gestel, 1991). Wer Prosodie klinisch beurteilt
      (zum Beispiel monotone Sprache bei Parkinson oder Depression, Lektion 16), sollte F0-Verläufe in
      Halbtönen oder ERB angeben, nicht in Mel-Bändern ablesen.
    - Wie in Lektion 10 gilt: Die Einstellungen (Anzahl Bänder, $f_{min}$, $f_{max}$, Variante,
      Normierung, Pre-Emphasis) gehören in jede Methodenbeschreibung, sonst sind Studien nicht vergleichbar.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8. Übung: Mel-Filterbank von Hand

    Baue die Filterbank selbst, nur mit numpy, und vergleiche sie mit librosa.

    1. Schreibe `mein_hz_zu_mel(f)` und `mein_mel_zu_hz(m)` nach den Formeln in Abschnitt 2.
    2. Erzeuge `M + 2 = 28` Punkte, gleichmässig verteilt auf der Mel-Skala zwischen 0 Hz und 8000 Hz,
       und rechne sie zurück in Hertz (`np.linspace` auf der Mel-Skala).
    3. Baue die Matrix `meine_fb` mit Form `(26, 257)`: Zeile `m` ist das Dreieck mit Fusspunkten
       `punkte[m]` und `punkte[m+2]` und Spitze bei `punkte[m+1]`, ausgewertet an den FFT-Frequenzen
       `freqs = np.linspace(0, 8000, 257)`.
       Tipp: linke Flanke `(freqs - lo) / (mitte - lo)`, rechte Flanke `(hi - freqs) / (hi - mitte)`,
       dann `np.maximum(0, np.minimum(links, rechts))`.
    4. Die Zelle vergleicht mit `librosa.filters.mel(..., htk=True, norm=None)`. Wenn alles stimmt,
       erscheint **True**.
    5. Bonus: Welche Mittenfrequenz hat das 13. Filter (Index 12)? Liegt es über oder unter 1000 Hz?
    """)
    return


@app.cell
def _(SR, librosa, mo, np):
    # DEINE LÖSUNG
    def mein_hz_zu_mel(f):
        return None  # Formel aus Abschnitt 2

    def mein_mel_zu_hz(m):
        return None  # Umkehrformel

    freqs_uebung = np.linspace(0, SR / 2, 257)
    meine_fb = None  # Matrix (26, 257) mit den Dreiecken

    _ref = librosa.filters.mel(sr=SR, n_fft=512, n_mels=26, fmin=0, fmax=SR / 2, htk=True, norm=None)
    if meine_fb is None:
        _ausgabe = mo.md("*Noch nicht ausgefüllt.*")
    else:
        _ausgabe = mo.md(
            f"Form deiner Matrix: {np.shape(meine_fb)} (erwartet (26, 257))  \n"
            f"Stimmt mit librosa überein: **{np.shape(meine_fb) == _ref.shape and np.allclose(meine_fb, _ref, atol=1e-6)}**"
        )
    _ausgabe
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion({
        "Lösung anzeigen": mo.md(r"""
```python
def mein_hz_zu_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=float) / 700.0)

def mein_mel_zu_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m, dtype=float) / 2595.0) - 1.0)

freqs_uebung = np.linspace(0, SR / 2, 257)
M = 26
punkte = mein_mel_zu_hz(np.linspace(mein_hz_zu_mel(0), mein_hz_zu_mel(SR / 2), M + 2))

meine_fb = np.zeros((M, len(freqs_uebung)))
for m in range(M):
    lo, mitte, hi = punkte[m], punkte[m + 1], punkte[m + 2]
    links = (freqs_uebung - lo) / (mitte - lo)
    rechts = (hi - freqs_uebung) / (hi - mitte)
    meine_fb[m] = np.maximum(0, np.minimum(links, rechts))

print(punkte[13])  # Mittenfrequenz des 13. Filters (Index 12)
```

Die Mittenfrequenz des 13. Filters liegt bei etwa **1655 Hz**, also schon über 1000 Hz. Trotzdem haben
9 der 26 Filter ihre Mitte unter 1000 Hz, also gut ein Drittel der Filter im untersten Achtel des
Frequenzbereichs, und die Hälfte der Filter liegt unter etwa 1700 Hz. Genau das
ist die Idee der Mel-Skala: viele schmale Fächer dort, wo F0, F1 und die tiefen Harmonischen liegen,
wenige breite Fächer oben. Achtung bei der Zählung: `punkte[0]` ist nur der linke Fuss des ersten
Filters, die Mitte von Filter `m` ist `punkte[m + 1]`.
""")
    })
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9. Verständnisfragen

    Beantworte jede Frage **in eigenen Worten** und kopiere die Antworten danach in den Chat.

    **Frage 1.** Erkläre einem Kollegen ohne Technikhintergrund mit einer **eigenen** Analogie (nicht
    Taschengeld, nicht Poststelle), warum eine Mel-Filterbank bei tiefen Frequenzen schmale und bei hohen
    Frequenzen breite Filter hat. Sag ihm auch ehrlich, welche Information dabei verloren geht.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_1 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_1, mo.accordion({"Hinweis": mo.md(
        "Denke an etwas aus deinem Alltag, bei dem nahe Dinge genau und ferne Dinge grob unterschieden "
        "werden. Was passiert mit zwei verschiedenen Frequenzen, die im selben breiten Filter landen? "
        "Schau in Demo C auf das s."
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Frage 2.** Ein Kommilitone sagt: "Die Mel-Skala ist die Tonhöhen-Skala. Also kann ich die F0 einer
    Patientin direkt aus ihrem Mel-Spektrogramm ablesen, und wenn ich nur 20 Bänder nehme, ist das auch
    egal." Was ist an dieser Aussage richtig, was ist falsch, und warum?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_2 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_2, mo.accordion({"Hinweis": mo.md(
        "Unterscheide die Einteilung der Frequenzachse von der Grundfrequenz einer Stimme (Lektion 2). "
        "Wie breit ist das unterste Filter bei 20 Bändern, und wie gross ist der Abstand der "
        "Harmonischen? Probiere es im Zoom von Demo C mit 20 und mit 80 Bändern."
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Frage 3.** Ein Forschungsteam will eine **behauchte Stimme** erkennen, deren Merkmal vor allem
    zusätzliches Rauschen zwischen 4 und 8 kHz ist. Es nimmt 20 Mel-Bänder bis 8 kHz und argumentiert:
    "Das Ohr macht es ja auch so." Was würde mit der gesuchten Information passieren, warum ist das
    Argument mit dem Ohr für ein Messverfahren nicht ausreichend, und was würdest du konkret ändern?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_3 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_3, mo.accordion({"Hinweis": mo.md(
        "Wie viele der 20 Bänder liegen zwischen 4 und 8 kHz, und wie breit sind sie (Demo B)? Was will "
        "ein Messgerät erreichen, was will das Ohr erreichen? Denke an Alternativen aus dieser und der "
        "letzten Lektion (Anzahl Bänder, lineare Achse, Spektralneigung)."
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Literatur

    - Davis, S., & Mermelstein, P. (1980). Comparison of parametric representations for monosyllabic word recognition in continuously spoken sentences. *IEEE Transactions on Acoustics, Speech, and Signal Processing, 28*(4), 357 bis 366.
    - Fletcher, H. (1940). Auditory patterns. *Reviews of Modern Physics, 12*(1), 47 bis 65.
    - Glasberg, B. R., & Moore, B. C. J. (1990). Derivation of auditory filter shapes from notched-noise data. *Hearing Research, 47*(1 bis 2), 103 bis 138.
    - Greenwood, D. D. (1990). A cochlear frequency-position function for several species: 29 years later. *Journal of the Acoustical Society of America, 87*(6), 2592 bis 2605.
    - Hermes, D. J., & van Gestel, J. C. (1991). The frequency scale of speech intonation. *Journal of the Acoustical Society of America, 90*(1), 97 bis 102. doi:10.1121/1.402397
    - McFee, B., Raffel, C., Liang, D., et al. (2015). librosa: Audio and music signal analysis in Python. *Proceedings of the 14th Python in Science Conference*, 18 bis 25.
    - O'Shaughnessy, D. (1987). *Speech Communication: Human and Machine.* Reading, MA: Addison-Wesley.
    - Park, D. S., Chan, W., Zhang, Y., et al. (2019). SpecAugment: A simple data augmentation method for automatic speech recognition. *Proceedings of Interspeech 2019*, 2613 bis 2617.
    - Patman, C., Foulkes, P., & McDougall, K. (2025). Acoustic methods for analysing breathy and whispery voices: a systematic review. *Phonetica.* doi:10.1515/phon-2025-0007
    - Peterson, G. E., & Barney, H. L. (1952). Control methods used in a study of the vowels. *Journal of the Acoustical Society of America, 24*(2), 175 bis 184.
    - Rahmatallah, Y., Kemp, A. S., et al. (2025). Pre-trained convolutional neural networks identify Parkinson's disease from spectrogram images of voice samples. *Scientific Reports, 15.* doi:10.1038/s41598-025-92105-6
    - Slaney, M. (1998). *Auditory Toolbox, Version 2* (Technical Report 1998-010). Interval Research Corporation.
    - Stevens, S. S., Volkmann, J., & Newman, E. B. (1937). A scale for the measurement of the psychological magnitude pitch. *Journal of the Acoustical Society of America, 8*(3), 185 bis 190. doi:10.1121/1.1915893
    - Stevens, S. S., & Volkmann, J. (1940). The relation of pitch to frequency: A revised scale. *American Journal of Psychology, 53*(3), 329 bis 353.
    - Traunmüller, H. (1990). Analytical expressions for the tonotopic sensory scale. *Journal of the Acoustical Society of America, 88*(1), 97 bis 100.
    - Young, S., Evermann, G., Gales, M., et al. (2006). *The HTK Book* (Version 3.4). Cambridge University Engineering Department.
    - Zwicker, E. (1961). Subdivision of the audible frequency range into critical bands (Frequenzgruppen). *Journal of the Acoustical Society of America, 33*(2), 248.
    """)
    return


if __name__ == "__main__":
    app.run()
