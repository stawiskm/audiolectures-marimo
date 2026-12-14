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
    from scipy.signal import butter, freqz, lfilter, sosfilt, sosfiltfilt, sosfreqz, stft, welch

    # Chrome kennt den WAV-Namen von Python 3.14 nicht. Ohne diese Zeile bleiben die Töne stumm.
    mimetypes.add_type("audio/wav", ".wav")

    return (
        butter,
        freqz,
        io,
        lfilter,
        mo,
        np,
        plt,
        sosfilt,
        sosfiltfilt,
        sosfreqz,
        stft,
        wavfile,
        welch,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lektion 10: Filter (Tiefpass, Hochpass, Pre-Emphasis)

    *Modul 2: Signalverarbeitung*

    **Rückblick:** In Lektion 9 haben wir das Spektrogramm gelesen wie eine Landkarte: Breitband zeigt
    Formanten und Pulsstreifen, Schmalband die einzelnen Harmonischen. Dabei war auffällig, dass die
    hohen Formanten (F3, F4) und das s oft blass sind, während unten alles dunkel ist. Heute lernen
    wir, wie man gezielt Frequenzen **wegnimmt oder anhebt**: mit Filtern.

    ## Lernziele

    Nach dieser Lektion kannst du

    1. in eigenen Worten erklären, was ein Filter ist und was **Tiefpass**, **Hochpass** und **Bandpass** mit einer Sprachaufnahme machen,
    2. einen **Frequenzgang** lesen: Durchlassbereich, Sperrbereich, **Grenzfrequenz** (-3 dB) und **Flankensteilheit** (Ordnung),
    3. begründen, warum ein Filter das Signal auch **verzögert** und wann man deshalb vorwärts und rückwärts filtert,
    4. erklären, warum man Sprache oft mit **Pre-Emphasis** vorbehandelt und was die Zahl 0,97 bedeutet,
    5. an klinischen Beispielen zeigen, warum jede Filterentscheidung (auch das Mikrofon und das Telefon) Messwerte wie Spektralneigung, Shimmer oder HNR verändern kann.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Was ist ein Filter?

    Ein **Filter** ist eine Rechenvorschrift, die manche Frequenzen eines Signals durchlässt und
    andere abschwächt. Aus Lektion 7 wissen wir: Jedes Signal ist eine Summe von Sinuswellen. Ein
    Filter dreht für jede dieser Sinuswellen einen eigenen **Lautstärkeregler**.

    > **Alltagsbeispiel:** Die Party beim Nachbarn. Durch die Wand hörst du nur noch das
    > Wummern des Basses, Stimmen und Hi-Hats sind weg. Die Wand ist ein **Tiefpass**: Tiefes geht
    > durch, Hohes wird geschluckt. Umgekehrt klingt Musik aus einem winzigen Handylautsprecher
    > dünn und blechern, weil der Lautsprecher den Bass nicht abstrahlen kann: ein **Hochpass**.

    > **Analogie:** ein Sieb in der Küche. Ein Sieb lässt Teilchen einer bestimmten Grösse durch und
    > hält andere zurück. Ein Filter macht dasselbe mit Frequenzen. Die **Maschenweite** entspricht der
    > Grenzfrequenz, und wie **sauber** das Sieb trennt, entspricht der Flankensteilheit.

    Die drei Grundtypen:

    | Typ | lässt durch | sperrt | Beispiel in der Sprachanalyse |
    |---|---|---|---|
    | **Tiefpass** | unterhalb der Grenzfrequenz | oberhalb | Anti-Aliasing vor dem Abtasten (Lektion 3), Rauschen wegnehmen |
    | **Hochpass** | oberhalb | unterhalb | Netzbrummen (50 Hz), Trittschall, Wind, Gleichanteil (DC-Offset, Lektion 6) entfernen |
    | **Bandpass** | dazwischen | unten und oben | Telefonkanal (ca. 300 bis 3400 Hz), Analyse nur eines Bereichs |

    ### Das einfachste Filter überhaupt

    Ein Filter muss nicht kompliziert sein. Nimm von zwei Nachbarwerten den Mittelwert:

    $$y[n] = \tfrac{1}{2}\,\big(x[n] + x[n-1]\big)$$

    **In Worten:** Der neue Wert $y$ an der Stelle $n$ ist der Durchschnitt aus dem aktuellen
    Eingangswert $x[n]$ und dem Wert davor $x[n-1]$. Langsame (tiefe) Schwingungen ändern sich
    zwischen zwei Abtastwerten kaum, der Mittelwert lässt sie fast unverändert. Schnelle (hohe)
    Schwingungen wechseln dauernd das Vorzeichen, plus und minus heben sich im Mittel auf. Das ist ein
    **Tiefpass**.

    Nimmst du statt der Summe die **Differenz**,

    $$y[n] = x[n] - x[n-1],$$

    dann passiert das Gegenteil: Bei langsamen Schwingungen sind zwei Nachbarwerte fast gleich, die
    Differenz ist fast null. Bei schnellen Schwingungen ist der Unterschied gross. Das ist ein
    **Hochpass**. Diese Differenz wird uns bei der Pre-Emphasis wieder begegnen.

    ## 2. Den Frequenzgang lesen

    Der **Frequenzgang** $|H(f)|$ ist die Kennlinie eines Filters: Für jede Frequenz $f$ sagt er, mit
    welchem Faktor die Amplitude multipliziert wird. Meist zeigt man ihn in dB (Lektion 4):

    $$\text{Verstärkung in dB} = 20 \cdot \log_{10} |H(f)|$$

    **In Worten:** Faktor 1 bedeutet 0 dB (unverändert), Faktor 0,5 sind etwa -6 dB, Faktor 0,1
    sind -20 dB, Faktor 0,01 sind -40 dB.

    - **Durchlassbereich:** Hier liegt die Kurve bei etwa 0 dB.
    - **Sperrbereich:** Hier fällt die Kurve weit nach unten.
    - **Grenzfrequenz** $f_c$: per Konvention die Stelle, an der die Kurve **3 dB** unter dem
      Durchlassbereich liegt (Amplitude mal 0,71, Leistung halbiert). Ein Filter ist also **keine
      Mauer**: Bei $f_c$ ist schon etwas abgeschwächt, knapp dahinter ist noch einiges vorhanden.
    - **Flankensteilheit:** Wie schnell die Kurve nach $f_c$ abfällt. Sie hängt an der **Ordnung** $N$.

    Ein in der Sprachanalyse sehr verbreitetes Filter ist das **Butterworth-Filter** (Butterworth,
    1930). Es ist im Durchlassbereich besonders flach, also ohne Wellen. Sein Frequenzgang als
    Tiefpass lautet

    $$|H(f)| = \frac{1}{\sqrt{1 + (f/f_c)^{2N}}}$$

    **In Worten:** Weit unterhalb von $f_c$ ist der Bruch $f/f_c$ winzig, die Wurzel ist fast 1, das
    Filter lässt durch. Genau bei $f = f_c$ steht unter der Wurzel $1 + 1 = 2$, die Amplitude ist
    $1/\sqrt{2} \approx 0{,}71$, das sind die -3 dB. Weit oberhalb wird $(f/f_c)^{2N}$ riesig und die
    Amplitude winzig, und zwar umso schneller, je grösser die Ordnung $N$.

    **Faustregel:** Jede Ordnung bringt etwa **6 dB pro Oktave** (20 dB pro Dekade) zusätzliche
    Flankensteilheit. Ordnung 4 dämpft also eine Oktave oberhalb von $f_c$ um etwa 24 dB.

    ### Demo A: Filter-Spielplatz

    Unten steht eine künstliche "Aufnahme" aus drei Teilen: Vokal **a**, ein **s**, Vokal **i**.
    Sie ist absichtlich schlecht: Es liegt ein **Netzbrummen** bei 50 Hz (plus 150 Hz) darunter, wie
    bei einem schlecht geerdeten Laptop, und ein leises **Rauschen** ganz oben (Elektronik).
    Probiere:

    1. **Hochpass** bei ca. 70 Hz: Das Brummen verschwindet, die Stimme bleibt.
    2. **Tiefpass** bei 3000 Hz: Das Rauschen ist weg, aber das **s** auch!
    3. **Bandpass** 300 bis 3400 Hz: So klingt Telefon.
    4. Die Ordnung von 1 auf 8: Wie ändert sich die Kurve?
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
        # Quelle: Pulsfolge (Stimmlippen), etwa -6 dB pro Oktave; Filter: Formanten (Lektion 2)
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
        x = pegel * x / np.max(np.abs(x))
        rampe = np.minimum(1, np.minimum(np.arange(n), n - np.arange(n)) / (0.01 * sr))
        return x * rampe

    # Formanten nach Peterson & Barney (1952), Männerstimme
    A = (730, 1090, 2440, 3400)
    I = (270, 2290, 3010, 3600)
    return A, I, SR, als_wav, rauschen, vokal


@app.cell
def _(A, I, SR, np, rauschen, vokal):
    # Saubere Stimme: a, s, i
    stimme = np.concatenate([
        vokal(0.6, 110, 120, A),
        rauschen(0.25, 4000, 7800, 0.35, seed=1),
        vokal(0.5, 120, 100, I),
    ])
    _t = np.arange(len(stimme)) / SR
    # Störungen: Netzbrummen 50 Hz plus 150 Hz, Elektronikrauschen ganz oben
    brummen = 0.25 * np.sin(2 * np.pi * 50 * _t) + 0.08 * np.sin(2 * np.pi * 150 * _t)
    zischen = rauschen(len(stimme) / SR, 6000, 7900, 0.06, seed=9)
    aufnahme = stimme + brummen + zischen
    return aufnahme, stimme


@app.cell
def _(SR, np, stft):
    def zeichne_spektrogramm(x, ax, titel, fenster_ms=5, fmax=8000, dyn=70):
        n = int(fenster_ms / 1000 * SR)
        hop = int(0.002 * SR)
        f, t, Z = stft(x, fs=SR, window="hann", nperseg=n, noverlap=n - hop, nfft=1024)
        db = 20 * np.log10(np.abs(Z) / np.abs(Z).max() + 1e-9)
        ax.pcolormesh(t, f, db, vmin=-dyn, vmax=0, shading="auto", cmap="Greys")
        ax.set_ylim(0, fmax)
        ax.set_xlabel("Zeit (s)")
        ax.set_ylabel("Frequenz (Hz)")
        ax.set_title(titel)

    return (zeichne_spektrogramm,)


@app.cell
def _(mo):
    filtertyp = mo.ui.dropdown(["Hochpass", "Tiefpass", "Bandpass"], value="Hochpass", label="Filtertyp")
    grenze_unten = mo.ui.slider(20, 4000, value=70, step=10, label="Grenzfrequenz (Hz), bei Bandpass untere", show_value=True)
    grenze_oben = mo.ui.slider(500, 7900, value=3400, step=100, label="obere Grenze (nur Bandpass, Hz)", show_value=True)
    ordnung = mo.ui.slider(1, 8, value=4, step=1, label="Ordnung N", show_value=True)
    mo.vstack([mo.hstack([filtertyp, ordnung]), grenze_unten, grenze_oben])
    return filtertyp, grenze_oben, grenze_unten, ordnung


@app.cell
def _(SR, butter, filtertyp, grenze_oben, grenze_unten, ordnung):
    if filtertyp.value == "Hochpass":
        sos_demo = butter(ordnung.value, grenze_unten.value, btype="highpass", fs=SR, output="sos")
        beschreibung = f"Hochpass {grenze_unten.value} Hz, Ordnung {ordnung.value}"
    elif filtertyp.value == "Tiefpass":
        sos_demo = butter(ordnung.value, grenze_unten.value, btype="lowpass", fs=SR, output="sos")
        beschreibung = f"Tiefpass {grenze_unten.value} Hz, Ordnung {ordnung.value}"
    else:
        _lo = min(grenze_unten.value, grenze_oben.value - 100)
        sos_demo = butter(ordnung.value, [_lo, grenze_oben.value], btype="bandpass", fs=SR, output="sos")
        beschreibung = f"Bandpass {_lo} bis {grenze_oben.value} Hz, Ordnung {ordnung.value}"
    return beschreibung, sos_demo


@app.cell
def _(
    SR,
    als_wav,
    aufnahme,
    beschreibung,
    mo,
    np,
    plt,
    sos_demo,
    sosfiltfilt,
    sosfreqz,
    welch,
    zeichne_spektrogramm,
):
    gefiltert = sosfiltfilt(sos_demo, aufnahme)

    _w, _h = sosfreqz(sos_demo, worN=4096, fs=SR)
    _fig, _ax = plt.subplots(2, 2, figsize=(11, 7))

    _ax[0, 0].semilogx(_w[1:], 20 * np.log10(np.abs(_h[1:]) + 1e-12), color="tab:blue")
    _ax[0, 0].axhline(-3, color="gray", ls=":", label="-3 dB")
    _ax[0, 0].axvline(50, color="tab:red", ls="--", label="Brummen 50 Hz")
    _ax[0, 0].axvspan(100, 130, color="tab:green", alpha=0.2, label="F0 der Stimme")
    _ax[0, 0].set_ylim(-80, 5)
    _ax[0, 0].set_xlim(20, SR / 2)
    _ax[0, 0].set_xlabel("Frequenz (Hz, logarithmisch)")
    _ax[0, 0].set_ylabel("Verstärkung (dB)")
    _ax[0, 0].set_title("Frequenzgang: " + beschreibung)
    _ax[0, 0].legend(fontsize=8)

    for _sig, _name in ((aufnahme, "vorher"), (gefiltert, "nachher")):
        _f, _p = welch(_sig, fs=SR, nperseg=4096)
        _ax[0, 1].semilogx(_f[1:], 10 * np.log10(_p[1:] + 1e-14), label=_name)
    _ax[0, 1].set_xlim(20, SR / 2)
    _ax[0, 1].set_xlabel("Frequenz (Hz, logarithmisch)")
    _ax[0, 1].set_ylabel("Leistung (dB)")
    _ax[0, 1].set_title("Langzeitspektrum der ganzen Aufnahme")
    _ax[0, 1].legend()

    zeichne_spektrogramm(aufnahme, _ax[1, 0], "Spektrogramm vorher")
    zeichne_spektrogramm(gefiltert, _ax[1, 1], "Spektrogramm nachher")
    plt.tight_layout()

    mo.vstack([
        _fig,
        mo.hstack([mo.vstack([mo.md("**vorher**"), mo.audio(als_wav(aufnahme))]),
                   mo.vstack([mo.md("**nachher**"), mo.audio(als_wav(gefiltert))])]),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Was du sehen solltest:** Ein Hochpass um 70 Hz entfernt die rote Linie bei 50 Hz, der grüne
    F0-Bereich bleibt fast unberührt. Ein Tiefpass bei 3000 Hz löscht nicht nur das Rauschen oben,
    sondern auch das **s** (es liegt ab ca. 4 kHz, Lektion 9). Ein Filter weiss nicht, was "Nutzsignal"
    und was "Störung" ist. Es trennt nur nach **Frequenz**. Liegen Störung und Nutzsignal im gleichen
    Bereich, kann kein Filter sie trennen.

    ### Demo B: Ordnung und Flankensteilheit

    Hier sind Butterworth-Tiefpässe mit $f_c = 1000$ Hz und verschiedenen Ordnungen übereinander
    gezeichnet. Alle gehen bei 1000 Hz durch die -3-dB-Linie, aber dahinter fallen sie
    unterschiedlich schnell ab.
    """)
    return


@app.cell
def _(SR, butter, mo, np, plt, sosfreqz):
    _fig, _ax = plt.subplots(figsize=(9, 4))
    for _N in (1, 2, 4, 8):
        _sos = butter(_N, 1000, btype="lowpass", fs=SR, output="sos")
        _w, _h = sosfreqz(_sos, worN=4096, fs=SR)
        _ax.semilogx(_w[1:], 20 * np.log10(np.abs(_h[1:]) + 1e-12), label=f"N = {_N}")
    _ax.axhline(-3, color="gray", ls=":")
    _ax.axvline(1000, color="gray", ls=":")
    _ax.axvline(2000, color="tab:red", ls="--", label="eine Oktave höher (2000 Hz)")
    _ax.set_ylim(-80, 5)
    _ax.set_xlim(50, SR / 2)
    _ax.set_xlabel("Frequenz (Hz, logarithmisch)")
    _ax.set_ylabel("Verstärkung (dB)")
    _ax.set_title("Butterworth-Tiefpass 1000 Hz: je höher die Ordnung, desto steiler")
    _ax.legend()
    plt.tight_layout()

    _zeilen = []
    for _N in (1, 2, 4, 8):
        _sos = butter(_N, 1000, btype="lowpass", fs=SR, output="sos")
        _w, _h = sosfreqz(_sos, worN=[2000], fs=SR)
        _zeilen.append(f"| {_N} | {20 * np.log10(abs(_h[0])):.1f} dB |")
    mo.vstack([_fig, mo.md("| Ordnung | Dämpfung bei 2000 Hz |\n|---|---|\n" + "\n".join(_zeilen))])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Ablesen:** Bei 2000 Hz (eine Oktave über $f_c$) dämpft Ordnung 1 nur etwa 7 dB, Ordnung 4 etwa
    25 dB, Ordnung 8 etwa 51 dB. Das passt gut zur Faustregel 6 dB pro Oktave und Ordnung (die
    digitale Version fällt hier sogar etwas steiler ab als das analoge Vorbild, weil sie bei der
    Nyquist-Frequenz auf null gehen muss).

    **Warum nicht immer Ordnung 50?** Steile Filter haben Nebenwirkungen: Sie **klingeln** (schwingen
    nach einem Knacken nach), sie **verzögern** Frequenzen nahe der Grenze besonders stark, und sehr
    hohe Ordnungen können numerisch instabil werden. In der Praxis nimmt man für Sprache meist Ordnung
    2 bis 8 und rechnet in Abschnitten zweiter Ordnung (`output="sos"`), was numerisch robust ist
    (Oppenheim & Schafer, 2010).

    ### Kurz: FIR und IIR

    Es gibt zwei Familien von digitalen Filtern (Oppenheim & Schafer, 2010):

    - **FIR** (endliche Impulsantwort): Der Ausgang ist eine gewichtete Summe der letzten Eingangswerte,
      wie unser Mittelwert oben. Einfach, immer stabil, kann exakt "phasenlinear" gebaut werden, braucht
      aber für steile Flanken viele Koeffizienten.
    - **IIR** (unendliche Impulsantwort): Der Ausgang hängt zusätzlich von **früheren Ausgangswerten**
      ab, es gibt also eine Rückkopplung. Damit erreicht man mit wenigen Koeffizienten steile Flanken.
      Butterworth ist ein IIR-Filter. Auch unsere künstlichen Formanten im Code sind IIR-Resonatoren:
      Der Vokaltrakt aus Lektion 2 ist selbst ein Filter.

    ## 3. Filter brauchen Zeit: Verzögerung und Phase

    Ein Filter rechnet mit vergangenen Werten. Deshalb kommt am Ausgang alles ein wenig **später** an,
    und verschiedene Frequenzen werden unterschiedlich stark verzögert (Phasenverschiebung).

    > **Analogie:** ein Echo in einer Halle. Was am Ausgang herauskommt, ist ein Gemisch aus dem,
    > was gerade passiert, und dem, was kurz vorher passiert ist. Der "Schwerpunkt" des Klangs
    > rutscht nach hinten.

    Für Live-Anwendungen (Telefon, Hörgerät) geht es nicht anders, das Filter kann nicht in die Zukunft
    schauen (es ist **kausal**). Bei einer **gespeicherten** Aufnahme kann man tricksen: einmal vorwärts
    filtern, dann das Ergebnis rückwärts noch einmal. Die Verzögerungen heben sich auf, es entsteht ein
    **nullphasiges** Filter (in scipy `sosfiltfilt`, Gustafsson, 1996). Nebenwirkung: Die Dämpfung wirkt
    doppelt, die effektive Ordnung verdoppelt sich.

    **Warum ist das für uns wichtig?** Wenn du Zeitpunkte misst (Beginn eines Vokals, VOT aus Lektion 9,
    Pausenlängen), verschiebt ein kausales Filter diese Zeitpunkte. Bei der Analyse von Aufnahmen daher
    meist `sosfiltfilt` verwenden.

    ### Demo C: Wo kommt der Puls an?

    Fünf Stimmlippenpulse werden mit einem Tiefpass gefiltert. Blau: kausal (`sosfilt`), orange:
    vorwärts und rückwärts (`sosfiltfilt`). Erhöhe die Ordnung und senke die Grenzfrequenz.
    """)
    return


@app.cell
def _(mo):
    ordnung_c = mo.ui.slider(1, 8, value=4, step=1, label="Ordnung N", show_value=True)
    grenze_c = mo.ui.slider(200, 3000, value=500, step=50, label="Tiefpass-Grenze (Hz)", show_value=True)
    mo.hstack([ordnung_c, grenze_c])
    return grenze_c, ordnung_c


@app.cell
def _(SR, butter, grenze_c, mo, np, ordnung_c, plt, sosfilt, sosfiltfilt):
    _n = int(0.06 * SR)
    _pulse = np.zeros(_n)
    _pulse[np.arange(int(0.005 * SR), _n, int(SR / 100))] = 1.0  # 100 Hz Pulsfolge
    _sos = butter(ordnung_c.value, grenze_c.value, btype="lowpass", fs=SR, output="sos")
    _kausal = sosfilt(_sos, _pulse)
    _null = sosfiltfilt(_sos, _pulse)
    _t = np.arange(_n) / SR * 1000

    _fig, _ax = plt.subplots(figsize=(10, 3.5))
    _ax.vlines(_t[_pulse > 0], 0, _kausal.max() * 1.1, color="gray", ls=":", label="Original-Pulse")
    _ax.plot(_t, _kausal, label="kausal (sosfilt)")
    _ax.plot(_t, _null, label="vorwärts und rückwärts (sosfiltfilt)")
    _ax.set_xlabel("Zeit (ms)")
    _ax.set_ylabel("Amplitude")
    _ax.set_title(f"Tiefpass {grenze_c.value} Hz, Ordnung {ordnung_c.value}: Verzögerung und Nachschwingen")
    _ax.legend(fontsize=8)
    plt.tight_layout()

    _verz = (np.argmax(_kausal[: int(0.015 * SR)]) - int(0.005 * SR)) / SR * 1000
    mo.vstack([_fig, mo.md(f"Das Maximum des ersten Pulses kommt beim kausalen Filter etwa **{_verz:.2f} ms** zu spät, beim nullphasigen Filter praktisch pünktlich.")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Pre-Emphasis: die Höhen anheben

    In Lektion 9 waren F3 und F4 im Spektrogramm blass. Das liegt nicht am Spektrogramm, sondern an
    der **Quelle**: Die Stimmlippenpulse haben ein Spektrum, das zu hohen Frequenzen hin um etwa
    **12 dB pro Oktave** abfällt. Die Abstrahlung an den Lippen hebt die Höhen um etwa 6 dB pro Oktave
    wieder an. Netto fällt das Spektrum stimmhafter Sprache also um etwa **6 dB pro Oktave** (Fant, 1960;
    Markel & Gray, 1976; Rabiner & Schafer, 2010). Bei 4 kHz ist ein Formant deshalb viel schwächer als
    bei 500 Hz, auch wenn er für das Verstehen genauso wichtig ist.

    > **Analogie:** eine Leselupe für das Kleingedruckte. Pre-Emphasis vergrössert gezielt die
    > hohen Frequenzen, damit sie neben den lauten tiefen nicht untergehen. Im Alltag ist das der
    > **Höhenregler** an der Stereoanlage.

    Die Pre-Emphasis ist genau unser Differenz-Hochpass von oben, nur etwas sanfter:

    $$y[n] = x[n] - \alpha \cdot x[n-1], \qquad \alpha \approx 0{,}95 \text{ bis } 0{,}97$$

    **In Worten:** Vom aktuellen Wert ziehst du 97 Prozent des vorherigen Werts ab. Was sich langsam
    ändert (tiefe Frequenzen), wird dadurch fast ausgelöscht. Was sich schnell ändert (hohe
    Frequenzen), bleibt erhalten oder wird sogar grösser. Mit $\alpha = 0$ passiert gar nichts, mit
    $\alpha = 1$ ist es die reine Differenz.

    Der Frequenzgang dazu:

    $$|H(f)| = \sqrt{1 - 2\alpha\cos\!\left(2\pi \tfrac{f}{f_s}\right) + \alpha^2}$$

    **In Worten:** Bei $f = 0$ ist der Kosinus 1, es bleibt $\sqrt{(1-\alpha)^2} = 1 - \alpha$, also bei
    $\alpha = 0{,}97$ nur noch 3 Prozent (etwa -30 dB). Bei der Nyquist-Frequenz $f_s/2$ ist der
    Kosinus -1, es bleibt $1 + \alpha = 1{,}97$ (etwa +6 dB). Dazwischen steigt die Kurve um etwa
    **6 dB pro Oktave**, genau so viel, wie die Sprache abfällt. Das Spektrum wird also ungefähr
    "flach geklopft".

    **Wo wird es verwendet?** Vor MFCC (Lektion 12; Davis & Mermelstein, 1980; das HTK-Toolkit nutzt
    standardmässig 0,97, Young et al., 2006), vor der linearen Prädiktion für Formanten (Lektion 14;
    Praat filtert bei der Formantanalyse standardmässig ab 50 Hz mit +6 dB pro Oktave vor) und oft für
    Spektrogramme, damit F3 und F4 sichtbar werden.

    ### Demo D: Wie stark kippt das Spektrum?

    Spektrum des Vokals a (aus der sauberen Stimme), vor und nach Pre-Emphasis. Die gestrichelte
    Linie ist eine Ausgleichsgerade über 100 bis 5000 Hz. Ihre Steigung in **dB pro Oktave** ist ein
    einfaches Mass für die **Spektralneigung** (spectral tilt).
    """)
    return


@app.cell
def _(mo):
    alpha = mo.ui.slider(0.0, 0.99, value=0.97, step=0.01, label="Pre-Emphasis-Koeffizient α", show_value=True)
    alpha
    return (alpha,)


@app.cell
def _(SR, alpha, als_wav, freqz, lfilter, mo, np, plt, stimme, welch, zeichne_spektrogramm):
    _a_seg = stimme[: int(0.6 * SR)]
    _betont = lfilter([1.0, -alpha.value], [1.0], stimme)
    _a_betont = _betont[: int(0.6 * SR)]

    def _neigung(f, p_db):
        _m = (f >= 100) & (f <= 5000)
        _k, _d = np.polyfit(np.log2(f[_m]), p_db[_m], 1)
        return _k, _d

    _fig, _ax = plt.subplots(2, 2, figsize=(11, 7))
    _txt = []
    for _sig, _name, _farbe in ((_a_seg, "ohne Pre-Emphasis", "tab:blue"), (_a_betont, f"mit α = {alpha.value:.2f}", "tab:orange")):
        _f, _p = welch(_sig, fs=SR, nperseg=1024)
        _pdb = 10 * np.log10(_p[1:] + 1e-14)
        _f = _f[1:]
        _k, _d = _neigung(_f, _pdb)
        _ax[0, 0].semilogx(_f, _pdb, color=_farbe, label=f"{_name}: {_k:+.1f} dB/Oktave")
        _ax[0, 0].semilogx(_f, _k * np.log2(_f) + _d, color=_farbe, ls="--")
        _txt.append(f"| {_name} | {_k:+.1f} dB pro Oktave |")
    _ax[0, 0].set_xlim(50, SR / 2)
    _ax[0, 0].set_xlabel("Frequenz (Hz, logarithmisch)")
    _ax[0, 0].set_ylabel("Leistung (dB)")
    _ax[0, 0].set_title("Vokal a: Spektrum und Spektralneigung")
    _ax[0, 0].legend(fontsize=8)

    _w, _h = freqz([1.0, -alpha.value], [1.0], worN=4096, fs=SR)
    _ax[0, 1].semilogx(_w[1:], 20 * np.log10(np.abs(_h[1:]) + 1e-12), color="tab:orange")
    _ax[0, 1].axhline(0, color="gray", ls=":")
    _ax[0, 1].set_xlim(50, SR / 2)
    _ax[0, 1].set_ylim(-45, 10)
    _ax[0, 1].set_xlabel("Frequenz (Hz, logarithmisch)")
    _ax[0, 1].set_ylabel("Verstärkung (dB)")
    _ax[0, 1].set_title(f"Frequenzgang der Pre-Emphasis (α = {alpha.value:.2f})")

    zeichne_spektrogramm(stimme, _ax[1, 0], "Spektrogramm ohne Pre-Emphasis")
    zeichne_spektrogramm(_betont, _ax[1, 1], "Spektrogramm mit Pre-Emphasis")
    plt.tight_layout()

    mo.vstack([
        _fig,
        mo.md("| Variante | Spektralneigung |\n|---|---|\n" + "\n".join(_txt)),
        mo.hstack([mo.vstack([mo.md("**ohne**"), mo.audio(als_wav(stimme))]),
                   mo.vstack([mo.md("**mit Pre-Emphasis**"), mo.audio(als_wav(_betont))])]),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Was du sehen solltest:** Ohne Pre-Emphasis fällt das Spektrum des a deutlich ab (in diesem
    Kunstsignal etwa -18 dB pro Oktave, steiler als bei echter Sprache, weil unsere Formantfilter
    zusätzlich nach oben abfallen). Mit $\alpha = 0{,}97$ wird die Ausgleichsgerade um etwa
    **6 dB pro Oktave flacher**, genau der Betrag der Pre-Emphasis. Im Spektrogramm werden F3 und F4 dunkler.
    Es klingt heller und dünner, denn der Grundton und die tiefen Harmonischen sind stark gedämpft.

    **Wichtig für die Klinik:** Die Spektralneigung ist selbst ein **Messwert**. Eine behauchte Stimme
    hat meist eine steilere Neigung (mehr Energie unten, weniger oben) und ein niedrigeres HNR
    (Patman et al., 2025). In einer Studie zur Depression unterschied sich die Spektralneigung zwischen
    Patienten und Kontrollen (Silva et al., 2021), und das Merkmalsset eGeMAPS (Lektion 18) enthält
    mehrere Neigungsmasse wie Alpha Ratio, Hammarberg-Index und Spectral Slope (Eyben et al., 2016).
    Wer vor der Messung Pre-Emphasis anwendet, verschiebt diesen Messwert um mehrere dB pro Oktave.
    **Pre-Emphasis ist eine Vorbereitung für bestimmte Verfahren, nicht für jede Messung.**

    ## 5. Jedes Mikrofon und jedes Telefon ist ein Filter

    Auch wenn du selbst nichts filterst: Die Kette Mund, Raum, Mikrofon, Vorverstärker, Codec hat
    einen eigenen Frequenzgang.

    - **Telefon:** Das klassische Festnetz überträgt etwa **300 bis 3400 Hz** (Bandpass). Eine Studie
      mit Aufnahmen über das Mobilfunknetz fand einen Durchlassbereich von etwa 100 bis 3700 Hz mit
      Spitzen und Senken. F0 und Jitter blieben dabei verlässlich, viele Stimmqualitätsindizes und die
      Spektralneigung veränderten sich deutlich (Pommée & Morsomme, 2022).
    - **Mikrofon:** Nahbesprechungsmikrofone heben tiefe Frequenzen an (Nahbesprechungseffekt), andere
      Headsets betonen 5 bis 10 kHz. Das veränderte in einer Vergleichsstudie Shimmer und HNR
      messbar, während Jitter stabil blieb (Awan et al., 2024).
    - **Selbst gesetzte Tiefpässe:** Ein Tiefpass sollte mindestens eine Oktave über F0 liegen und nicht
      unter 300 Hz, sonst werden Shimmer und Signal-Rausch-Verhältnis verfälscht; F0 und Jitter sind
      robuster (MacCallum et al., 2011).

    **Merksatz:** Alles, was mit **Zeitpunkten** der Perioden zu tun hat (F0, Jitter), übersteht Filter
    gut. Alles, was mit der **Verteilung der Energie über die Frequenzen** zu tun hat (Spektralneigung,
    HNR, Shimmer, Formantstärken), reagiert empfindlich. Deshalb muss in jeder Studie stehen, wie
    aufgenommen und gefiltert wurde.

    ### Demo E: Telefon und der fehlende Grundton

    Beim Telefon fehlt bei Männerstimmen der Grundton (F0 um 100 bis 120 Hz liegt unter 300 Hz).
    Trotzdem hören wir die richtige Tonhöhe. Warum? Die Harmonischen oberhalb von 300 Hz liegen
    weiterhin im Abstand F0 (Lektion 7), und die **Periodendauer** im Zeitsignal ändert sich nicht.
    Das Gehör (und eine Autokorrelation, Lektion 13) liest die Tonhöhe aus diesem Abstand ab. Das s
    dagegen (ab ca. 4 kHz) ist fast weg.
    """)
    return


@app.cell
def _(mo):
    telefon = mo.ui.switch(label="Telefonkanal 300 bis 3400 Hz einschalten", value=True)
    telefon
    return (telefon,)


@app.cell
def _(SR, als_wav, butter, mo, np, plt, sosfiltfilt, stimme, telefon, welch, zeichne_spektrogramm):
    _sos = butter(6, [300, 3400], btype="bandpass", fs=SR, output="sos")
    _sig = sosfiltfilt(_sos, stimme) if telefon.value else stimme

    def _f0_autokorr(x, fmin=60, fmax=300):
        x = x - x.mean()
        r = np.correlate(x, x, mode="full")[len(x) - 1:]
        lo, hi = int(SR / fmax), int(SR / fmin)
        return SR / (lo + np.argmax(r[lo:hi]))

    _seg = _sig[int(0.25 * SR): int(0.35 * SR)]
    _f0 = _f0_autokorr(_seg)
    _s_teil = _sig[int(0.6 * SR): int(0.85 * SR)]
    _s_orig = stimme[int(0.6 * SR): int(0.85 * SR)]
    _s_db = 10 * np.log10(np.sum(_s_teil ** 2) / np.sum(_s_orig ** 2) + 1e-12)

    _fig, _ax = plt.subplots(1, 2, figsize=(11, 3.8))
    _f, _p = welch(_sig[: int(0.6 * SR)], fs=SR, nperseg=4096)
    _ax[0].plot(_f, 10 * np.log10(_p + 1e-14))
    _ax[0].set_xlim(0, 1500)
    _ax[0].axvline(115, color="tab:red", ls="--", label="F0 ca. 115 Hz")
    _ax[0].set_xlabel("Frequenz (Hz)")
    _ax[0].set_ylabel("Leistung (dB)")
    _ax[0].set_title("Vokal a: die untersten Harmonischen")
    _ax[0].legend()
    zeichne_spektrogramm(_sig, _ax[1], "Telefon" if telefon.value else "Original")
    plt.tight_layout()

    mo.vstack([
        _fig,
        mo.md(f"Autokorrelation schätzt F0 = **{_f0:.0f} Hz** (echt: ca. 115 Hz in diesem Ausschnitt). "
              f"Energie des s gegenüber dem Original: **{_s_db:.1f} dB**."),
        mo.audio(als_wav(_sig)),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Wichtige Zahlen und Faustregeln

    | Grösse | Wert |
    |---|---|
    | Grenzfrequenz | Punkt mit -3 dB (Amplitude mal 0,71) |
    | Flankensteilheit Butterworth | ca. 6 dB pro Oktave und Ordnung (20 dB pro Dekade) |
    | übliche Ordnung für Sprache | 2 bis 8, als Abschnitte zweiter Ordnung (sos) |
    | Netzbrummen | 50 Hz in Europa (60 Hz in Nordamerika), plus Vielfache 100, 150 Hz |
    | Hochpass gegen Brummen und Trittschall | ca. 50 bis 80 Hz, unterhalb der tiefsten F0 |
    | F0 Männer / Frauen (grob) | ca. 85 bis 155 Hz / 165 bis 255 Hz |
    | Telefonband (klassisch) | ca. 300 bis 3400 Hz |
    | Tiefpass bei Stimmanalyse | mindestens eine Oktave über F0, nicht unter 300 Hz (MacCallum et al., 2011) |
    | Abfall des Sprachspektrums | ca. -6 dB pro Oktave (Quelle -12, Lippen +6) |
    | Pre-Emphasis | α = 0,95 bis 0,97; bei 16 kHz und 0,97: ca. -26 dB bei 100 Hz, -8 dB bei 1 kHz, +3 dB bei 4 kHz |
    | nullphasig filtern | `sosfiltfilt`: keine Verzögerung, doppelte Dämpfung |

    ## 7. Typische Fehler und Missverständnisse

    - **"Ein Filter schneidet bei der Grenzfrequenz scharf ab."** Nein. Bei $f_c$ ist bereits um 3 dB
      gedämpft, oberhalb fällt die Kurve allmählich ab. Ein "Ziegelmauer-Filter" gibt es nicht.
    - **"Mit einem Filter entferne ich das Rauschen."** Nur das Rauschen in Frequenzbereichen, in denen
      keine Sprache liegt. Rauschen, das im Sprachband liegt (Stimmengewirr, Lüftung), bleibt. Wer es
      trotzdem wegfiltert, nimmt Sprache mit (Demo A: Tiefpass löscht das s).
    - **Hochpass zu hoch ansetzen:** Ein Hochpass bei 150 Hz nimmt bei vielen Männern den Grundton und
      die erste Harmonische weg. Die Tonhöhe bleibt hörbar (Demo E), aber Masse wie H1-H2 oder die
      Spektralneigung sind dann verfälscht.
    - **Aliasing nachträglich wegfiltern wollen:** Der Anti-Aliasing-Tiefpass muss **vor** dem Abtasten
      bzw. vor dem Heruntertasten wirken (Lektion 3). Was einmal gespiegelt im Signal liegt, sitzt
      mitten im Nutzband und lässt sich nicht mehr von echten Frequenzen unterscheiden. Darum enthalten
      `scipy.signal.resample_poly` und `librosa.resample` bereits einen Tiefpass.
    - **Pre-Emphasis vergessen oder doppelt anwenden:** Manche Programme machen sie intern (Praat bei
      Formanten, viele MFCC-Bibliotheken optional). Doppelt angewendet kippt das Spektrum zu stark.
    - **Filter mit Fensterung verwechseln:** Das Fenster (Lektion 8) formt ein Stück in der **Zeit**,
      ein Filter formt das Signal in der **Frequenz**. Beide hängen mathematisch zusammen, haben aber
      verschiedene Aufgaben.
    - **Kausale Filterung bei Zeitmessungen:** `lfilter`/`sosfilt` verschieben Ereignisse nach hinten
      (Demo C). Für Analysen gespeicherter Aufnahmen `sosfiltfilt` nehmen.

    ## 8. Bezug zu anderen Lektionen und zur Klinik

    - **Lektion 2:** Der Vokaltrakt **ist** ein Filter (Bandpässe an den Formanten). Heute haben wir
      gelernt, wie man solche Filter selbst baut.
    - **Lektion 3:** Der Anti-Aliasing-Filter ist ein Tiefpass knapp unter $f_s/2$.
    - **Lektion 6:** Ein Hochpass entfernt den DC-Offset und tieffrequentes Rumpeln, die sonst RMS und
      Nulldurchgangsrate verfälschen.
    - **Lektion 7 bis 9:** Ein Filter multipliziert das Spektrum mit dem Frequenzgang; im Spektrogramm
      sieht man das als hellere oder dunklere Bänder.
    - **Ausblick:** Lektion 11 baut eine ganze **Filterbank** aus vielen Bandpässen nach Art des Ohrs
      (Mel-Skala), Lektion 12 (MFCC) nutzt Pre-Emphasis, Lektion 14 (LPC) schätzt den Vokaltrakt
      direkt als Filter, Lektion 28 behandelt Mikrofone und Räume als Filter in der Klinik.
    - **Sprache als Biomarker:** Messwerte der Stimmqualität (Spektralneigung, HNR, Shimmer, CPP)
      hängen vom Aufnahmeweg ab (Awan et al., 2024; Pommée & Morsomme, 2022). Vergleicht man Patienten
      aus verschiedenen Kliniken, Geräten oder Telefonaufnahmen, kann ein "Effekt" einfach ein
      Filterunterschied sein. Gegenmittel: einheitliches Setup, dokumentierte Vorverarbeitung, robuste
      Merkmale (F0, Jitter) bevorzugen, wenn der Kanal unbekannt ist.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9. Übung: Pre-Emphasis von Hand

    Schreibe die Pre-Emphasis **ohne** `lfilter`, nur mit numpy:

    1. Berechne `y = x[n] - alpha * x[n-1]` für die Variable `stimme` mit `alpha = 0.97`.
       Tipp: Mit Slicing geht es ohne Schleife: `x[1:]` sind alle Werte ab dem zweiten, `x[:-1]` alle
       ausser dem letzten. Den ersten Wert übernimmst du einfach unverändert.
    2. Prüfe mit `np.allclose`, ob dein Ergebnis mit `lfilter([1, -alpha], [1], stimme)` übereinstimmt.
    3. Berechne für Original und Ergebnis den **Anteil der Energie oberhalb von 2000 Hz** (Tipp:
       `np.fft.rfft`, `np.fft.rfftfreq`, Betragsquadrat summieren). Um wie viel steigt der Anteil?
    """)
    return


@app.cell
def _(SR, lfilter, mo, np, stimme):
    # DEINE LÖSUNG
    alpha_uebung = 0.97
    y_hand = None          # hier deine Pre-Emphasis
    anteil_vorher = None   # Energieanteil über 2 kHz im Original (0 bis 1)
    anteil_nachher = None  # Energieanteil über 2 kHz nach Pre-Emphasis

    _ = (SR, lfilter, np, stimme, alpha_uebung)
    if y_hand is None:
        _ausgabe = mo.md("*Noch nicht ausgefüllt.*")
    else:
        _gleich = np.allclose(y_hand, lfilter([1, -alpha_uebung], [1], stimme))
        _ausgabe = mo.md(
            f"Stimmt mit lfilter überein: **{_gleich}**  \n"
            + (f"Energieanteil über 2 kHz: **{anteil_vorher:.1%}** vorher, **{anteil_nachher:.1%}** nachher"
               if anteil_vorher is not None and anteil_nachher is not None else "")
        )
    _ausgabe
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion({
        "Lösung anzeigen": mo.md(r"""
```python
alpha_uebung = 0.97
y_hand = np.empty_like(stimme)
y_hand[0] = stimme[0]
y_hand[1:] = stimme[1:] - alpha_uebung * stimme[:-1]

def anteil_ueber(x, grenze=2000):
    X = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / SR)
    return X[f > grenze].sum() / X.sum()

anteil_vorher = anteil_ueber(stimme)
anteil_nachher = anteil_ueber(y_hand)
```

Die Übereinstimmung zeigt: `lfilter([1, -0.97], [1], x)` macht genau diese eine Zeile. Der
Energieanteil oberhalb von 2 kHz steigt in diesem Kunstsignal von etwa 2 Prozent auf über 60
Prozent: Die Vokale verlieren ihre starke Energie bei Grundton und F1, das s und die hohen
Formanten werden angehoben. Genau deshalb sieht man nach Pre-Emphasis die hohen Formanten besser, und genau deshalb
darf man danach keine Spektralneigung mehr als "natürlichen" Stimmwert berichten.
""")
    })
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 10. Verständnisfragen

    Beantworte jede Frage **in eigenen Worten** und kopiere die Antworten danach in den Chat.

    **Frage 1.** Erkläre einem Kollegen ohne Technikhintergrund mit einer eigenen Analogie (nicht Sieb
    und nicht Nachbarsparty), was ein Tiefpass und ein Hochpass mit einer Sprachaufnahme machen. Und
    erkläre ihm, warum der Tiefpass gegen Aliasing (Lektion 3) **vor** dem Abtasten sitzen muss und
    man ihn nicht einfach hinterher anwenden kann.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_1 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_1, mo.accordion({"Hinweis": mo.md(
        "Überlege, wo eine zu hohe Frequenz nach dem Abtasten im Spektrum landet (Spiegelung an fs/2). "
        "Kann ein Filter danach noch unterscheiden, ob eine Frequenz echt ist oder gespiegelt?"
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Frage 2.** Was würde passieren, wenn eine Studie mit Männerstimmen einen Hochpass bei 150 Hz
    (Ordnung 8) einsetzt, um ein Brummen zu entfernen? Welche Messungen wären stark betroffen, welche
    kaum, und warum? Denke an F0, Jitter und die Spektralneigung.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_2 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_2, mo.accordion({"Hinweis": mo.md(
        "Wo liegt F0 bei Männern? Was bleibt nach dem Filter im Spektrum übrig, und in welchem Abstand "
        "liegen die übrigen Harmonischen? Spiele mit Demo A (Hochpass) und Demo E. Unterscheide Masse, "
        "die Zeitpunkte von Perioden messen, von Massen, die Energie über Frequenzen vergleichen."
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Frage 3.** Zwei Kliniken vergleichen die Spektralneigung von Patienten mit Depression. Klinik A
    wendet vor der Messung Pre-Emphasis mit 0,97 an, Klinik B nicht, und Klinik B nimmt per Telefon
    auf. Warum ist ein direkter Vergleich der Zahlen problematisch, und was würdest du den beiden
    Kliniken konkret empfehlen?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_3 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_3, mo.accordion({"Hinweis": mo.md(
        "Schau in Demo D, um wie viele dB pro Oktave sich die Neigung durch Pre-Emphasis ändert, und "
        "vergleiche das mit typischen Unterschieden zwischen Gruppen. Was macht zusätzlich der "
        "Telefonkanal mit den Frequenzen unter 300 und über 3400 Hz?"
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Literatur

    - Awan, S. N., Bahr, R. H., et al. (2024). Validity of acoustic measures obtained using various recording methods including smartphones with and without headset microphones. *Journal of Speech, Language, and Hearing Research.* doi:10.1044/2024_JSLHR-23-00759
    - Butterworth, S. (1930). On the theory of filter amplifiers. *Experimental Wireless and the Wireless Engineer, 7*, 536 bis 541.
    - Davis, S., & Mermelstein, P. (1980). Comparison of parametric representations for monosyllabic word recognition in continuously spoken sentences. *IEEE Transactions on Acoustics, Speech, and Signal Processing, 28*(4), 357 bis 366.
    - Eyben, F., Scherer, K. R., Schuller, B. W., et al. (2016). The Geneva Minimalistic Acoustic Parameter Set (GeMAPS) for voice research and affective computing. *IEEE Transactions on Affective Computing, 7*(2), 190 bis 202.
    - Fant, G. (1960). *Acoustic Theory of Speech Production.* Den Haag: Mouton.
    - Gustafsson, F. (1996). Determining the initial states in forward-backward filtering. *IEEE Transactions on Signal Processing, 44*(4), 988 bis 992.
    - MacCallum, J. K., Olszewski, A. E., Zhang, Y., & Jiang, J. J. (2011). Effects of low-pass filtering on acoustic analysis of voice. *Journal of Voice, 25*(1), 15 bis 20. doi:10.1016/j.jvoice.2009.08.004
    - Markel, J. D., & Gray, A. H. (1976). *Linear Prediction of Speech.* Berlin: Springer.
    - Oppenheim, A. V., & Schafer, R. W. (2010). *Discrete-Time Signal Processing* (3. Aufl.). Upper Saddle River: Pearson.
    - Patman, C., Foulkes, P., & McDougall, K. (2025). Acoustic methods for analysing breathy and whispery voices: a systematic review. *Phonetica.* doi:10.1515/phon-2025-0007
    - Peterson, G. E., & Barney, H. L. (1952). Control methods used in a study of the vowels. *Journal of the Acoustical Society of America, 24*(2), 175 bis 184.
    - Pommée, T., & Morsomme, D. (2022). Voice quality in telephone interviews: A preliminary acoustic investigation. *Journal of Voice.* doi:10.1016/j.jvoice.2022.08.027
    - Rabiner, L. R., & Schafer, R. W. (2010). *Theory and Applications of Digital Speech Processing.* Upper Saddle River: Pearson.
    - Silva, W. J., Lopes, L. W., et al. (2021). Voice acoustic parameters as predictors of depression. *Journal of Voice.* doi:10.1016/j.jvoice.2021.06.018
    - Young, S., Evermann, G., Gales, M., et al. (2006). *The HTK Book* (Version 3.4). Cambridge University Engineering Department.
    """)
    return


if __name__ == "__main__":
    app.run()
