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
    from scipy.signal import lfilter

    # Chrome kennt den WAV-Namen von Python 3.14 nicht. Ohne diese Zeile bleiben die Töne stumm.
    mimetypes.add_type("audio/wav", ".wav")

    return io, lfilter, mo, np, plt, wavfile


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lektion 04: Quantisierung, Bit-Tiefe, Dezibel

    *Modul 1: Grundlagen Schall und Sprache*

    **Rückblick:** In Lektion 3 ging es um die **Zeit**: wie oft wir messen (Abtastrate) und
    was bei zu seltenem Messen passiert (Aliasing). Heute geht es um die **Höhe**: wie genau
    wir jeden einzelnen Messwert aufschreiben.

    ## Lernziele

    Nach dieser Lektion kannst du

    1. erklären, was beim Digitalisieren mit der **Höhe** (Amplitude) eines Signals passiert, und es klar von der Abtastung (Zeit) abgrenzen,
    2. die Bit-Tiefe in Anzahl Stufen und in einen Rauschabstand (dB) übersetzen,
    3. Dezibel als Verhältnisangabe lesen und die wichtigsten Werte im Kopf rechnen (2 mal = +6 dB, 10 mal = +20 dB),
    4. dBFS, dB SPL und Clipping unterscheiden,
    5. begründen, warum ein schlechter Aufnahmepegel Stimmqualitätsmasse verfälscht.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Zwei Rundungen beim Digitalisieren

    - **Abtastung** (Lektion 3) rundet die **Zeit**: Wir messen nur zu festen Zeitpunkten (horizontale Achse).
    - **Quantisierung** rundet die **Höhe**: Jeder Messwert wird auf die nächste erlaubte Stufe gerundet (vertikale Achse).

    > **Analogie:** Die Kurve wird auf Kästchenpapier übertragen. Die Abtastrate bestimmt die
    > **Breite** der Kästchen, die Bit-Tiefe ihre **Höhe**. Oder: ein Lineal, das nur ganze
    > Millimeter kennt. Alles dazwischen wird auf- oder abgerundet.

    **Aliasing ist kein Rundungsfehler.** Es ist ein Fehler in der **Frequenz** (zu schnelle
    Schwingungen erscheinen als langsame), entsteht nur bei zu niedriger Abtastrate und wird
    durch ein Anti-Aliasing-Filter verhindert. Rundungsfehler in Zeit oder Höhe sind dagegen
    kleine Ungenauigkeiten in jedem einzelnen Wert. Es gibt also drei verschiedene Fehler:

    | Fehler | Ursache | Wirkung auf Stimmmasse |
    |---|---|---|
    | Grobe Zeitrundung | zu tiefe Abtastrate | gemessener Jitter zu hoch (Lektion 3) |
    | Grobe Höhenrundung | zu wenig Bit / zu leise | gemessener Shimmer zu hoch, HNR zu tief |
    | Aliasing | Frequenzen über $f_s/2$ ohne Filter | falsche Frequenzen im Spektrum |

    ## 2. Bit-Tiefe und Stufen

    Die **Bit-Tiefe** $N$ sagt, wie viele Ja/Nein-Stellen pro Messwert gespeichert werden.
    Das ergibt $2^N$ Stufen:

    - 8 Bit = 256 Stufen, 16 Bit = 65 536, 24 Bit = rund 16,8 Millionen.

    Der Rundungsfehler heisst **Quantisierungsfehler**. Bei normalen Signalen ist er zufällig
    verteilt und klingt wie ein leises **Rauschen** (Quantisierungsrauschen).

    Jedes zusätzliche Bit **halbiert die Stufenhöhe**, also auch die Fehleramplitude. Halbe
    Amplitude entspricht etwa 6 dB weniger Rauschen. Für einen voll ausgesteuerten Sinuston
    gilt (Bennett, 1948; Widrow & Kollár, 2008):

    $$\text{SNR}_\text{dB} \approx 6{,}02 \cdot N + 1{,}76$$

    In Worten: pro Bit rund 6 dB Abstand zwischen Signal und Rundungsrauschen, plus ein kleiner
    fester Bonus. **Achtung:** Das gilt nur bei Vollaussteuerung. Sprache hat hohe Spitzen und
    viel leisere Abschnitte, der echte Abstand ist kleiner (unten: 8 Bit bei -6 dBFS ergeben nur
    rund 35 dB statt 50 dB).
    """)
    return


@app.cell(hide_code=True)
def _(io, lfilter, np, wavfile):
    SR = 16000

    def als_wav(x, sr=SR):
        puffer = io.BytesIO()
        wavfile.write(puffer, sr, (np.clip(x, -1, 1) * 32767).astype(np.int16))
        return puffer.getvalue()

    def quantisieren(x, bits):
        """Runde x (Bereich -1 bis 1) auf 2**bits Stufen, alles darüber wird abgeschnitten."""
        stufen = 2 ** (bits - 1)
        return np.clip(np.round(x * stufen), -stufen, stufen - 1) / stufen

    def db(verhaeltnis):
        return 20 * np.log10(np.maximum(verhaeltnis, 1e-12))

    def rms(x):
        return np.sqrt(np.mean(x**2))

    # Ein künstlicher Vokal "a" (Quelle-Filter-Modell aus Lektion 2), Spitze genau bei 1.0
    _n = int(1.5 * SR)
    _q = np.zeros(_n)
    _q[:: SR // 120] = 1.0
    _q = lfilter([1.0], [1.0, -0.97], _q)
    for _f in (730, 1090, 2440):
        _r = np.exp(-np.pi * 90 / SR)
        _th = 2 * np.pi * _f / SR
        _q = lfilter([1 - _r], [1, -2 * _r * np.cos(_th), _r * _r], _q)
    _q = _q - np.mean(_q)
    vokal = _q / np.max(np.abs(_q)) * np.hanning(_n) ** 0.2

    return SR, als_wav, db, quantisieren, rms, vokal


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Demo A: Die Treppe sehen und hören

    Regler **Bit-Tiefe**: wie viele Stufen es gibt. Regler **Pegel in dBFS**: wie laut
    aufgenommen wird; 0 dBFS ist die Decke des Wandlers. Probiere:

    - 16 Bit, -6 dBFS: sauber.
    - 4 Bit, -6 dBFS: deutliches Rauschen.
    - 8 Bit, dann Pegel auf -40 dBFS: gleiche Bit-Tiefe, aber viel mehr Rauschen im Verhältnis.
    - Pegel auf +6 dBFS: **Clipping**, die Spitzen werden abgeschnitten.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    bits = mo.ui.slider(2, 16, value=8, step=1, label="Bit-Tiefe N", show_value=True)
    pegel = mo.ui.slider(-60, 12, value=-6, step=1, label="Pegel in dBFS (Spitze)", show_value=True)
    mo.vstack([bits, pegel])
    return bits, pegel


@app.cell(hide_code=True)
def _(SR, als_wav, bits, db, mo, np, pegel, plt, quantisieren, rms, vokal):
    _faktor = 10 ** (pegel.value / 20)
    _sauber = vokal * _faktor                 # das "analoge" Signal, kann über 1 hinausgehen
    _digital = quantisieren(_sauber, bits.value)
    _fehler = _digital - _sauber
    _snr = db(rms(_sauber) / (rms(_fehler) + 1e-12))
    _geclippt = np.mean(np.abs(_sauber) >= 1.0) * 100

    _i0 = int(0.7 * SR)
    _ausschnitt = slice(_i0, _i0 + int(0.012 * SR))
    _t = np.arange(_ausschnitt.stop - _ausschnitt.start) / SR * 1000

    _fig, _ax = plt.subplots(figsize=(8, 3))
    _ax.plot(_t, _sauber[_ausschnitt], color="0.6", lw=1, label="analog")
    _ax.step(_t, _digital[_ausschnitt], where="mid", color="tab:red", lw=1.2, label=f"digital, {bits.value} Bit")
    _ax.axhline(1, color="k", ls=":", lw=0.8)
    _ax.axhline(-1, color="k", ls=":", lw=0.8)
    _ax.set_xlabel("Zeit (ms)")
    _ax.set_ylabel("Amplitude")
    _ax.legend(loc="upper right", fontsize=8)
    _ax.grid(alpha=0.3)
    plt.tight_layout()

    _text = (
        f"Stufen: **{2 ** bits.value:,}**. "
        f"Signal zu Rundungsrauschen: **{_snr:.1f} dB**. "
        f"Faustregel bei Vollaussteuerung: etwa {6.02 * bits.value + 1.76:.0f} dB. "
        + (f"**Clipping:** {_geclippt:.1f} % der Werte stossen an die Decke." if _geclippt > 0 else "Kein Clipping.")
    )
    mo.vstack([
        mo.md(_text),
        _fig,
        mo.hstack([mo.md("**Anhören** (zum Vergleich auf gleiche Lautstärke gebracht):"),
                   mo.audio(als_wav(_digital / max(np.max(np.abs(_digital)), 1e-6) * 0.8))]),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Demo B: Die 6-dB-Regel nachrechnen

    Für jede Bit-Tiefe von 2 bis 16 messen wir den Abstand Signal zu Rundungsrauschen, einmal
    voll ausgesteuert (-1 dBFS) und einmal leise (-30 dBFS). Beide Linien steigen pro Bit um
    etwa 6 dB. Die leise Aufnahme liegt aber immer rund 29 dB darunter: **jedes dB Pegel, das
    man verschenkt, fehlt am Ende im Abstand.**
    """)
    return


@app.cell(hide_code=True)
def _(db, np, plt, quantisieren, rms, vokal):
    _n_bits = np.arange(2, 17)
    _fig, _ax = plt.subplots(figsize=(8, 3))
    for _p, _farbe in [(-1, "tab:blue"), (-30, "tab:orange")]:
        _x = vokal * 10 ** (_p / 20)
        _werte = [db(rms(_x) / rms(quantisieren(_x, _b) - _x)) for _b in _n_bits]
        _ax.plot(_n_bits, _werte, "o-", color=_farbe, label=f"Pegel {_p} dBFS")
    _ax.set_xlabel("Bit-Tiefe N")
    _ax.set_ylabel("Signal zu Rauschen (dB)")
    _ax.legend()
    _ax.grid(alpha=0.3)
    plt.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Dezibel

    Ein **Dezibel** ist ein logarithmisches Mass für ein **Verhältnis** zweier Grössen, nie eine
    absolute Einheit für sich.

    $$L_\text{dB} = 20 \cdot \log_{10}\!\left(\frac{A}{A_\text{ref}}\right) \qquad\text{(Amplituden: Druck, Spannung, Samplewerte)}$$

    $$L_\text{dB} = 10 \cdot \log_{10}\!\left(\frac{P}{P_\text{ref}}\right) \qquad\text{(Leistungen, Energien)}$$

    In Worten: Teile die Grösse durch eine Referenz, nimm den Zehnerlogarithmus und
    multipliziere mit 20 (Amplitude) oder 10 (Leistung). Beide Formeln liefern für dieselbe
    Situation dieselbe Zahl, weil Leistung proportional zum **Quadrat** der Amplitude ist.

    **Warum logarithmisch?** Das Ohr verarbeitet von der Hörschwelle bis zur Schmerzgrenze rund
    1 zu 1 Million im Schalldruck. Mit dB wird daraus 0 bis 120, und gleiche Schritte in dB
    klingen ungefähr wie gleiche Schritte in Lautheit.

    **Jede dB-Angabe braucht eine Referenz:**

    - **dBFS** (full scale): relativ zur Decke des Wandlers. 0 dBFS ist der grösste speicherbare Wert, alles darunter ist negativ.
    - **dB SPL** (sound pressure level): Schalldruck relativ zur Hörschwelle (20 Mikropascal). Beschreibt die Luft, nicht die Datei. Normales Gespräch in 1 m: etwa 60 dB SPL.
    - **SNR** (Signal-Rausch-Abstand): wie viel lauter das Nutzsignal als das Rauschen ist.
    - **Dynamikumfang:** Abstand zwischen dem lautesten speicherbaren Signal und dem Grundrauschen.

    ### Demo C: Dezibel als Taschenrechner
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    verh = mo.ui.number(start=0.001, stop=1000, value=2, step=0.001, label="Amplitudenverhältnis A / A_ref")
    verh
    return (verh,)


@app.cell(hide_code=True)
def _(db, mo, verh):
    mo.md(
        f"Verhältnis {verh.value:g} entspricht **{db(verh.value):+.1f} dB**. "
        "Merke: 2 mal = +6 dB, 10 mal = +20 dB, halb so viel = -6 dB."
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Clipping und Aussteuerung

    **Clipping (Übersteuerung):** Will das Signal über 0 dBFS hinaus, gibt es keine Stufen mehr,
    die Spitzen werden zu flachen Plateaus.

    - Ein abgeschnittenes Signal enthält **neue, künstliche Obertöne** (Verzerrung), die nicht von der Stimme stammen.
    - Clipping ist nach der Aufnahme praktisch **nicht reparierbar**, weil die Information über die echte Spitze fehlt.
    - Eine etwas zu leise Aufnahme verliert nur Rauschabstand; eine übersteuerte verfälscht die Wellenform selbst.

    **Praxis der Aussteuerung:**

    - Lautere Sprachspitzen etwa bei **-12 bis -6 dBFS**. Das lässt **Headroom** (Aussteuerungsreserve) für einen unerwarteten Lacher oder Huster und hält trotzdem guten Abstand zum Rauschen.
    - Mit 24 Bit hat man so viel Reserve, dass man vorsichtiger (leiser) aussteuern kann.
    - In der Praxis begrenzt bei 16 oder 24 Bit meist **nicht die Quantisierung**, sondern das Rauschen von Mikrofon, Vorverstärker und Raum.

    ### Demo D: Clipping erzeugt neue Obertöne

    Ein reiner 200-Hz-Sinus hat nur eine Linie im Spektrum. Verstärke ihn über die Decke und
    schau, was passiert.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    clip_gain = mo.ui.slider(0, 20, value=0, step=1, label="Verstärkung über 0 dBFS hinaus (dB)", show_value=True)
    clip_gain
    return (clip_gain,)


@app.cell(hide_code=True)
def _(SR, als_wav, clip_gain, mo, np, plt):
    _t = np.arange(SR) / SR
    _x = 0.99 * np.sin(2 * np.pi * 200 * _t) * 10 ** (clip_gain.value / 20)
    _y = np.clip(_x, -1, 1)
    _spek = 20 * np.log10(np.abs(np.fft.rfft(_y * np.hanning(SR))) + 1e-9)
    _f = np.fft.rfftfreq(SR, 1 / SR)

    _fig, _ax = plt.subplots(1, 2, figsize=(9, 2.8))
    _ax[0].plot(_t[:320] * 1000, _y[:320])
    _ax[0].set_xlabel("Zeit (ms)")
    _ax[0].set_ylim(-1.1, 1.1)
    _ax[0].set_title("Wellenform")
    _ax[1].plot(_f, _spek - _spek.max())
    _ax[1].set_xlim(0, 3000)
    _ax[1].set_ylim(-100, 5)
    _ax[1].set_xlabel("Frequenz (Hz)")
    _ax[1].set_title("Spektrum: neue Linien bei 600, 1000, 1400 Hz ...")
    for _a in _ax:
        _a.grid(alpha=0.3)
    plt.tight_layout()
    mo.vstack([mo.audio(als_wav(0.8 * _y)), _fig])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Wichtige Zahlen und Faustregeln

    | Grösse | Wert |
    |---|---|
    | 1 Bit mehr | etwa +6 dB Rauschabstand |
    | 8 Bit | 256 Stufen, etwa 50 dB (Vollaussteuerung) |
    | 16 Bit | 65 536 Stufen, etwa 98 dB |
    | 24 Bit | rund 16,8 Mio. Stufen, theoretisch etwa 146 dB (praktisch durch Elektronik auf rund 110 bis 120 dB begrenzt) |
    | Amplitude mal 2 / mal 10 / mal 1000 | +6 / +20 / +60 dB |
    | Normales Gespräch in 1 m | etwa 60 dB SPL |
    | SNR für Stimmanalyse | über 42 dB gut; 30 bis 42 dB mit Vorsicht; unter 30 dB nicht verwenden (Deliyski et al., 2005) |
    | Klinische Aufnahmeempfehlung | mindestens 16 Bit, mindestens 44,1 kHz (Patel et al., 2018) |

    ## 6. Typische Fehler und Missverständnisse

    - **"Mehr Bit = höhere Frequenzen."** Falsch. Frequenzen hängen nur an der Abtastrate. Bit-Tiefe betrifft nur die Genauigkeit der Höhe.
    - **"Quantisierung erzeugt Aliasing."** Falsch. Aliasing ist ein Frequenzfehler durch zu seltenes Messen, Quantisierung ein Höhenfehler durch Runden.
    - **"0 dB heisst Stille."** 0 dB heisst "gleich wie die Referenz". 0 dBFS ist sogar das lauteste mögliche Signal; 0 dB SPL ist die Hörschwelle.
    - **"Ein dB-Wert ohne Angabe ist eindeutig."** Ohne Referenz ist eine dB-Zahl nicht interpretierbar.
    - **"Lauter aufnehmen ist immer besser."** Nur bis knapp unter 0 dBFS. Clipping ist schlimmer als etwas zu leise.
    - **"Leise Aufnahme nachträglich verstärken holt die Qualität zurück."** Nein. Signal und Rauschen werden gleich angehoben, der Abstand bleibt.
    - **20 und 10 verwechseln.** Für Amplituden 20 mal log, für Leistungen 10 mal log.

    ## 7. Bezug zu anderen Lektionen und zur Klinik

    - **Lektion 6 (Zeitbereich):** Energie und RMS werden in dB angegeben; dort rechnen wir mit dBFS weiter.
    - **Lektion 15 (Jitter, Shimmer, HNR):** Shimmer misst Amplitudenschwankungen von Periode zu Periode, HNR das Verhältnis von Stimmklang zu Rauschen in dB. Beide reagieren direkt auf Quantisierungsrauschen, Hintergrundrauschen und Clipping (Deliyski et al., 2005).
    - **Lektion 28 (Aufnahmequalität):** Aussteuerung, Mikrofonabstand und Raum vertiefen wir dort.

    **Sprache als Biomarker:** Bei Parkinson ist die Stimme oft leise (Hypophonie). Wird ein leiser
    Patient mit gleicher Verstärkung aufgenommen wie ein lauter Gesunder, hat seine Aufnahme
    weniger Abstand zum Rauschen. Seine HNR fällt dann teilweise wegen der **Aufnahme** schlechter
    aus, nicht nur wegen der Krankheit. Darum: Pegel kontrollieren, Mikrofonabstand fixieren
    (Lektion 1), Clipping prüfen und den SNR jeder Aufnahme dokumentieren (Patel et al., 2018).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8. Übung: Pegel messen und Verstärken prüfen

    **Teil a)** Schreibe eine Funktion `rms_dbfs(x)`, die den RMS-Pegel eines Signals in dBFS
    zurückgibt (Referenz ist 1.0). Prüfe sie: Ein Sinus mit Spitze 1.0 hat RMS $1/\sqrt{2}$,
    also etwa -3 dBFS.

    **Teil b)** Nimm den Vokal leise auf (-40 dBFS Spitze), quantisiere mit 8 Bit und
    **verstärke danach** um 34 dB. Miss den SNR vor und nach dem Verstärken. Ändert er sich?
    """)
    return


@app.cell
def _(SR, db, mo, np, quantisieren, rms, vokal):
    # DEINE LÖSUNG, Teil a
    def rms_dbfs(x):
        return None   # ersetzen

    # DEINE LÖSUNG, Teil b
    leise = vokal * 10 ** (-40 / 20)
    leise_8bit = quantisieren(leise, 8)
    snr_vorher = None    # db(rms(leise) / rms(leise_8bit - leise))
    snr_nachher = None   # gleiches Signal und gleicher Fehler, beide mal Verstärkungsfaktor

    _sinus = np.sin(2 * np.pi * 220 * np.arange(SR) / SR)
    _a = rms_dbfs(_sinus)
    _zeilen = [
        "Teil a: " + ("noch offen" if _a is None else f"Sinus mit Spitze 1.0: {_a:.2f} dBFS (erwartet ca. -3.01)"),
        "Teil b: " + ("noch offen" if snr_nachher is None
                      else f"SNR vorher {snr_vorher:.1f} dB, nachher {snr_nachher:.1f} dB"),
    ]
    _ = (db, rms)
    mo.md("  \n".join(_zeilen))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion({
        "Lösung anzeigen": mo.md(r"""
```python
def rms_dbfs(x):
    return 20 * np.log10(np.sqrt(np.mean(x**2)) + 1e-12)

g = 10 ** (34 / 20)                       # ca. 50-fach
snr_vorher  = db(rms(leise) / rms(leise_8bit - leise))
snr_nachher = db(rms(g * leise) / rms(g * leise_8bit - g * leise))
```

Beide SNR-Werte sind **identisch** (rund 4 dB, also miserabel). Verstärken hebt Signal
und Rundungsrauschen um denselben Faktor an; das Verhältnis bleibt. Der Fehler ist beim
Aufnehmen passiert und lässt sich nicht mehr herausrechnen.
""")
    })
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9. Verständnisfragen

    Beantworte jede Frage **in eigenen Worten** und kopiere die Antworten danach in den Chat.

    **Frage 1.** Erkläre einem Kollegen ohne Technikhintergrund mit einem eigenen Vergleich
    aus dem Alltag, was beim Digitalisieren mit der **Höhe** eines Signals passiert, warum eine
    Aufnahme mit nur 4 Bit rauscht und worin sich das von der Abtastrate aus Lektion 3
    unterscheidet.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_1 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_1, mo.accordion({"Hinweis": mo.md(
        "Suche ein Messgerät oder eine Skala im Alltag, die nur grobe Schritte kennt. Was "
        "passiert mit den Werten dazwischen, und wie fühlt sich dieser Fehler an, wenn er bei "
        "jedem Wert neu und zufällig auftritt? Welche Achse betrifft das, welche die Abtastrate?"
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Frage 2.** Warum ist eine übersteuerte (geclippte) Aufnahme für die Stimmanalyse
    schlimmer als eine, die 20 dB zu leise ist? Gehe darauf ein, was man nachträglich noch
    retten kann und was nicht.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_2 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_2, mo.accordion({"Hinweis": mo.md(
        "Schau Demo D und die Übung an. Was geht bei der leisen Aufnahme verloren (wie viele dB "
        "von wie vielen verfügbaren)? Was geht beim Clipping verloren, und was kommt "
        "Falsches hinzu?"
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Frage 3.** Eine Studie nimmt Parkinson-Patienten (leise Stimmen) und gesunde
    Kontrollpersonen mit derselben festen Verstärkung auf einem alten 8-Bit-Gerät auf und findet
    bei den Patienten eine deutlich schlechtere HNR. Was würde passieren, wenn man daraus
    schliesst, die Krankheit allein verursache diesen Unterschied? Welche zwei Dinge würdest du
    am Aufnahmeprotokoll ändern?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_3 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_3, mo.accordion({"Hinweis": mo.md(
        "Wer von beiden Gruppen nutzt weniger der verfügbaren Stufen? Was bedeutet das für das "
        "Rauschen in seiner Aufnahme, und wie geht das in die HNR ein? Denk an Bit-Tiefe und an "
        "die Pegelanpassung pro Person."
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Literatur

    - Bennett, W. R. (1948). Spectra of quantized signals. *Bell System Technical Journal, 27*(3), 446 bis 472.
    - Deliyski, D. D., Shaw, H. S., & Evans, M. K. (2005). Adverse effects of environmental noise on acoustic voice quality measurements. *Journal of Voice, 19*(1), 15 bis 28.
    - Patel, R. R., Awan, S. N., Barkmeier-Kraemer, J., Courey, M., Deliyski, D., Eadie, T., Paul, D., Švec, J. G., & Hillman, R. (2018). Recommended protocols for instrumental assessment of voice. *American Journal of Speech-Language Pathology, 27*(3), 887 bis 905.
    - Rabiner, L. R., & Schafer, R. W. (2010). *Theory and Applications of Digital Speech Processing.* Pearson.
    - Widrow, B., & Kollár, I. (2008). *Quantization Noise: Roundoff Error in Digital Computation, Signal Processing, Control, and Communications.* Cambridge University Press.
    """)
    return


if __name__ == "__main__":
    app.run()
