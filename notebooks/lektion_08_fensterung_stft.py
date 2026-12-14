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
    from scipy.signal import get_window, lfilter, stft

    # Chrome kennt den WAV-Namen von Python 3.14 nicht. Ohne diese Zeile bleiben die Töne stumm.
    mimetypes.add_type("audio/wav", ".wav")

    return get_window, io, lfilter, mo, np, plt, stft, wavfile


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lektion 08: Fensterung und Kurzzeit-Fourier-Transformation (STFT)

    *Modul 2: Signalverarbeitung*

    **Rückblick:** In Lektion 7 hat die FFT ein ganzes Stück in seine Frequenzen zerlegt, und die
    Auflösung war 1 geteilt durch die Dauer. Heute machen wir daraus ein Werkzeug für Sprache,
    die sich ständig ändert: viele kurze FFTs nacheinander.

    ## Lernziele

    Nach dieser Lektion kannst du

    1. erklären, warum Sprache in kurze Rahmen von etwa 20 bis 30 ms zerlegt wird,
    2. erklären, was der **Leckeffekt** (Leakage) ist und woher er kommt,
    3. begründen, warum man ein **Hann-Fenster** statt eines harten Schnitts (Rechteckfenster) nimmt und was es kostet,
    4. die Schritte der **STFT** nennen (Rahmen, Fenster, FFT, Schritt weiter) und typische Werte angeben,
    5. den Kompromiss zwischen Zeitauflösung und Frequenzauflösung an einem Beispiel erklären,
    6. abschätzen, ob ein Fenster lang genug ist, um die Grundfrequenz F0 zu messen.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Warum überhaupt Rahmen?

    Die FFT aus Lektion 7 gibt ein Spektrum für das ganze Stück. Über einen ganzen Satz gemittelt
    wären alle Laute vermischt.

    > **Analogie:** Eine Langzeitbelichtung einer Strasse, auf der alle Passanten zu einem Schleier
    > werden. Die Lösung ist eine **Fotoserie**: Jedes Foto ist ein Rahmen.

    Laute wechseln etwa alle 50 bis 200 ms. Innerhalb von 20 bis 30 ms ändern sich Stimmlippen und
    Vokaltrakt kaum: Das Signal ist **quasistationär** ("fast unverändert") und darf wie ein
    gleichbleibendes Signal behandelt werden (Rabiner & Schafer, 2010). Hörversuche bestätigen den
    Bereich: Sprache, die nur aus dem Kurzzeit-Betragsspektrum rekonstruiert wird, ist mit Fenstern
    von **15 bis 35 ms** am verständlichsten (Paliwal & Wójcicki, 2008; Paliwal, Lyons & Wójcicki, 2010).

    ## 2. Das Problem des harten Schnitts: Leckeffekt

    Die FFT behandelt ein Stück so, als würde es sich **endlos wiederholen**. Passen Anfang und Ende
    nicht zusammen (fast immer), entsteht an der Nahtstelle ein **Sprung**. Ein Sprung ist eine sehr
    schnelle Änderung, und schnelle Änderungen bestehen aus vielen Frequenzen (Lektion 7). Die FFT
    zeigt also Frequenzen, die im Original gar nicht vorkommen: Die Energie "läuft aus" in benachbarte
    und weit entfernte Frequenzen. Das ist der **Leckeffekt (Leakage)**.

    > **Alltagsbeispiel:** Wird Musik mitten im Ton abgewürgt, hört man ein Knacken. Das Knacken ist
    > genau diese zusätzliche Breitband-Energie.

    Im Spektrum eines Sinus heisst die Spitze bei der echten Frequenz **Hauptkeule**, die kleineren
    Buckel daneben **Seitenkeulen**; sie entstehen nur durch das Fenster. Folge: Ein starker Ton kann
    mit seinen Seitenkeulen einen schwachen Ton daneben verdecken (Harris, 1978).

    ## 3. Die Lösung: Fensterung

    Ein **Fenster** ist eine Gewichtskurve, mit der jeder Wert im Rahmen multipliziert wird:

    $$x_w[n] = x[n] \cdot w[n], \qquad w_\text{Hann}[n] = \tfrac{1}{2}\left(1 - \cos\frac{2\pi n}{N-1}\right)$$

    In Worten: Das **Rechteckfenster** multipliziert alles mit 1 (harter Schnitt; das passiert
    automatisch, wenn man "einfach ausschneidet"). Das **Hann-Fenster** ist eine Glocke, die an den
    Kanten bei 0 beginnt und endet und in der Mitte 1 ist. Dann gibt es keinen Sprung mehr.

    > **Analogie:** Ein Radio-DJ blendet ein Lied aus, statt den Stecker zu ziehen.

    - Hann drückt die **höchste Seitenkeule** auf etwa **-31 dB** (Rechteck: etwa **-13 dB**), und
      weiter weg fallen sie deutlich schneller ab (Harris, 1978; einige Werte korrigiert von Nuttall, 1981).
    - **Preis:** Die Hauptkeule wird etwa **doppelt so breit**. Zwei sehr nahe, gleich starke Töne lassen
      sich etwas schlechter trennen. Kein Fenster kann alles gleichzeitig am besten.
    - Für Sprache ist Hann (oder das sehr ähnliche Hamming-Fenster) der Standard.

    ### Demo A: Ein einzelner Sinus und der Leckeffekt

    Rahmen 25 ms, also 40 Hz Auflösung. Ein reiner Sinus müsste eine einzige schmale Spitze sein.
    """)
    return


@app.cell
def _(get_window, io, np, wavfile):
    SR = 16000

    def als_wav(x, sr=SR):
        puffer = io.BytesIO()
        x = x / max(np.max(np.abs(x)), 1e-9) * 0.8
        wavfile.write(puffer, sr, (x * 32767).astype(np.int16))
        return puffer.getvalue()

    def fenster(name, n):
        return np.ones(n) if name == "Rechteck" else get_window("hann", n)

    def spektrum_db(x, w, nfft=16384, sr=SR):
        # Nullen anhängen nur für eine glatte Kurve, die Auflösung bleibt 1/Dauer
        X = np.abs(np.fft.rfft(x * w, nfft))
        X = X / X.max()
        return np.fft.rfftfreq(nfft, 1 / sr), 20 * np.log10(X + 1e-12)

    return SR, als_wav, fenster, spektrum_db


@app.cell
def _(mo):
    fa = mo.ui.slider(900, 1100, value=1020, step=5, label="Sinusfrequenz (Hz)", show_value=True)
    wa = mo.ui.radio(["Rechteck", "Hann"], value="Rechteck", label="Fenster", inline=True)
    mo.hstack([fa, wa])
    return fa, wa


@app.cell
def _(SR, fa, fenster, mo, np, plt, spektrum_db, wa):
    _n = int(0.025 * SR)
    _t = np.arange(_n) / SR
    _x = np.sin(2 * np.pi * fa.value * _t)
    _w = fenster(wa.value, _n)
    _f, _db = spektrum_db(_x, _w)

    _fig, _ax = plt.subplots(2, 1, figsize=(10, 5))
    _ax[0].plot(_t * 1000, _x * _w, color="k")
    _ax[0].plot(_t * 1000, _w, color="tab:orange", ls="--", label="Fenster")
    _ax[0].set_title("Rahmen nach dem Fenster (25 ms)")
    _ax[0].set_xlabel("Zeit (ms)")
    _ax[0].legend(loc="lower right")
    _ax[1].plot(_f, _db, color="tab:blue")
    _ax[1].axvline(fa.value, ls=":", color="gray")
    _ax[1].set_xlim(0, 3000)
    _ax[1].set_ylim(-90, 3)
    _ax[1].set_title("Spektrum: Wie weit 'leckt' die Energie zu anderen Frequenzen?")
    _ax[1].set_xlabel("Frequenz (Hz)")
    _ax[1].set_ylabel("dB")
    for _a in _ax:
        _a.grid(alpha=0.3)
    plt.tight_layout()
    _m = np.abs(_f - fa.value) > 300
    mo.vstack([
        mo.md(f"Stärkstes Leck mehr als 300 Hz neben dem Ton: **{_db[_m].max():.0f} dB**"),
        _fig,
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Demo B: Ein leiser Ton neben einem lauten

    Das klassische Beispiel von Harris (1978): ein lauter Ton bei 1015 Hz und ein viel leiserer
    daneben. In der Sprache entspricht das einem schwachen hohen Formanten neben einem sehr starken
    tiefen Oberton.
    """)
    return


@app.cell
def _(mo):
    fb = mo.ui.slider(1100, 2500, value=1300, step=10, label="Frequenz des leisen Tons (Hz)", show_value=True)
    pegel = mo.ui.slider(-70, 0, value=-50, step=5, label="Pegel des leisen Tons (dB)", show_value=True)
    mo.hstack([fb, pegel])
    return fb, pegel


@app.cell
def _(SR, fb, fenster, np, pegel, plt, spektrum_db):
    _n = int(0.025 * SR)
    _t = np.arange(_n) / SR
    _x = np.sin(2 * np.pi * 1015 * _t) + 10 ** (pegel.value / 20) * np.sin(2 * np.pi * fb.value * _t)
    _fig, _ax = plt.subplots(figsize=(10, 3.5))
    for _name, _c in (("Rechteck", "tab:red"), ("Hann", "tab:blue")):
        _f, _db = spektrum_db(_x, fenster(_name, _n))
        _ax.plot(_f, _db, color=_c, label=_name)
    _ax.axvline(fb.value, ls=":", color="gray")
    _ax.set_xlim(500, 3000)
    _ax.set_ylim(-100, 3)
    _ax.set_xlabel("Frequenz (Hz)")
    _ax.set_ylabel("dB")
    _ax.set_title("Gepunktet: der leise Ton. Mit welchem Fenster ragt er aus dem Leck heraus?")
    _ax.legend()
    _ax.grid(alpha=0.3)
    plt.tight_layout()
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Überlappung und die STFT als Ablauf

    Das Fenster blendet die Ränder fast auf 0. Was dort passiert, würde ohne Überlappung kaum
    gesehen. Darum schiebt man den Rahmen nur um einen Teil seiner Länge weiter (**Schrittweite**,
    Hop): üblich **25 ms Rahmen, 10 ms Schritt**, also 100 Spektren pro Sekunde (dieselben Werte wie bei
    der RMS-Kurve in Lektion 6). Die **Überlappung** ist Rahmen minus Schritt; bei Hann mindestens 50 %.
    Mit passender Überlappung lässt sich das Signal aus der STFT sogar exakt zurückrechnen (Allen, 1977).

    **Die STFT (Kurzzeit-Fourier-Transformation):**

    1. Rahmen von z. B. 400 Werten (25 ms bei 16 kHz) ausschneiden,
    2. mit dem Hann-Fenster multiplizieren,
    3. FFT berechnen, Betrag nehmen (oft in dB),
    4. 160 Werte (10 ms) weiterschieben und wiederholen.

    $$X[m, k] = \sum_{n=0}^{N-1} x[n + mH]\, w[n]\, e^{-i 2\pi k n / N}$$

    In Worten: Für jeden Rahmen $m$ (Start bei $m$ mal Schritt $H$) das gefensterte Stück
    Fourier-transformieren. Ergebnis: ein Spektrum pro Zeitpunkt. Nebeneinandergelegt, mit Farbe
    für die Stärke, ergibt das das **Spektrogramm** (Lektion 9).

    ## 5. Der unvermeidbare Kompromiss

    - **Kurzer Rahmen:** Man weiss genau, *wann* etwas passiert, aber Frequenzen sind unscharf.
      5 ms ergeben nur 200 Hz Auflösung.
    - **Langer Rahmen:** Frequenzen scharf (100 ms ergeben 10 Hz), aber schnelle Übergänge, z. B. von
      "s" zu "a", verschmieren.
    - Gabor (1946) hat gezeigt, dass man beides nicht gleichzeitig beliebig fein haben kann.

    > **Analogie:** Ein Foto mit langer Belichtung zeigt feine Details eines stillen Objekts, aber ein
    > rennender Hund wird unscharf.

    Praktisch: Für **Formanten** eher kurze Fenster (Obertöne verschmelzen zu einem glatten Buckel),
    für einzelne **Obertöne und F0** eher lange Fenster. Die Fensterlänge entscheidet also, welchen Teil
    des Quelle-Filter-Modells (Lektion 2) man sieht.

    ### Demo C: Die STFT eines künstlichen Satzanfangs

    Vokal "a" mit steigender Tonhöhe, dann ein "s", dann wieder "a" mit fallender Tonhöhe.
    """)
    return


@app.cell
def _(mo):
    rahmen = mo.ui.slider(4, 100, value=25, step=1, label="Rahmenlänge (ms)", show_value=True)
    wc = mo.ui.radio(["Rechteck", "Hann"], value="Hann", label="Fenster", inline=True)
    mo.hstack([rahmen, wc])
    return rahmen, wc


@app.cell
def _(SR, lfilter, np):
    def vokal_a(dauer, f0_start, f0_ende, sr=SR):
        _n = int(dauer * sr)
        _f0 = np.linspace(f0_start, f0_ende, _n)
        _phase = np.cumsum(_f0 / sr)
        _q = (np.diff(np.floor(_phase), prepend=0) > 0).astype(float)
        _x = lfilter([1.0], [1.0, -0.97], _q)
        for _fm in (730, 1090, 2440):
            _r = np.exp(-np.pi * 90 / sr)
            _th = 2 * np.pi * _fm / sr
            _x = lfilter([1 - _r], [1, -2 * _r * np.cos(_th), _r * _r], _x)
        return _x / np.max(np.abs(_x))

    _rng = np.random.default_rng(0)
    _s = lfilter([1, -1], [1], _rng.standard_normal(int(0.15 * SR)))
    _s = lfilter([1, -1], [1], _s)
    _s = 0.3 * _s / np.max(np.abs(_s))
    satz = np.concatenate([vokal_a(0.35, 110, 160), np.zeros(int(0.03 * SR)), _s,
                           np.zeros(int(0.03 * SR)), vokal_a(0.30, 150, 100)])
    return satz, vokal_a


@app.cell
def _(SR, als_wav, mo, np, plt, rahmen, satz, stft, wc):
    _n = int(rahmen.value / 1000 * SR)
    _hop = max(1, _n // 4)
    _win = "boxcar" if wc.value == "Rechteck" else "hann"
    _f, _t, _Z = stft(satz, fs=SR, window=_win, nperseg=_n, noverlap=_n - _hop, nfft=max(512, _n))
    _db = 20 * np.log10(np.abs(_Z) / np.abs(_Z).max() + 1e-9)
    _fig, _ax = plt.subplots(figsize=(10, 4))
    _ax.pcolormesh(_t, _f, _db, vmin=-70, vmax=0, shading="auto", cmap="magma")
    _ax.set_ylim(0, 5000)
    _ax.set_xlabel("Zeit (s)")
    _ax.set_ylabel("Frequenz (Hz)")
    _ax.set_title(f"Spektrogramm: Rahmen {rahmen.value} ms, Auflösung ca. {1000 / rahmen.value:.0f} Hz, Schritt {_hop / SR * 1000:.1f} ms")
    plt.tight_layout()
    mo.vstack([_fig, mo.audio(als_wav(satz))])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Fenster und Grundfrequenz

    Um eine Periodizität zu erkennen, braucht der Rahmen **mehrere vollständige Perioden**. Praat
    verlangt für die Tonhöhenanalyse ein Fenster von **drei Perioden der tiefsten erwarteten F0**
    (dem "pitch floor"): bei 75 Hz also 3 mal 13,3 ms = 40 ms (Boersma, 1993). Je tiefer die Stimme,
    desto länger muss das Fenster sein.

    ### Demo D: Wie viele Perioden passen ins Fenster?
    """)
    return


@app.cell
def _(mo):
    f0_d = mo.ui.slider(50, 300, value=120, step=5, label="F0 der Stimme (Hz)", show_value=True)
    fenster_d = mo.ui.slider(5, 60, value=25, step=1, label="Fensterlänge (ms)", show_value=True)
    mo.hstack([f0_d, fenster_d])
    return f0_d, fenster_d


@app.cell
def _(SR, f0_d, fenster_d, mo, np, plt, vokal_a):
    _x = vokal_a(0.1, f0_d.value, f0_d.value)
    _n = int(fenster_d.value / 1000 * SR)
    _seg = _x[: _n] * np.hanning(_n)
    _perioden = fenster_d.value / (1000 / f0_d.value)
    _fig, _ax = plt.subplots(figsize=(8, 2.5))
    _ax.plot(np.arange(_n) / SR * 1000, _seg)
    _ax.set_xlabel("Zeit (ms)")
    _ax.set_title(f"{_perioden:.1f} Perioden im Fenster")
    _ax.grid(alpha=0.3)
    plt.tight_layout()
    _urteil = ("ausreichend (mindestens 3 Perioden)" if _perioden >= 3
               else "**zu kurz**: F0-Messung unzuverlässig")
    mo.vstack([mo.md(f"Periode {1000 / f0_d.value:.1f} ms, Fenster {fenster_d.value} ms: {_urteil}"), _fig])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Beobachtungsaufgaben**

    1. Demo A: Schau dir die Kanten des Rahmens an, einmal mit Rechteck, einmal mit Hann. Was ist anders? Wie viele dB weniger Leck hat Hann, und was wird dafür schlechter?
    2. Demo B: Bis zu welchem Pegel siehst du den leisen Ton mit Rechteck, bis zu welchem mit Hann?
    3. Demo C: 5 ms und dann 60 ms. Wo siehst du die einzelnen Obertöne, wo die senkrechten Streifen der Stimmlippenpulse?
    4. Demo D: Welche Fensterlänge brauchst du für eine Stimme mit 60 Hz?

    ## 7. Wichtige Zahlen und Faustregeln

    | Grösse | Typischer Wert | Bemerkung |
    |---|---|---|
    | Rahmenlänge Sprache | 20 bis 30 ms (oft 25) | 15 bis 35 ms optimal für Verständlichkeit |
    | Schrittweite | 10 ms | 100 Rahmen pro Sekunde |
    | Überlappung | 50 bis 75 % | bei Hann mindestens 50 % |
    | 25 ms bei 16 kHz | 400 Werte | Schritt 10 ms = 160 Werte |
    | Frequenzauflösung | 1 / Rahmendauer | 25 ms = 40 Hz, 5 ms = 200 Hz |
    | Höchste Seitenkeule Rechteck / Hann | ca. -13 dB / -31 dB | Hann: doppelt so breite Hauptkeule |
    | Fenster für F0 | mind. 3 Perioden der tiefsten F0 | 75 Hz ergibt 40 ms |

    ## 8. Typische Fehler und Missverständnisse

    - **"Das Fenster verfälscht die Analyse."** Ohne Fenster gibt es trotzdem eines: das Rechteck. Man wählt zwischen hartem und weichem Schnitt.
    - **"Nullen anhängen verbessert die Auflösung."** Nein, nur die Glätte der Kurve.
    - **"Ein längerer Rahmen ist immer genauer."** Nur in der Frequenz; in der Zeit wird er ungenauer.
    - **"Leakage ist Aliasing."** Nein. Aliasing entsteht beim zu seltenen Abtasten (Lektion 3), Leakage beim Ausschneiden eines endlichen Stücks.
    - **"Mit Hann ist die Überlappung egal."** Ohne Überlappung gehen die Ränder fast verloren; kurze Ereignisse (Plosive) können übersehen werden.

    ## 9. Bezug zu anderen Lektionen und zur Klinik

    - **Lektion 2:** Langes Fenster zeigt die Harmonischen (Quelle), kurzes den glatten Filter.
    - **Lektion 6 / 7:** Dieselben Rahmenwerte wie bei RMS und ZCR; die STFT ist die FFT, viele Male hintereinander.
    - **Lektion 9:** Breitband- und Schmalband-Spektrogramm unterscheiden sich nur durch die Fensterlänge.
    - **Lektion 12, 13:** MFCC pro Rahmen; F0-Schätzer wie YIN brauchen mehrere Perioden.

    **Klinik:** Fast alle akustischen Biomarker (F0, Jitter, Shimmer, HNR, MFCC) werden rahmenweise
    berechnet. Fensterlänge und Schritt sind darum eine **Methodenentscheidung**, die in Studien
    angegeben werden muss. Tiefe oder raue Stimmen (ältere Männer, Knarrstimme, Stimmstörungen) haben
    teils sehr tiefe F0. Ist der pitch floor zu hoch, ist das Fenster zu kurz, F0 wird falsch oder gar
    nicht erkannt, und **Jitter wird künstlich erhöht**: Eine gesunde Stimme kann krank aussehen.
    Werden Gruppen mit unterschiedlichen Einstellungen analysiert, sind Unterschiede womöglich ein
    Methodenartefakt statt ein Krankheitseffekt.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 10. Übung: Deine eigene STFT

    Schreibe `meine_stft(x, sr, rahmen_ms=25, schritt_ms=10)`, die eine Matrix der **Beträge**
    zurückgibt (Zeilen = Frequenzen, Spalten = Rahmen). Verwende `np.hanning`, `np.fft.rfft` und eine
    Schleife über die Rahmenanfänge. Die Zelle zeigt dein Ergebnis als Bild und prüft die Form.
    Bei 16 kHz und 25 ms solltest du 201 Frequenzzeilen bekommen. Warum genau 201?
    """)
    return


@app.cell
def _(SR, mo, np, plt, satz):
    def meine_stft(x, sr, rahmen_ms=25, schritt_ms=10):
        # DEINE LÖSUNG
        return None

    _S = meine_stft(satz, SR)
    if _S is None:
        _aus = mo.md("*Noch nicht ausgefüllt.*")
    else:
        _fig, _ax = plt.subplots(figsize=(10, 3.5))
        _ax.imshow(20 * np.log10(_S / _S.max() + 1e-9), origin="lower", aspect="auto",
                   vmin=-70, vmax=0, cmap="magma",
                   extent=[0, _S.shape[1] * 0.01, 0, SR / 2])
        _ax.set_ylim(0, 5000)
        _ax.set_xlabel("Zeit (s)")
        _ax.set_ylabel("Frequenz (Hz)")
        plt.tight_layout()
        _aus = mo.vstack([mo.md(f"Form: **{_S.shape}** (Frequenzen, Rahmen)"), _fig])
    _aus
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion({
        "Lösung anzeigen": mo.md(r"""
```python
def meine_stft(x, sr, rahmen_ms=25, schritt_ms=10):
    N = int(rahmen_ms / 1000 * sr)        # 400
    H = int(schritt_ms / 1000 * sr)       # 160
    w = np.hanning(N)
    spalten = []
    for start in range(0, len(x) - N + 1, H):
        spalten.append(np.abs(np.fft.rfft(x[start:start + N] * w)))
    return np.array(spalten).T            # (N/2 + 1, Anzahl Rahmen)
```

**Warum 201?** `rfft` liefert bei N = 400 Werten die Bins 0 bis N/2, also N/2 + 1 = 201 Zeilen,
von 0 Hz bis 8000 Hz (Nyquist) im Abstand von 16000 / 400 = 40 Hz (Lektion 7).
""")
    })
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 11. Verständnisfragen

    Beantworte jede Frage **in eigenen Worten** und kopiere die Antworten danach in den Chat.

    **Frage 1.** Erkläre einem Kollegen ohne Technikhintergrund, warum man beim harten Herausschneiden
    eines Stücks im Spektrum "Frequenzen sieht, die gar nicht da sind", und wie das Hann-Fenster hilft.
    Verwende eine eigene Analogie (nicht Radio-DJ, nicht abgewürgte Musik).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_1 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_1, mo.accordion({"Hinweis": mo.md(
        "Was passiert an der Naht, wenn man ein Stück endlos aneinanderreiht und Anfang und Ende "
        "nicht zusammenpassen? Denk an ein Muster (Tapete, Fliesen, Loop in einem Lied), das an der "
        "Stossstelle nicht passt. Was macht ein weicher Übergang dort?"
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Frage 2.** Warum nimmt man für Sprache Rahmen von etwa 25 ms und nicht 5 ms oder 200 ms?
    Beschreibe für beide Extreme konkret, was im Ergebnis schiefgehen würde.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_2 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_2, mo.accordion({"Hinweis": mo.md(
        "Spiele mit Demo C. Rechne für 5 ms die Frequenzauflösung aus und vergleiche mit dem "
        "Abstand der Harmonischen. Und wie viele Laute passen in 200 ms?"
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Frage 3.** Was würde passieren, wenn du die Tonhöhe einer sehr tiefen Stimme (F0 = 60 Hz) mit
    einem 15-ms-Fenster messen willst? Wie viele Perioden passen hinein, und welche Folge hätte das
    für die Jitter-Werte in einer klinischen Studie?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_3 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_3, mo.accordion({"Hinweis": mo.md(
        "Demo D mit 60 Hz und 15 ms. Was macht ein Algorithmus, der nicht einmal eine ganze Periode "
        "sieht? Und wenn die Periodenschätzung von Rahmen zu Rahmen zufällig danebenliegt, wie "
        "wirkt sich das auf ein Mass für Periodenschwankungen aus (vgl. Lektion 3)?"
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Literatur

    - Allen, J. B. (1977). Short term spectral analysis, synthesis, and modification by discrete Fourier transform. *IEEE Transactions on Acoustics, Speech, and Signal Processing, 25*(3), 235 bis 238. https://doi.org/10.1109/TASSP.1977.1162950
    - Boersma, P. (1993). Accurate short-term analysis of the fundamental frequency and the harmonics-to-noise ratio of a sampled sound. *Proceedings of the Institute of Phonetic Sciences, University of Amsterdam, 17*, 97 bis 110.
    - Gabor, D. (1946). Theory of communication. *Journal of the Institution of Electrical Engineers, Part III, 93*(26), 429 bis 457.
    - Harris, F. J. (1978). On the use of windows for harmonic analysis with the discrete Fourier transform. *Proceedings of the IEEE, 66*(1), 51 bis 83. https://doi.org/10.1109/PROC.1978.10837
    - Nuttall, A. H. (1981). Some windows with very good sidelobe behavior. *IEEE Transactions on Acoustics, Speech, and Signal Processing, 29*(1), 84 bis 91. https://doi.org/10.1109/TASSP.1981.1163506
    - Paliwal, K. K., & Wójcicki, K. (2008). Effect of analysis window duration on speech intelligibility. *IEEE Signal Processing Letters, 15*, 785 bis 788. https://doi.org/10.1109/LSP.2008.2005755
    - Paliwal, K. K., Lyons, J. G., & Wójcicki, K. K. (2010). Preference for 20 to 40 ms window duration in speech analysis. *4th International Conference on Signal Processing and Communication Systems (ICSPCS).* https://doi.org/10.1109/ICSPCS.2010.5709770
    - Rabiner, L. R., & Schafer, R. W. (2010). *Theory and Applications of Digital Speech Processing.* Pearson.
    """)
    return


if __name__ == "__main__":
    app.run()
