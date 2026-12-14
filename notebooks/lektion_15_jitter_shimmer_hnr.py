# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "numpy",
#     "scipy",
#     "matplotlib",
#     "praat-parselmouth",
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
    import parselmouth
    from parselmouth.praat import call
    from scipy.io import wavfile
    from scipy.signal import lfilter

    # Chrome kennt den WAV-Namen von Python 3.14 nicht. Ohne diese Zeile bleiben die Töne stumm.
    mimetypes.add_type("audio/wav", ".wav")

    return call, io, lfilter, mo, np, parselmouth, plt, wavfile


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lektion 15: Stimmqualität mit Jitter, Shimmer und HNR

    *Modul 3: Sprachmerkmale*

    **Rückblick:** In Lektion 13 haben wir die Grundfrequenz F0 gemessen, also wie oft die Stimmlippen pro
    Sekunde schwingen, und in Lektion 14 mit LPC die Formanten, also den Filter. Heute schauen wir wieder auf
    die **Quelle**, aber nicht auf ihre durchschnittliche Tonhöhe, sondern darauf, **wie gleichmässig** sie
    schwingt: von einer Periode zur nächsten.

    ## Lernziele

    Nach dieser Lektion kannst du

    1. in eigenen Worten erklären, was **Jitter** (Schwankung der Periodendauer), **Shimmer** (Schwankung
       der Amplitude) und **HNR** (Verhältnis von harmonischem Anteil zu Rauschen) messen,
    2. die Formeln für Jitter local, RAP, PPQ5, Shimmer local und Shimmer in dB lesen und selbst
       programmieren,
    3. erklären, wie Praat die HNR über die **Autokorrelation** berechnet (Boersma, 1993) und wie sie sich
       von der CPP aus Lektion 12 unterscheidet,
    4. die wichtigsten **Fehlerquellen** benennen: grobe Zeitauflösung (Lektion 3), Oktavfehler
       (Lektion 13), Satzmelodie, leise Stimme, Hintergrundrauschen, Mikrofon und Kompression,
    5. begründen, warum diese Masse nur auf **ausgehaltenen Vokalen** sinnvoll sind, und einschätzen, was
       sie klinisch bei Stimmstörungen und Parkinson leisten und was nicht (Teixeira et al., 2013;
       Tsanas et al., 2012; Maryn et al., 2009).
    """)
    return


@app.cell
def _(call, io, lfilter, np, parselmouth, wavfile):
    SR = 16000
    VOKAL_A = (730, 1090, 2440, 3400)  # Formanten eines a (Peterson & Barney, 1952)

    def als_wav(x, sr=SR):
        puffer = io.BytesIO()
        x = x / max(np.max(np.abs(x)), 1e-9) * 0.8
        wavfile.write(puffer, sr, (x * 32767).astype(np.int16))
        return puffer.getvalue()

    def resonanz(x, fm, bw=90, sr=SR):
        """Ein Formant als Filter mit zwei Polen (Lektion 14)."""
        r = np.exp(-np.pi * bw / sr)
        th = 2 * np.pi * fm / sr
        return lfilter([1 - r], [1, -2 * r * np.cos(th), r * r], x)

    def stimme(f0=120, dauer=1.0, jitter=0.0, shimmer=0.0, hauch=0.0, gleiten=0.0,
               gefluestert=False, formanten=VOKAL_A, seed=0, sr=SR):
        """Künstlicher Vokal, Periode für Periode gebaut.

        jitter, shimmer: Standardabweichung der Periodendauer bzw. Amplitude in Prozent.
        hauch: Rauschen an der Stimmritze (relativ zur Quelle), gleiten: F0 steigt über die Dauer um diesen Anteil.
        Gibt Signal, wahre Periodendauern T (s) und wahre Amplituden A zurück.
        """
        rng = np.random.default_rng(seed)
        n = int(dauer * sr)
        t = np.arange(n) / sr
        if gefluestert:
            x = rng.standard_normal(n)
            T, A = np.array([]), np.array([])
        else:
            schluss, T, A = [0.0], [], []
            while schluss[-1] < dauer:
                f = f0 * (1 + gleiten * schluss[-1] / dauer)
                T.append((1 / f) * (1 + jitter / 100 * rng.standard_normal()))
                A.append(1 + shimmer / 100 * rng.standard_normal())
                schluss.append(schluss[-1] + T[-1])
            start = np.array(schluss[:-1])
            T, A = np.array(T), np.array(A)
            idx = np.searchsorted(start, t, side="right") - 1
            phi = (t - start[idx]) / T[idx]
            # Stimmlippenpuls (Rosenberg-Form): geschlossen, öffnen, schnell schliessen
            g = np.where(phi < 0.44, 0.0,
                         np.where(phi < 0.84, 0.5 * (1 - np.cos(np.pi * (phi - 0.44) / 0.4)),
                                  np.cos(np.pi / 2 * (phi - 0.84) / 0.16)))
            x = np.diff(g * A[idx], prepend=0)          # Abstrahlung an den Lippen
            x = x / np.std(x)
            if hauch > 0:
                x = x + hauch * rng.standard_normal(n)  # Rauschquelle an der Stimmritze
        for fm in formanten:
            x = resonanz(x, fm, sr=sr)
        x = x / np.max(np.abs(x)) * 0.8
        rampe = np.minimum(1, np.minimum(np.arange(n), n - np.arange(n)) / (0.01 * sr))
        return x * rampe, T, A

    # ---------- eigene Formeln (Abschnitt 3 und 4) ----------
    def jitter_local(T):
        return np.mean(np.abs(np.diff(T))) / np.mean(T) * 100

    def jitter_rap(T):
        glatt = (T[:-2] + T[1:-1] + T[2:]) / 3
        return np.mean(np.abs(T[1:-1] - glatt)) / np.mean(T) * 100

    def jitter_ppq5(T):
        glatt = np.convolve(T, np.ones(5) / 5, mode="valid")
        return np.mean(np.abs(T[2:-2] - glatt)) / np.mean(T) * 100

    def shimmer_local(A):
        return np.mean(np.abs(np.diff(A))) / np.mean(A) * 100

    def shimmer_db(A):
        return np.mean(np.abs(20 * np.log10(A[1:] / A[:-1])))

    def shimmer_apq3(A):
        glatt = (A[:-2] + A[1:-1] + A[2:]) / 3
        return np.mean(np.abs(A[1:-1] - glatt)) / np.mean(A) * 100

    # ---------- Praat über parselmouth ----------
    def praat_pulse(x, sr=SR, floor=75, ceiling=500):
        """Zeitpunkte der Stimmlippenpulse, wie Praat sie findet (Wellenform-Vergleich)."""
        s = parselmouth.Sound(x, sampling_frequency=sr)
        pp = call(s, "To PointProcess (periodic, cc)", floor, ceiling)
        n = call(pp, "Get number of points")
        zeiten = np.array([call(pp, "Get time from index", i + 1) for i in range(n)])
        return s, pp, zeiten

    def perioden_und_amplituden(x, zeiten, sr=SR):
        """Perioden zwischen Pulsen (0,1 bis 20 ms) und Spitzenamplitude jeder Periode."""
        T = np.diff(zeiten)
        A = np.array([np.max(np.abs(x[int(zeiten[i] * sr):int(zeiten[i + 1] * sr) + 1]))
                      for i in range(len(zeiten) - 1)]) if len(zeiten) > 1 else np.array([])
        ok = (T > 0.0001) & (T < 0.02)
        return T[ok], A[ok]

    def praat_messung(x, sr=SR, floor=75, ceiling=500):
        """Jitter, Shimmer und HNR mit den Standardwerten von Praat."""
        s, pp, zeiten = praat_pulse(x, sr, floor, ceiling)
        pitch = call(s, "To Pitch", 0, floor, ceiling)
        stimmhaft = call(pitch, "Count voiced frames") / max(call(pitch, "Get number of frames"), 1)
        if len(zeiten) < 10:
            return dict(stimmhaft=stimmhaft, pulse=len(zeiten), jl=np.nan, rap=np.nan, ppq5=np.nan,
                        sl=np.nan, sdb=np.nan, apq3=np.nan, hnr=np.nan)
        args = (0, 0, 0.0001, 0.02, 1.3)
        harm = call(s, "To Harmonicity (cc)", 0.01, floor, 0.1, 1.0)
        return dict(
            stimmhaft=stimmhaft, pulse=len(zeiten),
            jl=call(pp, "Get jitter (local)", *args) * 100,
            rap=call(pp, "Get jitter (rap)", *args) * 100,
            ppq5=call(pp, "Get jitter (ppq5)", *args) * 100,
            sl=call([s, pp], "Get shimmer (local)", *args, 1.6) * 100,
            sdb=call([s, pp], "Get shimmer (local_dB)", *args, 1.6),
            apq3=call([s, pp], "Get shimmer (apq3)", *args, 1.6) * 100,
            hnr=call(harm, "Get mean", 0, 0),
        )

    # ---------- eigene HNR über die Autokorrelation (Abschnitt 6) ----------
    def hnr_autokorr(x, sr=SR, floor=75, ceiling=500, rahmen_zurueck=None):
        """HNR nach der Idee von Boersma (1993): normierte Autokorrelation am Gipfel bei T0.
        Fenster = 3 Perioden des pitch floor, Hann-Fenster, Korrektur durch die Autokorrelation des Fensters."""
        N = int(3 / floor * sr)
        w = np.hanning(N + 2)[1:-1]
        rw = np.correlate(w, w, "full")[N - 1:]
        rw = rw / rw[0]
        lo, hi = int(sr / ceiling), int(sr / floor)
        werte, beispiel = [], None
        for s in range(0, len(x) - N, N // 4):
            f = (x[s:s + N] - np.mean(x[s:s + N])) * w
            r = np.correlate(f, f, "full")[N - 1:]
            if r[0] <= 1e-12:
                continue
            r = r / r[0] / rw
            k = lo + int(np.argmax(r[lo:hi]))
            a, b, c = r[k - 1], r[k], r[k + 1]
            d = 0.5 * (a - c) / (a - 2 * b + c)
            rmax = min(b - 0.25 * (a - c) * d, 0.99999)       # Parabel-Interpolation (Lektion 13)
            if rmax > 0.3:
                werte.append(10 * np.log10(rmax / (1 - rmax)))
                if beispiel is None and s > len(x) // 3:
                    beispiel = (r[:hi + 20], (k + d) / sr, rmax)
        return (np.mean(werte) if werte else np.nan), beispiel

    return (
        SR,
        als_wav,
        hnr_autokorr,
        jitter_local,
        jitter_ppq5,
        jitter_rap,
        perioden_und_amplituden,
        praat_messung,
        praat_pulse,
        shimmer_apq3,
        shimmer_db,
        shimmer_local,
        stimme,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Worum geht es? Gleichmässigkeit statt Tonhöhe

    Bisher haben wir F0 als **einen Wert pro Rahmen** gemessen, also eine Art Durchschnitt über einige
    Perioden. Eine gesunde Stimme ist aber nie perfekt gleichmässig. Jede Schwingung der Stimmlippen ist ein
    winziges bisschen länger oder kürzer und ein winziges bisschen lauter oder leiser als die vorige, und es
    entweicht immer etwas Luft, die rauscht. Bei einer **heiseren** oder **rauen** Stimme sind diese
    Unregelmässigkeiten grösser.

    > **Alltagsbeispiel:** Nach einem Konzert, bei dem du laut mitgesungen hast, oder bei einer Erkältung
    > klingt die Stimme rau, kratzig oder hauchig. Die Tonhöhe ist vielleicht fast dieselbe wie sonst, aber
    > die Schwingungen sind ungleichmässiger (geschwollene Stimmlippen schwingen nicht mehr sauber), und die
    > Stimmlippen schliessen nicht mehr ganz, sodass Luft rauschend entweicht.

    > **Analogie: Klatschen im Takt.** Stell dir eine Gruppe vor, die im Takt klatscht.
    >
    > - **Jitter** fragt: Wie ungleich sind die **Abstände** zwischen zwei Klatschern? (Zeit)
    > - **Shimmer** fragt: Wie ungleich **laut** sind zwei aufeinanderfolgende Klatscher? (Amplitude)
    > - **HNR** fragt: Wie laut ist das **Klatschen** im Vergleich zum **Rascheln und Murmeln** im Raum, das
    >   keinen Takt hat? (regelmässiger Anteil gegen Rauschen)

    Alle drei Masse beschreiben die **Quelle** im Quelle-Filter-Modell (Lektion 2): die Stimmlippen und die
    Luft, die an ihnen vorbeiströmt. Lieberman (1963) hat als einer der Ersten die Schwankung der
    Periodendauer bei gesunden und kranken Kehlköpfen gemessen; Yumoto, Gould und Baer (1982) haben die HNR
    als Mass für Heiserkeit eingeführt. Eine gute Übersicht über die Definitionen in Praat geben Teixeira,
    Oliveira und Lopes (2013).

    ## 2. Voraussetzung: die einzelnen Perioden finden

    Jitter und Shimmer brauchen nicht einen F0-Wert pro Rahmen, sondern **jede einzelne Periode**. Dazu
    muss ein Programm in der Wellenform die Zeitpunkte der Stimmlippenpulse markieren, also jeden Moment, in
    dem sich die Stimmlippen schliessen und den Vokaltrakt \"anschubsen\" (die Schaukel aus Lektion 14).

    Praat macht das in zwei Schritten (Befehl *To PointProcess (periodic, cc)*):

    1. Zuerst wird F0 wie in Lektion 13 über die Autokorrelation geschätzt. Damit weiss das Programm
       ungefähr, wie lang eine Periode ist.
    2. Dann sucht es in jeder Periode den passenden Puls und verschiebt die Markierung so lange, bis die
       Wellenform einer Periode am besten mit der nächsten übereinstimmt (Wellenform-Vergleich,
       \"cross-correlation\"). Zwischen den Abtastwerten wird interpoliert.

    Daraus entstehen zwei Zahlenreihen: die **Periodendauern** $T_1, T_2, \dots, T_N$ und die
    **Amplituden** $A_1, A_2, \dots, A_N$ (der grösste Ausschlag in jeder Periode). Auf diesen Reihen
    rechnen alle weiteren Formeln. **Wichtig:** Ist schon die Pulssuche falsch, zum Beispiel durch einen
    Oktavfehler aus Lektion 13, ist jedes Ergebnis danach wertlos.

    ## 3. Jitter: Schwankung der Periodendauer

    **Jitter (local)**, das meistbenutzte Mass:

    $$\text{Jitter}_{\text{local}} = \frac{\frac{1}{N-1}\sum_{i=1}^{N-1} |T_i - T_{i+1}|}{\frac{1}{N}\sum_{i=1}^{N} T_i} \cdot 100\,\%$$

    **In Worten:** Nimm jede Periode und vergleiche sie mit der nächsten. Wie viel länger oder kürzer ist
    sie? Mittle diese Unterschiede (ohne Vorzeichen) und teile durch die mittlere Periodendauer. Ergebnis:
    \"Im Schnitt ändert sich die Periode von einer Schwingung zur nächsten um so viel Prozent.\"

    Beispiel: Eine Männerstimme mit F0 = 100 Hz hat Perioden von 10 ms. Ein Jitter von 1 Prozent heisst, dass
    benachbarte Perioden sich im Schnitt um **0,1 ms** unterscheiden. Das ist winzig, und genau darum ist die
    Zeitauflösung so wichtig (Abschnitt 5).

    **Jitter (absolute)** ist derselbe Zähler ohne Teilen, also in Mikrosekunden. Er hängt stark von F0 ab
    (hohe Stimmen haben kurze Perioden und damit kleine absolute Unterschiede) und wird darum seltener
    verwendet.

    **RAP und PPQ5: Was ist mit langsamen Änderungen?** Beim normalen Sprechen gleitet F0 ständig nach oben
    und unten (Satzmelodie, Lektion 13). Auch ein langsames Zittern (Tremor, Lektion 7) verändert die
    Periodendauer. Jitter local zählt einen Teil dieser **gewollten oder langsamen** Änderungen fälschlich als
    Unregelmässigkeit mit. Deshalb gibt es geglättete Varianten:

    $$\text{RAP} = \frac{\frac{1}{N-2}\sum_{i=2}^{N-1} \left| T_i - \frac{T_{i-1}+T_i+T_{i+1}}{3} \right|}{\bar{T}} \cdot 100\,\%$$

    **In Worten:** Vergleiche jede Periode nicht mit der nächsten, sondern mit dem **Durchschnitt aus ihr
    und ihren zwei Nachbarn**. Eine langsame Veränderung steckt schon im Durchschnitt und wird darum nicht
    mitgezählt; übrig bleibt nur das schnelle Zappeln. **RAP** heisst relative average perturbation.
    **PPQ5** (period perturbation quotient) macht dasselbe mit **fünf** Perioden, glättet also noch etwas
    mehr. Das ist genau der Mittelwert-Tiefpass aus Lektion 10, angewandt auf die Reihe der Perioden.

    ## 4. Shimmer: Schwankung der Amplitude

    Shimmer ist dieselbe Idee für die Amplituden:

    $$\text{Shimmer}_{\text{local}} = \frac{\frac{1}{N-1}\sum_{i=1}^{N-1} |A_i - A_{i+1}|}{\frac{1}{N}\sum_{i=1}^{N} A_i} \cdot 100\,\%
    \qquad\qquad
    \text{Shimmer}_{\text{dB}} = \frac{1}{N-1}\sum_{i=1}^{N-1} \left| 20 \log_{10}\frac{A_{i+1}}{A_i} \right|$$

    **In Worten:** Links: Wie stark ändert sich die Lautstärke von einer Periode zur nächsten, in Prozent der
    mittleren Amplitude? Rechts: dasselbe in Dezibel (Lektion 4). Ein Shimmer von 0,35 dB heisst: Zwei
    benachbarte Perioden unterscheiden sich im Schnitt um 0,35 dB. **APQ3, APQ5, APQ11** sind wie RAP und
    PPQ5 die geglätteten Varianten über 3, 5 oder 11 Perioden.

    **Was Shimmer physiologisch bedeutet:** Die Lautstärke einer Periode hängt davon ab, wie kräftig und
    vollständig sich die Stimmlippen schliessen. Schliessen sie unregelmässig (Schwellung, Knötchen,
    Lähmung einer Seite) oder entweicht Luft, schwankt die Amplitude.

    ### Demo A: Eine künstliche Stimme mit einstellbarem Jitter, Shimmer und Hauch

    Wir bauen einen Vokal a Periode für Periode: Jede Periodendauer bekommt eine zufällige Abweichung
    (Jitter), jede Amplitude ebenfalls (Shimmer), und auf Wunsch kommt Rauschen an der Stimmritze dazu
    (Hauch). Weil wir die Stimme selbst gebaut haben, kennen wir die **wahren** Werte und können prüfen, wie
    gut die Messung ist. Gemessen wird zweimal: mit **unseren Formeln** auf den von Praat gefundenen Pulsen
    und mit **Praat selbst** (über parselmouth; Jadoul et al., 2018).
    """)
    return


@app.cell
def _(mo):
    f0_a = mo.ui.slider(80, 300, value=120, step=5, label="F0 (Hz)", show_value=True)
    jitter_a = mo.ui.slider(0.0, 3.0, value=0.5, step=0.1, label="Jitter (Prozent, Streuung)", show_value=True)
    shimmer_a = mo.ui.slider(0.0, 10.0, value=2.0, step=0.5, label="Shimmer (Prozent, Streuung)",
                             show_value=True)
    hauch_a = mo.ui.slider(0.0, 1.0, value=0.0, step=0.05, label="Hauch (Rauschen)", show_value=True)
    mo.vstack([mo.hstack([f0_a, jitter_a]), mo.hstack([shimmer_a, hauch_a])])
    return f0_a, hauch_a, jitter_a, shimmer_a


@app.cell
def _(
    SR,
    als_wav,
    f0_a,
    hauch_a,
    jitter_a,
    jitter_local,
    jitter_rap,
    mo,
    np,
    perioden_und_amplituden,
    plt,
    praat_messung,
    praat_pulse,
    shimmer_a,
    shimmer_db,
    shimmer_local,
    stimme,
):
    _x, _Tw, _Aw = stimme(f0_a.value, 1.0, jitter_a.value, shimmer_a.value, hauch_a.value, seed=1)
    _, _, _zeiten = praat_pulse(_x)
    _T, _A = perioden_und_amplituden(_x, _zeiten)
    _p = praat_messung(_x)

    _fig, _ax = plt.subplots(3, 1, figsize=(11, 7.5))
    _t = np.arange(len(_x)) / SR
    _m = (_t > 0.4) & (_t < 0.46)
    _ax[0].plot(_t[_m] * 1000, _x[_m], color="black", lw=1)
    for _z in _zeiten[(_zeiten > 0.4) & (_zeiten < 0.46)]:
        _ax[0].axvline(_z * 1000, color="tab:red", lw=1, ls="--")
    _ax[0].set_title("Wellenform (60 ms) mit den von Praat gefundenen Pulsen (rot)")
    _ax[0].set_xlabel("Zeit (ms)")
    _ax[1].plot(_T * 1000, "o-", color="tab:blue", ms=3, label="gemessen")
    _ax[1].plot(_Tw * 1000, color="tab:green", lw=1, alpha=0.6, label="wahr")
    _ax[1].set_ylabel("Periode (ms)")
    _ax[1].set_title("Periodendauer T_i von Periode zu Periode (Jitter = wie stark die Kurve zappelt)")
    _ax[1].legend(fontsize=8)
    _ax[2].plot(_A / np.mean(_A), "o-", color="tab:orange", ms=3, label="gemessen (relativ)")
    _ax[2].plot(_Aw / np.mean(_Aw), color="tab:green", lw=1, alpha=0.6, label="wahr (relativ)")
    _ax[2].set_ylabel("Amplitude")
    _ax[2].set_xlabel("Nummer der Periode")
    _ax[2].set_title("Amplitude A_i von Periode zu Periode (Shimmer)")
    _ax[2].legend(fontsize=8)
    plt.tight_layout()

    def _f(v, e=""):
        return "n. b." if v is None or np.isnan(v) else f"{v:.2f}{e}"

    _tab = (
        "| Mass | wahr (aus dem Bauplan) | unsere Formeln | Praat |\n|---|---|---|---|\n"
        f"| Jitter local (%) | {_f(jitter_local(_Tw))} | {_f(jitter_local(_T))} | {_f(_p['jl'])} |\n"
        f"| Jitter RAP (%) | {_f(jitter_rap(_Tw))} | {_f(jitter_rap(_T))} | {_f(_p['rap'])} |\n"
        f"| Shimmer local (%) | {_f(shimmer_local(_Aw))} | {_f(shimmer_local(_A))} | {_f(_p['sl'])} |\n"
        f"| Shimmer (dB) | {_f(shimmer_db(_Aw))} | {_f(shimmer_db(_A))} | {_f(_p['sdb'])} |\n"
        f"| HNR (dB) | | | {_f(_p['hnr'])} |\n"
    )
    mo.vstack([_fig, mo.md(_tab), mo.audio(als_wav(_x))])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Probiere aus und beobachte:**

    - **Alles auf 0:** Jitter und Shimmer sind praktisch null, die HNR liegt über 40 dB. So klingt eine
      Maschine, nicht ein Mensch.
    - **Jitter 1 Prozent, Shimmer 3 Prozent, Hauch 0:** ungefähr an der Grenze, die Praat als \"auffällig\"
      nennt (Abschnitt 8). Hör genau hin, der Unterschied zu 0 ist hörbar, aber klein.
    - **Nur Hauch hochdrehen** (Jitter und Shimmer auf 0): Die Stimmlippen schwingen in unserem Modell
      **perfekt regelmässig**, trotzdem steigt der gemessene **Shimmer** stark an (bei Hauch 0,3 schon über
      10 Prozent) und die HNR fällt. Das Rauschen verändert die Spitzenwerte jeder Periode zufällig. Jitter
      bleibt dagegen erstaunlich klein, weil Praat die Pulse über den Vergleich ganzer Perioden findet.
      **Merke:** Hoher Shimmer heisst nicht automatisch, dass die Stimmlippen unregelmässig schwingen; es
      kann auch Rauschen sein.
    - **F0 hoch (250 Hz) und Shimmer 0:** Auch ohne eingebauten Shimmer misst man etwas, weil die
      Formanten von einer Periode in die nächste nachklingen. Bei hohen Stimmen überlappen sich die Perioden
      stärker. Synthesestudien zeigen genau diesen Effekt: Jitter und Shimmer steigen mit F0, obwohl die
      Quelle gleich regelmässig ist (Baker et al., 2023).
    - Die gemessene Jitter liegt meist **etwas unter** dem wahren Wert: Formanten, die nachklingen, glätten
      die Pulse ein wenig.

    ## 5. Fehlerquelle Zeitauflösung (Anknüpfung an Lektion 3)

    In Lektion 3 hast du gelernt, dass ein Signal nur alle $1/f_s$ Sekunden abgetastet wird. Bei 8 kHz sind
    das 125 Mikrosekunden, bei 16 kHz 62,5 und bei 44,1 kHz etwa 23 Mikrosekunden. Wer den Pulszeitpunkt nur
    auf den nächsten Abtastwert **rundet**, macht bei jeder Periode einen kleinen Fehler. Bei einer
    Periode von 8,3 ms (F0 = 120 Hz) und 8 kHz ist dieser Rundungsfehler schon so gross wie der Jitter einer
    gesunden Stimme.

    $$\text{Rundungs-Jitter} \approx \frac{\text{Abstand zweier Abtastwerte}}{\text{Periodendauer}} \cdot \text{(Faktor um 0,5)}$$

    **In Worten:** Je gröber das Zeitraster im Verhältnis zur Periode, desto mehr \"Schein-Jitter\" entsteht.
    Darum ist Jitter bei hohen Stimmen (kurze Perioden) und niedrigen Abtastraten besonders anfällig. Abhilfe
    ist die **Interpolation** zwischen den Abtastwerten (Parabel wie in Lektion 13, oder der
    Wellenform-Vergleich von Praat). Das ist kein Aliasing! Aliasing (Lektion 3) verfälscht Frequenzen,
    hier geht es um die **Genauigkeit eines Zeitpunkts**.

    ### Demo B: Rundungsfehler gegen Interpolation

    Die Stimme ist **perfekt regelmässig** (wahrer Jitter 0). Links werden die wahren Pulszeitpunkte auf das
    Abtastraster gerundet, rechts misst Praat mit Interpolation.
    """)
    return


@app.cell
def _(mo):
    fs_b = mo.ui.dropdown({"8000 Hz (Telefon)": 8000, "16000 Hz": 16000, "22050 Hz": 22050,
                           "44100 Hz (CD)": 44100}, value="8000 Hz (Telefon)", label="Abtastrate")
    f0_b = mo.ui.slider(80, 300, value=120, step=5, label="F0 (Hz)", show_value=True)
    mo.hstack([fs_b, f0_b])
    return f0_b, fs_b


@app.cell
def _(f0_b, fs_b, jitter_local, mo, np, plt, praat_messung, stimme):
    _fs = fs_b.value
    _x, _Tw, _ = stimme(f0_b.value, 1.0, 0.0, 0.0, 0.0, sr=_fs, seed=2)
    _zeiten = np.cumsum(_Tw)
    _gerundet = np.round(_zeiten * _fs) / _fs
    _Tr = np.diff(_gerundet)
    _jr = jitter_local(_Tr)
    _jp = praat_messung(_x, sr=_fs)["jl"]

    _fig, _ax = plt.subplots(1, 1, figsize=(11, 3.4))
    _ax.plot(_Tr[:60] * 1e6, "o-", ms=3, color="tab:red", label="auf Abtastraster gerundet")
    _ax.plot(np.diff(_zeiten)[:60] * 1e6, color="tab:green", lw=2, label="wahre Periode")
    _ax.set_xlabel("Nummer der Periode")
    _ax.set_ylabel("Periode (Mikrosekunden)")
    _ax.set_title(f"F0 = {f0_b.value} Hz, Abtastabstand = {1e6 / _fs:.1f} Mikrosekunden")
    _ax.legend(fontsize=8)
    plt.tight_layout()
    mo.vstack([
        _fig,
        mo.md(
            f"Wahrer Jitter: **0 Prozent**. Gerundet: **{_jr:.2f} Prozent**. Praat mit Interpolation: "
            f"**{_jp:.2f} Prozent**. Zum Vergleich: Die Praat-Grenze für \"auffällig\" liegt bei 1,04 Prozent."
        ),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Was du sehen solltest:** Bei 8 kHz und F0 = 120 Hz springt die gerundete Periode zwischen zwei Werten
    hin und her, und es entsteht ein Schein-Jitter von etwa **1 Prozent**, also fast genau an der
    Praat-Grenze für eine auffällige Stimme. Bei F0 = 250 Hz wird es noch schlimmer. Bei 44,1 kHz schrumpft
    der Fehler auf etwa ein Viertel. Praat mit Interpolation meldet in allen Fällen fast 0. Genau dieser
    Mechanismus macht eine gesunde Stimme bei grober Abtastung \"kränker\" (falsch positiv), wie du es in
    Lektion 3 überlegt hast.

    ## 6. HNR: Wie viel ist Klang, wie viel ist Rauschen?

    Die **Harmonics-to-Noise Ratio** vergleicht die Energie des **periodischen** Anteils (Harmonische) mit
    der Energie des **nicht periodischen** Anteils (Rauschen), in Dezibel:

    $$\text{HNR} = 10 \cdot \log_{10} \frac{\text{Energie periodischer Anteil}}{\text{Energie Rauschanteil}} \ \text{dB}$$

    **In Worten:** 0 dB heisst: gleich viel Klang wie Rauschen. 20 dB heisst: Der Klang hat 100-mal mehr
    Energie als das Rauschen. Je grösser, desto \"sauberer\" die Stimme.

    **Wie trennt man die beiden Anteile?** Yumoto et al. (1982) haben 50 Perioden übereinandergelegt und
    gemittelt: Der Mittelwert ist der periodische Anteil, die Abweichungen davon sind das Rauschen. Boersma
    (1993) hat einen eleganteren Weg gezeigt, den Praat bis heute verwendet, nämlich die **normierte
    Autokorrelation** aus Lektion 13. Die Autokorrelation beim Lag einer Periode, $r(T_0)$, sagt, wie
    ähnlich das Signal sich selbst eine Periode später ist. Ist das Signal perfekt periodisch, ist
    $r(T_0) = 1$. Kommt Rauschen dazu, sinkt $r(T_0)$, und zwar genau um den **Energieanteil des Rauschens**,
    denn Rauschen ist sich eine Periode später nicht mehr ähnlich. Also ist

    $$r_{\max} = \text{Anteil periodisch}, \quad 1 - r_{\max} = \text{Anteil Rauschen}, \quad
    \text{HNR} = 10 \cdot \log_{10} \frac{r_{\max}}{1 - r_{\max}}$$

    **In Worten:** Wenn das Signal eine Periode später noch zu 99 Prozent mit sich selbst übereinstimmt,
    dann ist 1 Prozent Rauschen, und die HNR ist $10 \log_{10}(99) \approx 20$ dB.

    | $r_{\max}$ | 0,5 | 0,9 | 0,99 | 0,999 |
    |---|---|---|---|---|
    | HNR | 0 dB | 9,5 dB | 20 dB | 30 dB |

    Boersma (1993) hat zwei technische Verbesserungen eingeführt, die unsere Funktion `hnr_autokorr`
    nachbaut: Die Autokorrelation wird durch die Autokorrelation des **Fensters** geteilt (sonst sinkt
    $r(T_0)$ schon allein, weil das Hann-Fenster an den Rändern ausblendet, Lektion 8), und der Gipfel wird
    zwischen den Abtastwerten **interpoliert**. Das Fenster ist 3 Perioden des pitch floor lang (Lektion 8
    und 13; in Praat ist die Voreinstellung für Harmonicity sogar 4,5 Perioden).

    **Achtung, HNR misst nicht nur Rauschen:** Auch Jitter und Shimmer machen eine Periode der nächsten
    unähnlicher und senken damit $r(T_0)$. Eine niedrige HNR kann also von Hauch, von unregelmässiger
    Schwingung oder von beidem kommen.

    ### Demo C: Die HNR aus der Autokorrelation ablesen
    """)
    return


@app.cell
def _(mo):
    hauch_c = mo.ui.slider(0.0, 1.0, value=0.2, step=0.05, label="Hauch (Rauschen)", show_value=True)
    jitter_c = mo.ui.slider(0.0, 3.0, value=0.0, step=0.1, label="Jitter (Prozent)", show_value=True)
    mo.hstack([hauch_c, jitter_c])
    return hauch_c, jitter_c


@app.cell
def _(
    SR,
    als_wav,
    hauch_c,
    hnr_autokorr,
    jitter_c,
    mo,
    np,
    plt,
    praat_messung,
    stimme,
):
    _x, _, _ = stimme(120, 1.0, jitter_c.value, 0.0, hauch_c.value, seed=4)
    _hnr, _bsp = hnr_autokorr(_x)
    _praat = praat_messung(_x)["hnr"]

    # Kurve: HNR gegen Hauch (bei aktuellem Jitter)
    _stufen = np.linspace(0, 1, 11)
    _kurve = [hnr_autokorr(stimme(120, 0.6, jitter_c.value, 0.0, _h, seed=4)[0])[0] for _h in _stufen]

    _fig, _ax = plt.subplots(1, 2, figsize=(12, 3.8))
    if _bsp is not None:
        _r, _t0, _rm = _bsp
        _lag = np.arange(len(_r)) / SR * 1000
        _ax[0].plot(_lag, _r, color="tab:blue")
        _ax[0].axvline(_t0 * 1000, color="tab:red", ls="--")
        _ax[0].axhline(_rm, color="tab:red", lw=0.8)
        _ax[0].text(_t0 * 1000 + 0.3, _rm - 0.12, f"r_max = {_rm:.3f}", color="tab:red")
    _ax[0].set_ylim(-1, 1.05)
    _ax[0].set_xlabel("Verschiebung (ms)")
    _ax[0].set_title("Normierte Autokorrelation eines Rahmens")
    _ax[1].plot(_stufen, _kurve, "o-", color="tab:purple")
    _ax[1].axvline(hauch_c.value, color="gray", ls=":")
    _ax[1].axhline(20, color="tab:green", ls="--", lw=0.8)
    _ax[1].text(0.6, 21, "etwa 20 dB: gesundes a (Praat-Handbuch)", fontsize=8, color="tab:green")
    _ax[1].set_xlabel("Hauch")
    _ax[1].set_ylabel("HNR (dB)")
    _ax[1].set_title("HNR fällt, wenn das Rauschen zunimmt")
    plt.tight_layout()
    mo.vstack([
        _fig,
        mo.md(f"Unsere HNR: **{_hnr:.1f} dB**, Praat: **{_praat:.1f} dB**."),
        mo.audio(als_wav(_x)),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Was du sehen solltest:** Der Gipfel der Autokorrelation liegt bei etwa 8,3 ms (eine Periode bei
    120 Hz). Mit mehr Hauch sinkt er, und die HNR fällt. Bei Hauch 0 und Jitter 2 Prozent sinkt die HNR
    ebenfalls, obwohl kein Rauschen da ist. Unsere einfache Funktion und Praat liegen meist nur 1 bis 2 dB
    auseinander.

    **HNR gegen CPP (Lektion 12):** Beide fragen: \"Wie periodisch ist die Stimme?\" Die HNR schaut dazu im
    **Zeitbereich** auf die Ähnlichkeit einer Periode mit der nächsten und braucht eine gute F0-Schätzung.
    Die CPP schaut im **Cepstrum**, wie deutlich der Gipfel bei $1/F_0$ aus dem Untergrund herausragt, und
    braucht keine einzelnen Perioden. Darum funktioniert die CPP auch bei sehr gestörten Stimmen und in
    fliessender Sprache, wo die Pulssuche scheitert. Die Meta-Analyse von Maryn et al. (2009) fand, dass
    nur wenige akustische Masse stark mit dem Höreindruck von Fachleuten zusammenhängen; Cepstrum-Masse wie
    die CPP gehörten zu den besten. Die Empfehlungen der ASHA (Patel et al., 2018) nennen deshalb CPP als
    Kernmass, Jitter und Shimmer dagegen nur noch mit Vorbehalt.

    ## 7. Die Rauschquelle: behauchte Stimme und Flüstern

    Erinnere dich an Lektion 2 und 5: Es gibt **zwei** mögliche Quellen. Die schwingenden Stimmlippen
    erzeugen einen periodischen Klang (Harmonische). **Turbulente Luft**, die durch eine Engstelle gepresst
    wird, erzeugt **Rauschen**. Beim s ist die Engstelle zwischen Zunge und Zähnen, beim **Flüstern** und
    beim **Hauch** ist sie an der Stimmritze selbst.

    - **Behauchte Stimme:** Die Stimmlippen schwingen, schliessen aber nicht vollständig (zum Beispiel bei
      einer Lähmung einer Seite, bei Knötchen oder einfach beim sanften, hauchigen Sprechen). Es gibt
      **beide Quellen gleichzeitig**: Harmonische plus Rauschen. Folge: HNR sinkt, Shimmer steigt (das
      Rauschen verfälscht die Spitzenwerte), F0 ist aber noch messbar.
    - **Flüstern:** Die Stimmlippen schwingen **gar nicht**. Es gibt nur die Rauschquelle, also **keine
      Perioden**. Jitter, Shimmer und HNR sind dann **nicht definiert**. Die korrekte Antwort ist \"nicht
      messbar\" (NaN), nicht 0 und nicht eine Zahl. Der Vokaltrakt formt das Rauschen trotzdem (Formanten,
      Lektion 14), darum versteht man geflüsterte Wörter.

    **Gefahr:** Ein Programm liefert fast immer **irgendeine** Zahl. Probiere in Demo D die Einstellung
    \"geflüstert\": Unsere künstlichen Formanten sind sehr schmal und lassen das Rauschen in manchen Rahmen
    leicht periodisch aussehen. Praat findet dann scheinbare \"Pulse\" und meldet Jitter und HNR, obwohl gar
    keine Stimmlippe schwingt. Ehrlich messen heisst: zuerst prüfen, ob überhaupt eine stimmhafte, stabile
    Phonation vorliegt.

    ## 8. Fehlerquellen, Normwerte und Grenzen

    **Signaltypen nach Titze (1995):** Typ 1 ist fast periodisch, Typ 2 hat starke Modulationen oder
    Subharmonische (zum Beispiel jede zweite Periode schwächer), Typ 3 ist unregelmässig bis chaotisch.
    Sprecher et al. (2010) ergänzten Typ 4, der fast nur aus Rauschen besteht. Jitter und Shimmer sind nur
    für **Typ 1** (und eingeschränkt Typ 2) zuverlässig. Gerade die kränksten Stimmen kann man damit also oft
    **nicht** messen; dort braucht man CPP, Spektrogramm und Höreindruck.

    **Nur ausgehaltene Vokale.** In fliessender Sprache wechseln stimmhafte und stimmlose Laute, F0 gleitet
    ständig (Intonation), Anfang und Ende jedes Vokals sind instabil. Jede Grenze zwischen Lauten erzeugt
    riesige Scheinsprünge in Periode und Amplitude. Standard ist deshalb ein **ausgehaltenes a** von
    mehreren Sekunden, aus dessen **stabiler Mitte** man misst.

    **Lautstärke.** Brockmann et al. (2008) liessen 57 gesunde Erwachsene ein a leise, mittel und laut
    halten: Jitter und Shimmer stiegen deutlich, wenn die Stimme leiser wurde, besonders unter etwa 75 bis
    80 dB Schalldruckpegel. Ein Teil des Unterschieds zwischen Männern und Frauen erklärte sich durch
    unterschiedliche Gewohnheitslautstärke. Brockmann-Bauser et al. (2018) fanden dasselbe bei Patientinnen
    mit Stimmstörungen. **Folge für die Klinik:** Wer leise spricht (zum Beispiel bei Parkinson, Lektion 6),
    hat schon deshalb mehr Jitter und Shimmer. Die Lautstärke muss mitgemessen oder vorgegeben werden.

    **Hintergrundrauschen.** Deliyski, Shaw und Evans (2005) empfehlen für Stimmqualitätsmasse ein
    Signal-Rausch-Verhältnis über **42 dB**; über 30 dB ist akzeptabel, darunter sind die Werte unbrauchbar.

    **Mikrofon, Smartphone, Kompression.** Jannetts et al. (2019) verglichen Smartphones mit einem
    Studiomikrofon: Mittlere F0 und CPP waren ausreichend zuverlässig, die Zufallsfehler von **Jitter und
    Shimmer waren problematisch**. Verlustbehaftete Kompression (MP3, Messenger-Sprachnachrichten,
    Videokonferenz) verändert die Feinstruktur der Wellenform und damit genau das, was Jitter und Shimmer
    messen. Für solche Aufnahmen gilt: Jitter und Shimmer nicht verwenden oder sehr vorsichtig
    interpretieren.

    **Oktavfehler (Lektion 13).** Ist der pitch ceiling zu tief, findet Praat nur jeden zweiten Puls: Die
    \"Perioden\" sind doppelt so lang, Jitter wird falsch. Springt die Erkennung zwischen richtig und halbiert,
    entstehen riesige Sprünge, die als Jitter von vielen Prozent erscheinen.

    ### Demo D: Fehlerquellen ausprobieren
    """)
    return


@app.cell
def _(mo):
    quelle_d = mo.ui.radio(["stimmhaft", "behaucht", "geflüstert"], value="stimmhaft", label="Quelle",
                           inline=True)
    gleiten_d = mo.ui.slider(0.0, 1.0, value=0.0, step=0.1, label="F0-Gleiten (Anteil Anstieg in 1 s)",
                             show_value=True)
    snr_d = mo.ui.slider(10, 60, value=60, step=5, label="Raumrauschen: Signal-Rausch-Abstand (dB)",
                         show_value=True)
    ceiling_d = mo.ui.slider(100, 500, value=500, step=10, label="pitch ceiling (Hz)", show_value=True)
    mo.vstack([quelle_d, mo.hstack([gleiten_d, snr_d]), ceiling_d])
    return ceiling_d, gleiten_d, quelle_d, snr_d


@app.cell
def _(
    als_wav,
    ceiling_d,
    gleiten_d,
    mo,
    np,
    praat_messung,
    quelle_d,
    snr_d,
    stimme,
):
    _x, _, _ = stimme(140, 1.0, 0.3, 1.5, hauch=0.4 if quelle_d.value == "behaucht" else 0.0,
                      gleiten=gleiten_d.value, gefluestert=quelle_d.value == "geflüstert", seed=6)
    _n = np.random.default_rng(9).standard_normal(len(_x))
    _x = _x + _n / np.std(_n) * np.std(_x) * 10 ** (-snr_d.value / 20)
    _p = praat_messung(_x, ceiling=ceiling_d.value)
    _gueltig = _p["stimmhaft"] > 0.8 and quelle_d.value != "geflüstert"

    def _f(v):
        return "n. b." if np.isnan(v) else f"{v:.2f}"

    _tab = (
        "| Mass | Wert | Praat-Grenze (Teixeira et al., 2013) |\n|---|---|---|\n"
        f"| Anteil stimmhafter Rahmen | {_p['stimmhaft'] * 100:.0f} % | |\n"
        f"| Jitter local (%) | {_f(_p['jl'])} | 1,04 |\n"
        f"| Jitter RAP (%) | {_f(_p['rap'])} | 0,68 |\n"
        f"| Jitter PPQ5 (%) | {_f(_p['ppq5'])} | 0,84 |\n"
        f"| Shimmer local (%) | {_f(_p['sl'])} | 3,81 |\n"
        f"| Shimmer (dB) | {_f(_p['sdb'])} | 0,35 |\n"
        f"| HNR (dB) | {_f(_p['hnr'])} | |\n"
    )
    _hinweis = ("**Plausibel:** stabile, stimmhafte Phonation." if _gueltig else
                "**Vorsicht:** Hier sollte man \"nicht messbar\" (NaN) berichten. Entweder schwingen keine "
                "Stimmlippen (Flüstern), oder Praat erkennt zu wenige stimmhafte Rahmen. Die Zahlen oben sind "
                "Artefakte.")
    mo.vstack([mo.md(_tab), mo.md(_hinweis), mo.audio(als_wav(_x))])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Probiere aus:**

    - **F0-Gleiten auf 1,0** (F0 steigt in einer Sekunde von 140 auf 280 Hz, wie eine sehr starke
      Satzmelodie): Jitter local steigt, RAP und PPQ5 kaum. Die geglätteten Masse rechnen die langsame
      Änderung heraus (Abschnitt 3).
    - **Raumrauschen auf 20 dB oder 10 dB:** Jitter bleibt fast gleich, Shimmer steigt, HNR fällt deutlich.
      Unter 30 dB werden die Werte unbrauchbar (Deliyski et al., 2005).
    - **Behaucht:** HNR fällt stark, Shimmer liegt über der Grenze, Jitter oft nicht. Das Muster \"Shimmer
      und HNR auffällig, Jitter normal\" passt zu einer Rauschquelle, nicht zu einer unregelmässigen Schwingung.
    - **Geflüstert:** Praat meldet trotzdem Zahlen. Hier ist die einzige richtige Antwort NaN.
    - **pitch ceiling auf 130 Hz** bei einer Stimme mit 140 Hz: Die wahre F0 liegt ausserhalb des
      Suchbereichs, Praat findet keine passenden Pulse mehr, und alles wird \"n. b.\". Hier merkt man den
      Fehler wenigstens. Gefährlicher ist bei echten Stimmen ein Oktavfehler, der nur **manchmal** auftritt
      (Lektion 13): Dann wechseln richtige und doppelt so lange \"Perioden\", und Jitter springt auf viele
      Prozent, ohne dass das Programm warnt. Mit 500 Hz ist alles in Ordnung.

    ## 9. Klinische Anwendung: Sprache als Biomarker

    **Stimmstörungen.** Jitter, Shimmer und HNR werden seit Jahrzehnten in der Stimmdiagnostik verwendet,
    zum Beispiel vor und nach einer Operation von Stimmlippenpolypen oder bei einer Stimmlippenlähmung.
    Yumoto et al. (1982) zeigten, dass ihre HNR mit der Einschätzung von Heiserkeit im Spektrogramm durch
    Fachleute stark übereinstimmte (Rangkorrelation 0,85) und Therapieerfolge abbilden konnte. Die
    Begeisterung ist inzwischen gedämpft: Maryn et al. (2009) und die ASHA-Empfehlungen (Patel et al., 2018)
    bevorzugen Cepstrum-Masse, weil Jitter und Shimmer stark von Lautstärke, Aufnahme und Signaltyp abhängen.

    **Parkinson.** Little et al. (2009) und Tsanas et al. (2012) berechneten aus ausgehaltenen Vokalen
    viele \"Dysphonie-Masse\", darunter Jitter-, Shimmer- und HNR-Varianten, und trennten Menschen mit und
    ohne Parkinson mit hoher Genauigkeit (bei Tsanas et al. fast 99 Prozent, mit 10 Merkmalen). Beide
    Studien sind wichtig, aber klein: Tsanas et al. hatten 263 Aufnahmen von nur **43 Personen**, also
    mehrere Aufnahmen pro Person. Landen Aufnahmen derselben Person im Training und im Test, lernt das Modell
    teilweise die Person statt der Krankheit wieder zu erkennen (Datenleck, Lektion 20). Solche Zahlen sind
    darum eher eine Obergrenze. Bei früher, unbehandelter Parkinson-Krankheit war die
    **F0-Variabilität in fliessender Sprache** (Monotonie, Lektion 13) ein besseres Trennmass als die
    Stimmqualität im ausgehaltenen Vokal (Rusz et al., 2011).

    **Warum hängt Parkinson mit der Stimmqualität zusammen?** Die Stimmlippen schliessen oft nicht mehr
    kräftig (Hypokinese, verminderte Spannung), die Stimme wird leiser (Lektion 6) und behauchter. Beides
    erhöht Jitter und Shimmer und senkt die HNR. Achtung vor dem Zirkelschluss: Ein Teil des Effekts kann
    einfach daran liegen, dass die Personen **leiser** sprechen (Brockmann et al., 2008).

    ## 10. Wichtige Zahlen und Faustregeln

    | Grösse | Wert |
    |---|---|
    | Praat-Grenze Jitter local | 1,04 Prozent (aus MDVP übernommen; Teixeira et al., 2013) |
    | Praat-Grenze Jitter RAP / PPQ5 | 0,68 / 0,84 Prozent |
    | Praat-Grenze Shimmer local / dB | 3,81 Prozent / 0,35 dB |
    | HNR gesundes a oder i | etwa 20 dB (Praat-Handbuch; beim u höher) |
    | HNR aus Autokorrelation | $10 \log_{10}(r_{\max}/(1-r_{\max}))$; 0,99 ergibt 20 dB |
    | Praat-Einstellungen | Perioden 0,1 bis 20 ms, maximaler Periodenfaktor 1,3, Amplitudenfaktor 1,6 |
    | Zeitauflösung | 8 kHz: 125 Mikrosekunden; 16 kHz: 62,5; 44,1 kHz: 23 |
    | Rundungs-Jitter ohne Interpolation | etwa 1 Prozent bei 8 kHz und F0 = 120 Hz |
    | Signal-Rausch-Abstand | empfohlen über 42 dB, mindestens 30 dB (Deliyski et al., 2005) |
    | Lautstärke | gleiche, nicht zu leise Phonation; unter etwa 80 dB SPL steigen Jitter und Shimmer |
    | Aufgabe | ausgehaltenes a, mehrere Sekunden, stabile Mitte |

    Die Grenzwerte sind **Orientierung, keine Diagnose**. Sie stammen aus einem anderen Programm (MDVP),
    gelten für ausgehaltene Vokale unter guten Bedingungen und hängen von Alter, Geschlecht und Lautstärke ab.

    ## 11. Typische Fehler und Missverständnisse

    - **\"Jitter ist eine Frequenz im Spektrum.\"** Nein. Jitter ist eine Schwankung der **Periodendauer im
      Zeitbereich**, von einer Schwingung zur nächsten.
    - **\"Hoher Shimmer heisst unregelmässige Stimmlippen.\"** Nicht unbedingt. Rauschen (Hauch, Raum)
      erhöht Shimmer auch bei regelmässiger Schwingung.
    - **Jitter aus Sätzen oder Telefonaufnahmen berechnen:** Intonation, Lautgrenzen und grobe Abtastung
      erzeugen Schein-Jitter.
    - **Leise gegen laut vergleichen:** Leisere Stimmen haben mehr Jitter und Shimmer, auch wenn sie gesund
      sind.
    - **Zahlen bei Flüstern oder Typ-3/4-Signalen berichten:** Es gibt keine Perioden; korrekt ist NaN.
    - **HNR mit CPP verwechseln:** gleiche Frage, andere Methode; CPP ist robuster.
    - **Grenzwerte als Diagnose lesen.** Sie sind grobe Orientierungswerte aus einem bestimmten Programm.
    - **Hohe Genauigkeit kleiner Studien übernehmen,** ohne zu prüfen, ob Personen im Training und Test
      getrennt waren.

    ## 12. Bezug zu anderen Lektionen

    - **Lektion 2 und 5:** zwei Quellen (Stimmlippen und turbulente Luft); Hauch und Flüstern.
    - **Lektion 3:** Abtastung und Zeitauflösung als Ursache für Schein-Jitter.
    - **Lektion 4:** Dezibel für Shimmer (dB) und HNR.
    - **Lektion 6:** Lautstärke (RMS) und Hypophonie bei Parkinson als Störfaktor.
    - **Lektion 8:** Fensterlänge (mindestens 3 Perioden des pitch floor) und Fensterkorrektur.
    - **Lektion 10:** RAP und PPQ5 als Mittelwert-Tiefpass auf der Periodenreihe.
    - **Lektion 12:** CPP als robustere Alternative zur HNR.
    - **Lektion 13:** Autokorrelation, Pulse, Oktavfehler, pitch floor und ceiling.
    - **Ausblick:** Lektion 16 (Prosodie: die langsamen Änderungen, die RAP herausrechnet, werden dort das
      eigentliche Signal), Lektion 18 (Jitter, Shimmer und HNR in eGeMAPS; Eyben et al., 2016), Lektion 19
      (Praat und parselmouth im Detail), Lektion 20 (Datenlecks bei mehreren Aufnahmen pro Person).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 13. Übung: Jitter und Shimmer selbst berechnen

    Gegeben sind die Periodendauern (in Millisekunden) und Amplituden von drei ausgehaltenen Vokalen:
    `uebung["X"]`, `uebung["Y"]` und `uebung["Z"]`. Jeder Eintrag ist ein Paar `(T_ms, A)`.

    Schreibe vier Funktionen:

    1. `mein_jitter_local(T)`: mittlerer Betrag der Differenz benachbarter Perioden, geteilt durch die
       mittlere Periode, mal 100.
    2. `mein_jitter_rap(T)`: Abweichung jeder Periode vom Mittel aus ihr und ihren zwei Nachbarn, gemittelt,
       geteilt durch die mittlere Periode, mal 100.
    3. `mein_shimmer_local(A)`: wie Jitter local, aber mit den Amplituden.
    4. `mein_shimmer_db(A)`: Mittel von $|20 \log_{10}(A_{i+1}/A_i)|$.

    Die Zelle vergleicht die Ergebnisse dann mit den Praat-Grenzwerten.

    **Fragen dazu:** Welche Person liegt über den Grenzen? Bei Person Z ist Jitter local deutlich höher als
    RAP. Was ist bei Z anders als bei X, und warum ist RAP hier das ehrlichere Mass? (Tipp: Plotte
    `uebung["Z"][0]`.)
    """)
    return


@app.cell
def _(np):
    def _reihe(f0_start, f0_ende, jit, shim, n=200, seed=0, melodie=0.0):
        _rng = np.random.default_rng(seed)
        _i = np.arange(n)
        _f0 = f0_start + (f0_ende - f0_start) * _i / n + melodie * np.sin(2 * np.pi * _i / n * 1.5)
        _T = 1000 / _f0 * (1 + jit / 100 * _rng.standard_normal(n))
        _A = 1 + shim / 100 * _rng.standard_normal(n)
        return _T, _A

    uebung = {
        "X": _reihe(120, 120, 0.4, 2.0, seed=11),
        "Y": _reihe(115, 115, 1.6, 6.0, seed=12),
        "Z": _reihe(140, 100, 0.4, 2.0, seed=13, melodie=40),
    }
    return (uebung,)


@app.cell
def _(mo, np, uebung):
    # DEINE LÖSUNG
    def mein_jitter_local(T):
        return None  # hier ausfüllen

    def mein_jitter_rap(T):
        return None  # hier ausfüllen

    def mein_shimmer_local(A):
        return None  # hier ausfüllen

    def mein_shimmer_db(A):
        return None  # hier ausfüllen

    _zeilen = []
    for _name, (_T, _A) in uebung.items():
        _w = [mein_jitter_local(_T), mein_jitter_rap(_T), mein_shimmer_local(_A), mein_shimmer_db(_A)]
        if any(v is None for v in _w):
            _zeilen = None
            break
        _grenz = [1.04, 0.68, 3.81, 0.35]
        _txt = [f"{v:.2f}" + (" (über Grenze)" if v > g else "") for v, g in zip(_w, _grenz)]
        _zeilen.append(f"| {_name} | " + " | ".join(_txt) + f" | {1000 / np.mean(_T):.0f} Hz |")
    if _zeilen is None:
        _out = mo.md("*Noch nicht ausgefüllt.*")
    else:
        _out = mo.md("| Person | Jitter local % | RAP % | Shimmer local % | Shimmer dB | mittlere F0 |\n"
                     "|---|---|---|---|---|---|\n" + "\n".join(_zeilen))
    _out
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion({
        "Lösung anzeigen": mo.md(r"""
```python
def mein_jitter_local(T):
    return np.mean(np.abs(np.diff(T))) / np.mean(T) * 100

def mein_jitter_rap(T):
    glatt = (T[:-2] + T[1:-1] + T[2:]) / 3
    return np.mean(np.abs(T[1:-1] - glatt)) / np.mean(T) * 100

def mein_shimmer_local(A):
    return np.mean(np.abs(np.diff(A))) / np.mean(A) * 100

def mein_shimmer_db(A):
    return np.mean(np.abs(20 * np.log10(A[1:] / A[:-1])))
```

Ungefähre Ergebnisse:

| Person | Jitter local | RAP | Shimmer local | Shimmer dB |
|---|---|---|---|---|
| X | etwa 0,42 | etwa 0,24 | etwa 2,3 | etwa 0,20 |
| Y | etwa 1,60 | etwa 0,90 | etwa 6,9 | etwa 0,61 |
| Z | etwa 1,13 | etwa 0,27 | etwa 2,4 | etwa 0,21 |

**Person Y** liegt bei allen vier Massen über den Grenzen: unregelmässige Schwingung in Zeit und
Amplitude. **Person X** ist unauffällig.

**Person Z** hat dieselbe Regelmässigkeit wie X (gleiche Zufallsstreuung), aber eine starke
**Satzmelodie**: F0 gleitet von 140 auf 100 Hz und schwingt dabei auf und ab. Jitter local zählt diese
gewollte, langsame Änderung mit und landet sogar knapp über der Grenze, obwohl die Schwingung so
regelmässig ist wie bei X. RAP vergleicht jede Periode mit dem Mittel
ihrer Nachbarn, in dem die langsame Änderung schon enthalten ist, und bleibt deshalb so klein wie bei X.
Lehre: Bei nicht ganz stabilen Aufnahmen sind RAP und PPQ5 die ehrlicheren Masse, und noch besser ist
eine wirklich stabile Phonation.
""")
    })
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 14. Verständnisfragen

    Beantworte jede Frage **in eigenen Worten** und kopiere die Antworten danach in den Chat.

    **Frage 1.** Erkläre einem Kollegen ohne Technikhintergrund mit einer **eigenen** Analogie (nicht das
    Klatschen), was Jitter, Shimmer und HNR messen. Mache dabei klar, worin sich die drei unterscheiden und
    warum alle drei davon abhängen, dass man vorher die einzelnen Perioden richtig gefunden hat.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_1 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_1, mo.accordion({"Hinweis": mo.md(
        "Denk an etwas Regelmässiges im Alltag, das einen Takt und eine Stärke hat und bei dem es Störgeräusche "
        "geben kann (ein Herzschlag? ein tropfender Wasserhahn? ein Ruderteam?). Welche Eigenschaft gehört "
        "zur Zeit, welche zur Stärke, welche zum Störanteil? Und was passiert mit allen drei, wenn man einen "
        "Schlag übersieht?"
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Frage 2.** Eine Studie misst Jitter und Shimmer aus **Telefonaufnahmen** (8 kHz, komprimiert), in
    denen Patientinnen und Patienten mit Parkinson einen **Satz vorlesen**, und vergleicht sie mit gesunden
    Personen, die im ruhigen Labor ein a halten. Die Patientengruppe hat deutlich höhere Werte. Was würde
    passieren, wenn man beide Gruppen gleich aufnehmen würde? Nenne mindestens drei Gründe, warum der
    gefundene Unterschied **nicht** (nur) von den Stimmlippen kommen muss, und erkläre jeweils den
    Mechanismus.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_2 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_2, mo.accordion({"Hinweis": mo.md(
        "Geh die Kette durch: Sprechaufgabe (Satz oder Vokal?), Abtastrate (Demo B), Kompression und "
        "Mikrofon, Raumrauschen (Demo D), Lautstärke (Brockmann et al.). Was davon unterscheidet sich zwischen "
        "den Gruppen, obwohl es nichts mit der Krankheit zu tun hat?"
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Frage 3.** Warum kann eine Stimme eine **niedrige HNR und einen hohen Shimmer** haben, obwohl die
    Stimmlippen ganz regelmässig schwingen? Und was ist beim **Flüstern** mit Jitter, Shimmer und HNR:
    Warum ist dort \"nicht messbar\" die richtige Antwort, selbst wenn ein Programm Zahlen ausgibt? Begründe
    beides mit dem Quelle-Filter-Modell: Woher kommt das Rauschen, und was macht der Filter damit?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_3 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_3, mo.accordion({"Hinweis": mo.md(
        "Wie viele Quellen gibt es im Quelle-Filter-Modell, und welche sind bei behauchter Stimme und beim "
        "Flüstern aktiv? Was braucht man, damit es überhaupt eine Periode gibt? Probiere Demo A mit nur Hauch "
        "und Demo D mit 'geflüstert'."
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Literatur

    - Baker, C. P., Brockmann-Bauser, M., Purdy, S. C., & Rakena, T. O. (2023). High and wide: An in silico investigation of frequency, intensity, and vibrato effects on widely applied acoustic voice perturbation and noise measures. *Journal of Voice* (online 2023; Heft 2026, *40*(2), 262 bis 277). doi:10.1016/j.jvoice.2023.10.007
    - Boersma, P. (1993). Accurate short-term analysis of the fundamental frequency and the harmonics-to-noise ratio of a sampled sound. *Proceedings of the Institute of Phonetic Sciences, University of Amsterdam, 17*, 97 bis 110.
    - Boersma, P., & Weenink, D. (2024). *Praat: doing phonetics by computer* (Computerprogramm und Handbuch, Abschnitte Voice und Harmonicity). www.praat.org
    - Brockmann, M., Storck, C., Carding, P. N., & Drinnan, M. J. (2008). Voice loudness and gender effects on jitter and shimmer in healthy adults. *Journal of Speech, Language, and Hearing Research, 51*(5), 1152 bis 1160. doi:10.1044/1092-4388(2008/06-0208)
    - Brockmann-Bauser, M., Bohlender, J. E., & Mehta, D. D. (2018). Acoustic perturbation measures improve with increasing vocal intensity in individuals with and without voice disorders. *Journal of Voice, 32*(2), 162 bis 168. doi:10.1016/j.jvoice.2017.04.008
    - Deliyski, D. D., Shaw, H. S., & Evans, M. K. (2005). Adverse effects of environmental noise on acoustic voice quality measurements. *Journal of Voice, 19*(1), 15 bis 28. doi:10.1016/j.jvoice.2004.07.003
    - Eyben, F., Scherer, K. R., Schuller, B. W., et al. (2016). The Geneva Minimalistic Acoustic Parameter Set (GeMAPS) for voice research and affective computing. *IEEE Transactions on Affective Computing, 7*(2), 190 bis 202.
    - Jadoul, Y., Thompson, B., & de Boer, B. (2018). Introducing Parselmouth: A Python interface to Praat. *Journal of Phonetics, 71*, 1 bis 15. doi:10.1016/j.wocn.2018.07.001
    - Jannetts, S., Schaeffler, F., Beck, J., & Cowen, S. (2019). Assessing voice health using smartphones: bias and random error of acoustic voice parameters captured by different smartphone types. *International Journal of Language and Communication Disorders, 54*(2), 292 bis 305. doi:10.1111/1460-6984.12457
    - Lieberman, P. (1963). Some acoustic measures of the fundamental periodicity of normal and pathologic larynges. *Journal of the Acoustical Society of America, 35*(3), 344 bis 353.
    - Little, M. A., McSharry, P. E., Hunter, E. J., Spielman, J., & Ramig, L. O. (2009). Suitability of dysphonia measurements for telemonitoring of Parkinson's disease. *IEEE Transactions on Biomedical Engineering, 56*(4), 1015 bis 1022.
    - Maryn, Y., Roy, N., De Bodt, M., Van Cauwenberge, P., & Corthals, P. (2009). Acoustic measurement of overall voice quality: A meta-analysis. *Journal of the Acoustical Society of America, 126*(5), 2619 bis 2634. doi:10.1121/1.3224706
    - Patel, R. R., Awan, S. N., Barkmeier-Kraemer, J., et al. (2018). Recommended protocols for instrumental assessment of voice: American Speech-Language-Hearing Association expert panel to develop a protocol for instrumental assessment of vocal function. *American Journal of Speech-Language Pathology, 27*(3), 887 bis 905.
    - Peterson, G. E., & Barney, H. L. (1952). Control methods used in a study of the vowels. *Journal of the Acoustical Society of America, 24*(2), 175 bis 184.
    - Rusz, J., Cmejla, R., Ruzickova, H., & Ruzicka, E. (2011). Quantitative acoustic measurements for characterization of speech and voice disorders in early untreated Parkinson's disease. *Journal of the Acoustical Society of America, 129*(1), 350 bis 367.
    - Sprecher, A., Olszewski, A., Jiang, J. J., & Zhang, Y. (2010). Updating signal typing in voice: Addition of type 4 signals. *Journal of the Acoustical Society of America, 127*(6), 3710 bis 3716. doi:10.1121/1.3397477
    - Teixeira, J. P., Oliveira, C., & Lopes, C. (2013). Vocal acoustic analysis: Jitter, shimmer and HNR parameters. *Procedia Technology, 9*, 1112 bis 1122. doi:10.1016/j.protcy.2013.12.124
    - Titze, I. R. (1995). *Workshop on Acoustic Voice Analysis: Summary Statement.* Iowa City: National Center for Voice and Speech.
    - Tsanas, A., Little, M. A., McSharry, P. E., Spielman, J., & Ramig, L. O. (2012). Novel speech signal processing algorithms for high-accuracy classification of Parkinson's disease. *IEEE Transactions on Biomedical Engineering, 59*(5), 1264 bis 1271. doi:10.1109/TBME.2012.2183367
    - Yumoto, E., Gould, W. J., & Baer, T. (1982). Harmonics-to-noise ratio as an index of the degree of hoarseness. *Journal of the Acoustical Society of America, 71*(6), 1544 bis 1549. doi:10.1121/1.387808
    """)
    return


if __name__ == "__main__":
    app.run()
