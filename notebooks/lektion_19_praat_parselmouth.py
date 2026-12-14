# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "numpy",
#     "scipy",
#     "matplotlib",
#     "pandas",
#     "praat-parselmouth",
#     "opensmile",
# ]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import io
    import mimetypes
    from functools import lru_cache

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import opensmile
    import pandas as pd
    import parselmouth
    from parselmouth.praat import call
    from scipy.io import wavfile
    from scipy.signal import lfilter

    # Chrome kennt den WAV-Namen von Python 3.14 nicht. Ohne diese Zeile bleiben die Töne stumm.
    mimetypes.add_type("audio/wav", ".wav")

    return call, io, lfilter, lru_cache, mo, np, opensmile, parselmouth, pd, plt, wavfile


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lektion 19: Praxis: Praat und parselmouth

    *Modul 3: Sprachmerkmale*

    **Rückblick:** In Lektion 18 haben wir mit eGeMAPS ein Standardset kennengelernt, das F0, Jitter, Shimmer,
    HNR, Formanten und vieles mehr mit **festen** Einstellungen berechnet. Wir haben gesehen, dass ein Standard
    die Rechnung vergleichbar macht, aber auch seine Fehler festschreibt (Suchbereich 55 bis 1000 Hz, Nullen
    statt \"nicht messbar\", Zufallszahlen beim Flüstern). Heute messen wir **dieselben Grössen** mit einem
    zweiten Werkzeug, **Praat**, und steuern es aus Python mit **parselmouth**. Diesmal stellst **du** die
    Parameter ein, und wir prüfen, ob zwei Werkzeuge auf demselben Signal dieselben Zahlen liefern.

    ## Lernziele

    Nach dieser Lektion kannst du

    1. erklären, was Praat ist, wie es mit **Objekten** arbeitet (Sound, Pitch, PointProcess, Formant,
       Harmonicity, Intensity) und wie parselmouth diese Objekte nach Python bringt (Boersma, 2001;
       Jadoul, Thompson & de Boer, 2018),
    2. einen Praat-Befehl mit `parselmouth.praat.call` aufrufen und **jeden Parameter** in Worten erklären,
    3. **pitch floor** und **pitch ceiling** passend zur Stimme wählen und begründen, welcher Fehler bei zu
       hohem floor (Rahmen fallen weg) und bei zu tiefem ceiling (Oktavsprung nach unten) entsteht,
    4. die Praat-Standardwerte für Jitter und Shimmer (0,0001 s / 0,02 s / 1,3 / 1,6) und für Formanten
       (5 Formanten bis 5000 Hz bei Männern, 5500 Hz bei Frauen) erklären und anwenden,
    5. begründen, warum Praat und eGeMAPS auf **demselben** Signal teilweise sehr verschiedene Zahlen
       liefern, und daraus ableiten, was man in einer Studie **berichten** muss,
    6. eine eigene kleine Analyse-Pipeline mit **Plausibilitätsprüfung** schreiben (stimmhafter Anteil,
       NaN statt Zahl, Version und Parameter mitspeichern).
    """)
    return


@app.cell
def _(call, io, lfilter, lru_cache, np, opensmile, parselmouth, wavfile):
    SR = 16000
    # F1 bis F3 für einen Männer-Vokaltrakt (Peterson & Barney, 1952, gerundet), dazu feste F4 und F5
    VOKALE = {
        "a": (730, 1090, 2440),
        "e": (530, 1840, 2480),
        "i": (270, 2290, 3010),
        "o": (570, 840, 2410),
        "u": (300, 870, 2240),
    }
    BANDBREITEN = (80, 100, 140, 200, 250)
    PRAAT_VERSION = parselmouth.PRAAT_VERSION
    SMILE_F = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                              feature_level=opensmile.FeatureLevel.Functionals)


    def als_wav(x, sr=SR):
        puffer = io.BytesIO()
        x = x / max(np.max(np.abs(x)), 1e-9) * 0.8
        wavfile.write(puffer, sr, (x * 32767).astype(np.int16))
        return puffer.getvalue()


    def resonanz(x, fm, bw, sr=SR):
        """Eine Formant-Resonanz als Filter zweiter Ordnung (Lektion 10 und 14)."""
        r = np.exp(-np.pi * bw / sr)
        th = 2 * np.pi * fm / sr
        return lfilter([1 - r], [1, -2 * r * np.cos(th), r * r], x)


    def pulszug(n, f0_kurve, jitter, shimmer, rng):
        """Stimmlippen-Pulse im Abstand 1/F0 mit zufälliger Störung von Periode (Jitter) und Höhe (Shimmer).
        Jeder Puls wird auf zwei Nachbar-Abtastwerte verteilt, damit keine Rundung auf ganze Samples künstlichen
        Jitter erzeugt (Lektion 3 und 15)."""
        q = np.zeros(n + 2)
        t = 0.0
        while t < n - 1:
            i = int(t)
            a = 1.0 + shimmer * rng.standard_normal()
            frac = t - i
            q[i] += a * (1 - frac)
            q[i + 1] += a * frac
            t += SR / f0_kurve[min(i, n - 1)] * (1 + jitter * rng.standard_normal())
        return q[:n]


    def filtern(quelle, vokal, skal=1.0, bw_faktor=1.0):
        """Filter des Quelle-Filter-Modells (Lektion 2): fünf Resonanzen. skal = 1,17 ergibt einen
        kürzeren (Frauen-)Vokaltrakt mit etwa 17 Prozent höheren Formanten."""
        x = quelle
        for fm, bw in zip(list(VOKALE[vokal]) + [3400, 4400], BANDBREITEN):
            x = resonanz(x, fm * skal, bw * bw_faktor)
        return x


    @lru_cache(maxsize=128)
    def vokal(v="a", f0=120.0, dauer=2.0, jitter=0.0, shimmer=0.0, hauch=0.01, gefluestert=False, skal=1.0,
              vibrato=0.0, bw_faktor=1.0, seed=0):
        """Ausgehaltener Vokal. Bei gefluestert=True ist die Quelle Rauschen statt Pulsen (Lektion 2 und 5).
        bw_faktor verbreitert alle Formant-Bandbreiten (offene Stimmritze dämpft stärker)."""
        rng = np.random.default_rng(seed)
        n = int(dauer * SR)
        t = np.arange(n) / SR
        f0k = f0 * (1 + vibrato * np.sin(2 * np.pi * 5 * t))
        if gefluestert:
            q = rng.standard_normal(n) * 0.3
        else:
            q = lfilter([1], [1, -0.95], pulszug(n, f0k, jitter, shimmer, rng)) + hauch * rng.standard_normal(n)
        x = filtern(q, v, skal, bw_faktor)
        huelle = np.minimum(1, np.minimum(t / 0.05, (dauer - t) / 0.05))
        x = x * huelle
        return x / np.max(np.abs(x)) * 0.5


    @lru_cache(maxsize=32)
    def melodie(f0_basis=110.0, umfang=4.0, knarr=False, skal=1.0, seed=0):
        """Kurze Vokalfolge mit Satzmelodie (Akzente), Deklination um 3 Halbtöne und zwei Pausen.
        knarr=True: die letzten zwei Silben in Knarrstimme auf halber Grundfrequenz.
        Gibt Signal und wahre F0-Kurve (NaN in Pausen) zurück."""
        rng = np.random.default_rng(seed)
        teile = [np.zeros(int(0.3 * SR))]
        f0w = [np.full(int(0.3 * SR), np.nan)]
        plan = list("aeiouaeoia")
        for k, v in enumerate(plan):
            n = int(0.22 * SR)
            tv = np.arange(n) / SR
            akzent = rng.uniform(0.2, 1.0)
            f0 = f0_basis * 2 ** ((-3 * k / len(plan) + umfang * akzent * np.sin(np.pi * tv / tv[-1])) / 12)
            if knarr and k >= len(plan) - 2:
                f0 = np.full(n, f0_basis * 0.5)
            q = lfilter([1], [1, -0.95], pulszug(n, f0, 0.003, 0.03, rng)) + 0.01 * rng.standard_normal(n)
            x = filtern(q, v, skal)
            x = x / np.max(np.abs(x)) * np.sin(np.pi * tv / tv[-1]) ** 0.5 * rng.uniform(0.6, 1.0)
            teile.append(x)
            f0w.append(f0)
            luecke = 0.35 if k in (3, 6) else 0.04
            teile.append(np.zeros(int(luecke * SR)))
            f0w.append(np.full(int(luecke * SR), np.nan))
        teile.append(np.zeros(int(0.3 * SR)))
        f0w.append(np.full(int(0.3 * SR), np.nan))
        x = np.concatenate(teile)
        return x / np.max(np.abs(x)) * 0.5, np.concatenate(f0w)


    def sound(x):
        """numpy-Array in ein Praat-Sound-Objekt verwandeln."""
        return parselmouth.Sound(np.asarray(x, dtype=float), sampling_frequency=SR)


    def pitch_cc(s, floor=75.0, ceiling=600.0, voicing=0.45, octave_jump=0.35):
        """Praat: To Pitch (cc) mit allen Parametern in der Reihenfolge des Praat-Dialogs."""
        return call(s, "To Pitch (cc)", 0.0, floor, 15, "no", 0.03, voicing, 0.01, octave_jump, 0.14, ceiling)


    def pitch_ac(s, floor=75.0, ceiling=600.0, voicing=0.45, octave_jump=0.35):
        """Praat: To Pitch (ac), gleiche Parameter."""
        return call(s, "To Pitch (ac)", 0.0, floor, 15, "no", 0.03, voicing, 0.01, octave_jump, 0.14, ceiling)


    def stimmqualitaet(s, floor=75.0, ceiling=600.0, max_periodenfaktor=1.3):
        """Jitter, Shimmer und HNR wie im Praat Voice Report (Standardwerte)."""
        pp = call(s, "To PointProcess (periodic, cc)", floor, ceiling)
        erg = dict(
            pulse=call(pp, "Get number of points"),
            jitter_local=call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, max_periodenfaktor),
            jitter_rap=call(pp, "Get jitter (rap)", 0, 0, 0.0001, 0.02, max_periodenfaktor),
            jitter_ppq5=call(pp, "Get jitter (ppq5)", 0, 0, 0.0001, 0.02, max_periodenfaktor),
            shimmer_local=call([s, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, max_periodenfaktor, 1.6),
            shimmer_db=call([s, pp], "Get shimmer (local_dB)", 0, 0, 0.0001, 0.02, max_periodenfaktor, 1.6),
            shimmer_apq3=call([s, pp], "Get shimmer (apq3)", 0, 0, 0.0001, 0.02, max_periodenfaktor, 1.6),
        )
        harm = call(s, "To Harmonicity (cc)", 0.01, floor, 0.1, 1.0)
        erg["hnr"] = call(harm, "Get mean", 0, 0)
        return erg


    def formanten(s, max_formant=5000.0, anzahl=5):
        """Praat: To Formant (burg): Zeitschritt automatisch, Fenster 25 ms, Pre-Emphasis ab 50 Hz."""
        fo = call(s, "To Formant (burg)", 0.0, anzahl, max_formant, 0.025, 50)
        return [call(fo, "Get mean", k, 0, 0, "hertz") for k in (1, 2, 3)]


    def stimmhaft_anteil(pitch):
        return call(pitch, "Count voiced frames") / call(pitch, "Get number of frames")


    @lru_cache(maxsize=64)
    def _egemaps(schluessel):
        x = np.frombuffer(schluessel, dtype=np.float32)
        return SMILE_F.process_signal(x, SR).iloc[0]


    def egemaps(x):
        """Die 88 eGeMAPS-Funktionale aus Lektion 18 (pandas Series)."""
        return _egemaps(np.asarray(x, dtype=np.float32).tobytes()).copy()
    return (
        PRAAT_VERSION,
        SR,
        VOKALE,
        als_wav,
        egemaps,
        formanten,
        melodie,
        pitch_ac,
        pitch_cc,
        sound,
        stimmhaft_anteil,
        stimmqualitaet,
        vokal,
    )


@app.cell(hide_code=True)
def _(PRAAT_VERSION, mo, parselmouth):
    mo.md(rf"""
    ## 1. Was ist Praat, was ist parselmouth?

    **Praat** (niederländisch für \"sprechen\") ist ein freies Programm von Paul Boersma und David Weenink
    (Universität Amsterdam), das seit den 1990er-Jahren weiterentwickelt wird (Boersma, 2001; Boersma &
    Weenink, laufend). Es ist in der Phonetik und in der klinischen Stimmdiagnostik das am weitesten
    verbreitete Analysewerkzeug. Viele Algorithmen, die wir kennengelernt haben, stammen direkt aus Praat:
    die F0-Messung mit normierter Autokorrelation und Fensterkorrektur (Boersma, 1993; Lektion 13 und 15),
    die Burg-Methode für Formanten (Lektion 14), der Voice Report mit Jitter, Shimmer und HNR (Lektion 15),
    die CPPS (Lektion 12; Maryn & Weenink, 2015).

    **parselmouth** ist eine Python-Bibliothek, die den **Original-C++-Code** von Praat in Python verfügbar
    macht (Jadoul, Thompson & de Boer, 2018). Wichtig: parselmouth rechnet nichts nach, es **ist** Praat.
    Jede parselmouth-Version enthält eine bestimmte Praat-Version und liefert genau dieselben Zahlen wie diese
    (Jadoul, de Boer & Ravignani, 2023). In diesem Notebook läuft parselmouth {parselmouth.__version__} mit
    **Praat {PRAAT_VERSION}**. Genau diese beiden Versionsnummern gehören in jede Methodenbeschreibung.

    > **Alltagsbeispiel: die Küche mit Rezeptbuch.** Praat ist eine gut ausgestattete Küche. Jede **Zutat** und
    > jedes Zwischenprodukt ist ein **Objekt**: das rohe Gemüse (Sound), die geschnittenen Stücke (Pitch), die
    > Sauce (PointProcess). Jeder **Befehl** ist ein Arbeitsschritt, der aus einem Objekt ein neues macht:
    > \"To Pitch (cc)\" macht aus einem Sound ein Pitch-Objekt. Ein **Praat-Skript** ist das Rezeptbuch: Wer
    > es befolgt, bekommt dasselbe Gericht. **parselmouth** ist eine Fernbedienung, mit der du dieselbe Küche
    > aus Python bedienst. Du kochst also nicht anders, du gibst die Anweisungen nur in einer anderen Sprache.
    > Und wie beim Kochen gilt: Wer die Mengenangaben (Parameter) weglässt, bekommt ein anderes Gericht.

    ### Die Objektkette

    | Objekt | entsteht aus | Befehl (Praat-Menüname) | enthält | Lektion |
    |---|---|---|---|---|
    | **Sound** | Datei oder Array | `parselmouth.Sound(...)` | Abtastwerte | 3, 4 |
    | **Pitch** | Sound | `To Pitch (ac)` / `To Pitch (cc)` | F0 pro Rahmen, mehrere Kandidaten | 13 |
    | **PointProcess** | Sound (+ Pitch) | `To PointProcess (periodic, cc)` | Zeitpunkte der einzelnen Stimmlippenpulse | 15 |
    | **Harmonicity** | Sound | `To Harmonicity (cc)` | HNR pro Rahmen in dB | 15 |
    | **Formant** | Sound | `To Formant (burg)` | F1, F2, ... und Bandbreiten pro Rahmen | 14 |
    | **Intensity** | Sound | `To Intensity` | Pegel pro Rahmen in dB | 4, 6 |

    Aus einem Objekt holt man Zahlen mit \"Get\"-Befehlen: `Get mean`, `Get jitter (local)`,
    `Get shimmer (local_dB)` und so weiter.

    ### Zwei Arten, Praat aus Python zu bedienen

    **(a) Methoden** auf Objekten, bequem, aber nicht für jeden Befehl vorhanden:

    ```python
    s = parselmouth.Sound("aufnahme.wav")
    pitch = s.to_pitch_cc(pitch_floor=75, pitch_ceiling=600)
    f0 = pitch.selected_array["frequency"]       # 0 bedeutet: stimmlos
    ```

    **(b) `call`** mit dem **exakten Praat-Menünamen** und **allen Parametern in der Reihenfolge des
    Praat-Dialogfensters**. Damit erreichst du jeden Befehl, und der Code liest sich wie ein Praat-Skript:

    ```python
    from parselmouth.praat import call
    pp = call(s, "To PointProcess (periodic, cc)", 75, 600)
    jitter = call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
    shimmer = call([s, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)   # braucht zwei Objekte
    ```

    Die Zahlen in `call` haben **keine Namen**. Das ist die häufigste Fehlerquelle: eine vertauschte Zahl
    ergibt keine Fehlermeldung, sondern ein anderes Ergebnis. Darum erklären wir unten jede Zahl.

    **Praat-Eigenheit, die du kennen musst:** Kann Praat etwas nicht messen, gibt es **\"undefined\"** aus,
    in Python `nan`. Das ist genau das Verhalten, das wir seit Lektion 13 fordern (\"nicht messbar\" ist
    nicht \"null\"), und ein wichtiger Unterschied zu eGeMAPS, das in diesem Fall 0 ausgibt (Lektion 18).
    Ausnahme: Im Pitch-Objekt selbst steht für stimmlose Rahmen eine 0 in `selected_array`, die du vor jeder
    Statistik selbst entfernen musst.

    ### Demo A: Eine Aufnahme, fünf Praat-Objekte

    Eine kurze Vokalfolge mit Satzmelodie. Wähle Stimme und schau, was jedes Objekt enthält.
    """)
    return


@app.cell
def _(mo):
    stimme_a = mo.ui.dropdown(["Mann (110 Hz)", "Frau (220 Hz)", "Mann mit Knarrstimme am Ende"],
                              value="Mann (110 Hz)", label="Stimme")
    stimme_a
    return (stimme_a,)


@app.cell
def _(SR, als_wav, call, melodie, mo, np, plt, sound, stimme_a, stimmqualitaet):
    _p = {"Mann (110 Hz)": dict(f0_basis=110.0), "Frau (220 Hz)": dict(f0_basis=220.0, skal=1.17),
          "Mann mit Knarrstimme am Ende": dict(f0_basis=110.0, knarr=True)}[stimme_a.value]
    _x, _f0_wahr = melodie(**_p)
    _s = sound(_x)
    _floor, _ceiling = (75, 300) if "Mann" in stimme_a.value else (100, 500)
    _pitch = call(_s, "To Pitch (cc)", 0.0, _floor, 15, "no", 0.03, 0.45, 0.01, 0.35, 0.14, _ceiling)
    _int = call(_s, "To Intensity", 100, 0.0, "yes")
    _fo = call(_s, "To Formant (burg)", 0.0, 5, 5000 if "Mann" in stimme_a.value else 5500, 0.025, 50)
    _harm = call(_s, "To Harmonicity (cc)", 0.01, _floor, 0.1, 1.0)
    _pp = call(_s, "To PointProcess (periodic, cc)", _floor, _ceiling)
    _pulse = np.array([call(_pp, "Get time from index", i + 1) for i in range(call(_pp, "Get number of points"))])

    _t = np.arange(len(_x)) / SR
    _fig, _ax = plt.subplots(4, 1, figsize=(11, 8.5), sharex=True)
    _ax[0].plot(_t, _x, color="gray", lw=0.5)
    _ax[0].vlines(_pulse, 0.45, 0.55, color="tab:red", lw=0.5)
    _ax[0].set_ylabel("Sound\n(rot: PointProcess)")
    _sg = _s.to_spectrogram(window_length=0.005, maximum_frequency=5000)
    _ax[1].pcolormesh(_sg.xs(), _sg.ys(), 10 * np.log10(np.maximum(_sg.values, 1e-12)), cmap="Greys",
                      vmin=10 * np.log10(_sg.values.max()) - 60, shading="auto")
    _ft = _fo.xs()
    for _k, _c in zip((1, 2, 3), ("tab:red", "tab:orange", "tab:green")):
        _w = np.array([call(_fo, "Get value at time", _k, _tt, "hertz", "linear") for _tt in _ft])
        _ax[1].plot(_ft, _w, ".", ms=2, color=_c, label=f"F{_k}")
    _ax[1].set_ylabel("Formant (Hz)\nauf Spektrogramm")
    _ax[1].legend(fontsize=7, loc="upper right")
    _pf = _pitch.selected_array["frequency"].copy()
    _pf[_pf == 0] = np.nan
    _ax[2].plot(_t, _f0_wahr, color="k", lw=3, alpha=0.25, label="wahre F0")
    _ax[2].plot(_pitch.xs(), _pf, ".", ms=3, color="tab:blue", label=f"Pitch (cc), {_floor} bis {_ceiling} Hz")
    _ax[2].set_ylabel("Pitch (Hz)")
    _ax[2].legend(fontsize=7, loc="upper right")
    _hv = _harm.values[0].copy()
    _hv[_hv < -100] = np.nan
    _ax[3].plot(_int.xs(), _int.values[0], color="tab:purple", label="Intensity (dB)")
    _ax3b = _ax[3].twinx()
    _ax3b.plot(_harm.xs(), _hv, color="tab:green", lw=1, label="Harmonicity (dB)")
    _ax[3].set_ylabel("Intensity (dB)")
    _ax3b.set_ylabel("HNR (dB)")
    _ax[3].set_xlabel("Zeit (s)")
    plt.tight_layout()
    _q = stimmqualitaet(_s, _floor, _ceiling)
    mo.vstack([
        _fig,
        mo.md(f"**Ein paar Get-Befehle:** mittlere F0 `Get mean` = "
              f"{call(_pitch, 'Get mean', 0, 0, 'Hertz'):.1f} Hz; 5. bis 95. Quantil "
              f"{call(_pitch, 'Get quantile', 0, 0, 0.05, 'Hertz'):.0f} bis "
              f"{call(_pitch, 'Get quantile', 0, 0, 0.95, 'Hertz'):.0f} Hz; {_q['pulse']} Pulse; "
              f"Jitter local {_q['jitter_local'] * 100:.2f} Prozent; HNR (Mittel über stimmhafte Rahmen) "
              f"{_q['hnr']:.1f} dB."),
        mo.audio(als_wav(_x)),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Was du sehen solltest:**

    - Die **roten Striche** im Sound sind das PointProcess: ein Zeitpunkt pro Stimmlippenpuls. Alles, was
      mit Perioden zu tun hat (Jitter, Shimmer), wird aus diesen Zeitpunkten berechnet, nicht aus der
      Pitch-Kurve.
    - Die **Formantpunkte** folgen den dunklen Bändern im Spektrogramm (Lektion 9 und 14). In Pausen erfindet
      Burg trotzdem Werte: Formant-Objekte haben keine eigene Stimmhaftigkeitsentscheidung. Mittelwerte von
      Formanten sollte man darum nur über stimmhafte Abschnitte bilden.
    - Die **Pitch-Kurve** (blau) liegt auf der wahren F0 (grau). Bei der **Knarrstimme** am Ende (55 Hz)
      fehlen Punkte: Der floor von 75 Hz schliesst sie aus. Darum geht es im nächsten Abschnitt.
    - **Jitter local** ist hier etwa 0,7 (Frau) bis 1 Prozent (Mann), obwohl die Quelle nur 0,3 Prozent
      zufälligen Jitter hat:
      Die Satzmelodie bläht Jitter local auf, genau wie in Lektion 15 und 18. Jitter misst man deshalb an
      **ausgehaltenen Vokalen**.

    ## 2. Pitch in Praat: jede Zahl erklärt

    Der Befehl `To Pitch (cc)` (und genauso `To Pitch (ac)`) hat in Praat 6.1 zehn Parameter. So sieht der
    Aufruf aus, darunter in Worten:

    ```python
    call(s, "To Pitch (cc)", 0.0, 75, 15, "no", 0.03, 0.45, 0.01, 0.35, 0.14, 600)
    ```

    | Nr | Parameter | Standard | in Worten |
    |---|---|---|---|
    | 1 | time step | 0 (= automatisch) | Abstand der Rahmen; 0 heisst 0,75 geteilt durch floor, bei 75 Hz also 10 ms |
    | 2 | **pitch floor** | 75 Hz | tiefste F0, die gesucht wird; bestimmt auch die **Fensterlänge** |
    | 3 | max. number of candidates | 15 | wie viele F0-Kandidaten pro Rahmen aufbewahrt werden |
    | 4 | very accurate | no | \"yes\" nimmt ein längeres, genaueres Fenster, rechnet langsamer |
    | 5 | silence threshold | 0,03 | Rahmen leiser als 3 Prozent der lautesten Stelle gelten als Stille |
    | 6 | **voicing threshold** | 0,45 | wie periodisch ein Rahmen sein muss (0 bis 1), um als stimmhaft zu gelten |
    | 7 | octave cost | 0,01 | kleiner Bonus für höhere Kandidaten, gegen Oktavfehler nach unten |
    | 8 | **octave-jump cost** | 0,35 | Strafe für Sprünge zwischen Nachbarrahmen, glättet den Pfad |
    | 9 | voiced/unvoiced cost | 0,14 | Strafe für Wechsel zwischen stimmhaft und stimmlos |
    | 10 | **pitch ceiling** | 600 Hz | höchste F0, die gesucht wird |

    **ac oder cc?** `ac` ist die normierte Autokorrelation mit Fensterkorrektur (Boersma, 1993), die du aus
    Lektion 13 kennst: Fenster von 3 Perioden des floor. `cc` (Kreuzkorrelation) vergleicht zwei
    aufeinanderfolgende Signalstücke direkt und kommt mit kürzeren Stücken aus. Für **Stimmanalysen**
    (Jitter, Shimmer, HNR) arbeitet Praat mit der cc-Variante, zum Beispiel in
    `To PointProcess (periodic, cc)` und `To Harmonicity (cc)`.

    **Wie Praat aus Kandidaten eine Kurve macht.** Pro Rahmen gibt es bis zu 15 Kandidaten (verschiedene
    Gipfel der Autokorrelation plus \"stimmlos\"). Ein Viterbi-Verfahren sucht den **Pfad durch die Rahmen**,
    der insgesamt am besten ist: starke Kandidaten belohnt, Oktavsprünge und häufige Stimmhaft-Stimmlos-Wechsel
    bestraft. Das ist dieselbe Idee wie beim HMM von pYIN (Lektion 13).

    > **Analogie: Wanderroute mit Höhenprofil.** Für jeden Kilometer gibt es mehrere mögliche Wege (Kandidaten).
    > Du wählst nicht bei jeder Gabelung den kürzesten Weg, sondern die **ganze Route**, die insgesamt am
    > wenigsten anstrengend ist. Ein Sprung über eine Felswand (Oktavsprung) kostet viel, also nimmst du ihn
    > nur, wenn es wirklich nicht anders geht. Ist die Strafe zu hoch, folgst du stur einem falschen Weg;
    > ist sie null, springst du bei jedem kleinen Vorteil hin und her.

    ### pitch floor und pitch ceiling: die wichtigste Einstellung

    Praats Standard 75 bis 600 Hz ist ein Kompromiss für **alle** Stimmen. Verbreitete Faustwerte sind
    **Männer 75 bis 300 Hz**, **Frauen 100 bis 500 Hz** (Kinder höher). Hirst und De Looze (2021) zeigen,
    dass viele Fehler der F0-Messung schlicht durch passend gewählte floor- und ceiling-Werte vermieden werden.
    Eine verbreitete **Zwei-Durchgang-Regel** aus dieser Arbeitsgruppe: erst mit weitem Bereich messen, dann
    floor etwa 0,75 mal erstes Quartil und ceiling etwa 1,5 mal drittes Quartil der ersten Messung setzen und
    neu messen.

    Was passiert bei falschen Werten?

    - **ceiling zu tief** (zum Beispiel 200 Hz bei einer Frau mit 220 Hz): Der richtige Kandidat liegt
      ausserhalb des Suchbereichs, Praat nimmt die doppelte Periode: **Oktavfehler nach unten**, 110 statt
      220 Hz (Lektion 13).
    - **floor zu hoch** (zum Beispiel 120 Hz bei einem Mann mit 100 Hz): Praat findet keinen passenden Kandidaten
      und erklärt die Rahmen für **stimmlos**. Die F0 sieht danach unauffällig aus, es fehlen nur Daten, und
      genau das merkt niemand.
    - **floor zu tief** (zum Beispiel 40 Hz): Das Fenster wird lang (3 Perioden von 40 Hz = 75 ms), schnelle
      Melodiebewegungen werden verwischt, und es gibt mehr Gelegenheit für Oktavfehler nach unten.

    ### Demo B: floor, ceiling und Methode selbst einstellen
    """)
    return


@app.cell
def _(mo):
    stimme_b = mo.ui.dropdown(["Mann (110 Hz)", "Frau (220 Hz)", "Mann mit Knarrstimme am Ende"],
                              value="Frau (220 Hz)", label="Stimme")
    floor_b = mo.ui.slider(30, 200, value=75, step=5, label="pitch floor (Hz)", show_value=True)
    ceiling_b = mo.ui.slider(120, 800, value=200, step=10, label="pitch ceiling (Hz)", show_value=True)
    methode_b = mo.ui.radio(["cc", "ac"], value="cc", label="Methode", inline=True)
    sprung_b = mo.ui.slider(0.0, 1.0, value=0.35, step=0.05, label="octave-jump cost", show_value=True)
    zwei_b = mo.ui.checkbox(value=False, label="Zwei-Durchgang-Regel anwenden (floor und ceiling automatisch)")
    mo.vstack([mo.hstack([stimme_b, methode_b], justify="start"), mo.hstack([floor_b, ceiling_b]), sprung_b, zwei_b])
    return ceiling_b, floor_b, methode_b, sprung_b, stimme_b, zwei_b


@app.cell
def _(SR, ceiling_b, floor_b, melodie, methode_b, mo, np, pitch_ac, pitch_cc, plt, sound, sprung_b,
      stimmhaft_anteil, stimme_b, zwei_b):
    _p = {"Mann (110 Hz)": dict(f0_basis=110.0), "Frau (220 Hz)": dict(f0_basis=220.0, skal=1.17),
          "Mann mit Knarrstimme am Ende": dict(f0_basis=110.0, knarr=True)}[stimme_b.value]
    _x, _wahr = melodie(**_p)
    _s = sound(_x)
    _fn = pitch_cc if methode_b.value == "cc" else pitch_ac
    if zwei_b.value:
        _erst = _fn(_s, 60.0, 700.0).selected_array["frequency"]
        _q1, _q3 = np.percentile(_erst[_erst > 0], [25, 75])
        _fl, _ce = float(round(0.75 * _q1)), float(round(1.5 * _q3))
    else:
        _fl, _ce = float(floor_b.value), float(ceiling_b.value)
    if _ce <= _fl:
        _ausgabe = mo.md("**ceiling muss über floor liegen.**")
    else:
        _pitch = _fn(_s, _fl, _ce, octave_jump=sprung_b.value)
        _f = _pitch.selected_array["frequency"].copy()
        _tt = _pitch.xs()
        _w = np.interp(_tt, np.arange(len(_wahr)) / SR, np.nan_to_num(_wahr, nan=0.0))
        _wahr_sh = _w > 0
        _gem = _f > 0
        _beide = _wahr_sh & _gem
        _grob = np.mean(np.abs(12 * np.log2(_f[_beide] / _w[_beide])) > 1) if _beide.any() else np.nan
        _verpasst = np.mean(~_gem[_wahr_sh])
        _f[_f == 0] = np.nan
        _fig, _ax = plt.subplots(figsize=(11, 3.6))
        _ax.plot(np.arange(len(_wahr)) / SR, _wahr, color="k", lw=4, alpha=0.2, label="wahre F0")
        _ax.plot(_tt, _f, ".", ms=4, color="tab:blue", label=f"Praat {methode_b.value}")
        _ax.axhline(_fl, color="tab:red", ls=":", lw=1, label="floor / ceiling")
        _ax.axhline(_ce, color="tab:red", ls=":", lw=1)
        _ax.set_yscale("log")
        _ax.set_ylim(25, 900)
        _ax.set_xlabel("Zeit (s)")
        _ax.set_ylabel("F0 (Hz, log)")
        _ax.legend(fontsize=8, loc="upper right")
        plt.tight_layout()
        _ausgabe = mo.vstack([_fig, mo.md(
            f"**Suchbereich {_fl:.0f} bis {_ce:.0f} Hz.** Stimmhaft gemessen: "
            f"{stimmhaft_anteil(_pitch) * 100:.0f} Prozent der Rahmen (wahr: {np.mean(_wahr_sh) * 100:.0f} "
            f"Prozent). Wahre stimmhafte Rahmen, die **verpasst** wurden: {_verpasst * 100:.0f} Prozent. "
            f"Grobe Fehler (mehr als 1 Halbton daneben): {_grob * 100:.1f} Prozent. Median gemessen "
            f"{np.nanmedian(_f):.0f} Hz.")])
    _ausgabe
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Probiere aus und beobachte:**

    - **Frau, ceiling 200 Hz:** Fast alle Rahmen liegen eine Oktave zu tief (Median um 110 Hz statt
      220 Hz), oder sie fehlen dort, wo die Melodie steigt. Stell ceiling auf 500: Alles stimmt.
    - **Mann, floor 120 Hz:** Rund 86 Prozent der stimmhaften Rahmen **fehlen**, und die wenigen übrigen
      sitzen oft auf einem falschen Kandidaten (Median um 144 statt 110 Hz). Praat hat nicht \"falsch
      gemessen und gewarnt\", es hat die meisten Rahmen still für stimmlos erklärt. Wer nur die mittlere F0
      anschaut und nie den stimmhaften Anteil, sieht eine plausible, etwas zu hohe Männerstimme. Stell den
      floor auf 100: Nun fehlen vor allem die tiefen Stellen gegen Satzende (Deklination), und der Mittelwert
      ist leicht zu hoch.
    - **Knarrstimme, floor 75:** Die letzten zwei Silben (55 Hz) fehlen. floor 40 findet sie. Die
      Zwei-Durchgang-Regel setzt den floor hier auf etwa 79 Hz und **verliert die Knarrstimme wieder**:
      Eine Regel, die Ausreisser abschneidet, schneidet auch echte, seltene Ereignisse ab.
    - **octave-jump cost 0:** Bei sauberen Signalen ändert sich wenig. Die Strafe hilft vor allem bei
      verrauschten, rauen Stimmen, wo einzelne Rahmen sonst zwischen Oktaven springen.
    - **ac gegen cc:** Auf diesen sauberen Signalen fast gleich. Unterschiede zeigen sich vor allem an
      Rändern stimmhafter Abschnitte.

    **Merke:** floor und ceiling sind keine Nebensache, sondern eine **Annahme über die Person**. In einer
    Studie werden sie pro Geschlecht oder pro Person festgelegt, vorab begründet und berichtet.

    ## 3. Jitter, Shimmer und HNR in Praat

    Der Weg führt über das **PointProcess**: `To PointProcess (periodic, cc)` sucht im Signal die einzelnen
    Stimmlippenpulse (Lektion 15). Aus den Abständen der Pulse werden die Perioden $T_i$, aus den Spitzenwerten
    die Amplituden $A_i$.

    $$\text{Jitter (local)} = \frac{\frac{1}{N-1}\sum_{i=1}^{N-1} |T_{i+1} - T_i|}{\frac{1}{N}\sum_{i=1}^{N} T_i}$$

    **In Worten:** Wie stark ändert sich die Periodendauer im Mittel von einem Puls zum nächsten, im Verhältnis
    zur mittleren Periodendauer? Shimmer local ist dieselbe Rechnung mit den Amplituden $A_i$ statt $T_i$.

    ```python
    call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
    call([s, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
    ```

    | Parameter | Standard | in Worten |
    |---|---|---|
    | time range | 0, 0 | ganze Aufnahme |
    | **shortest period** | 0,0001 s | kürzere Abstände (über 10 000 Hz) werden ignoriert |
    | **longest period** | 0,02 s | längere Abstände (unter 50 Hz) gelten als **Lücke**, nicht als Periode |
    | **maximum period factor** | 1,3 | zwei Nachbarperioden, die sich um mehr als Faktor 1,3 unterscheiden, werden **nicht verglichen** |
    | **maximum amplitude factor** | 1,6 | dasselbe für Amplituden beim Shimmer |

    Diese Grenzen sind sinnvoll, weil ein übersehener Puls sonst wie eine riesige Periode aussähe. Sie haben
    aber eine Nebenwirkung: Bei **sehr unregelmässigen** Stimmen werden genau die auffälligsten Periodenpaare
    aussortiert, und Jitter wird **unterschätzt**. Das zeigt Demo C.

    **HNR** kommt aus `To Harmonicity (cc)` mit den Parametern Zeitschritt 0,01 s, minimum pitch (wie floor),
    silence threshold 0,1 und **periods per window** 1,0. Die Formel kennst du aus Lektion 15:

    $$\text{HNR} = 10 \cdot \log_{10}\frac{r}{1 - r}$$

    **In Worten:** $r$ ist die Höhe des Autokorrelationsgipfels bei der Periode, also der Anteil der Energie,
    der sich Periode für Periode wiederholt. $1 - r$ ist der Rest (Rauschen). Das Verhältnis in dB ist die
    HNR. `Get mean` mittelt nur über stimmhafte Rahmen.

    **Ganz wichtig: Grenzwerte gehören zum Werkzeug.** Die Normgrenzen aus Lektion 15 (zum Beispiel Jitter
    local 1,04 Prozent; Teixeira et al., 2013) stammen aus bestimmten Programmen. Studien, die dieselben
    Stimmen mit Praat und MDVP (Multi-Dimensional Voice Program) gemessen haben, fanden ähnliche F0, aber
    systematisch verschiedene Jitter-, Shimmer- und Rauschwerte, wobei MDVP meist höhere Werte lieferte (Maryn
    et al., 2009; Amir, Wolf & Amir, 2009; Keung et al., 2022). Die Werte korrelieren zwar, sind aber nicht
    austauschbar.

    ### Demo C: Wahrer Jitter gegen gemessenen Jitter
    """)
    return


@app.cell
def _(mo):
    jitter_c = mo.ui.slider(0.0, 0.10, value=0.01, step=0.005, label="wahrer Jitter (SD der Periode, Anteil)",
                            show_value=True)
    shimmer_c = mo.ui.slider(0.0, 0.30, value=0.05, step=0.01, label="wahrer Shimmer (SD der Amplitude, Anteil)",
                             show_value=True)
    hauch_c = mo.ui.slider(0.0, 0.3, value=0.01, step=0.01, label="Hauch (Rauschen in der Quelle)", show_value=True)
    vibrato_c = mo.ui.slider(0.0, 0.06, value=0.0, step=0.01, label="Vibrato 5 Hz (Anteil der F0)", show_value=True)
    faktor_c = mo.ui.slider(1.1, 3.0, value=1.3, step=0.1, label="maximum period factor", show_value=True)
    mo.vstack([mo.hstack([jitter_c, shimmer_c]), mo.hstack([hauch_c, vibrato_c]), faktor_c])
    return faktor_c, hauch_c, jitter_c, shimmer_c, vibrato_c


@app.cell
def _(als_wav, faktor_c, hauch_c, jitter_c, mo, np, pd, shimmer_c, sound, stimmqualitaet, vibrato_c, vokal):
    _x = vokal("a", f0=120.0, jitter=jitter_c.value, shimmer=shimmer_c.value, hauch=hauch_c.value,
               vibrato=vibrato_c.value)
    _q = stimmqualitaet(sound(_x), 75, 300, faktor_c.value)
    # Erwartungswert für Jitter local bei unabhängigen Perioden: E|T2 - T1| = 2/sqrt(pi) * sigma
    _erw = 2 / np.sqrt(np.pi) * jitter_c.value * 100
    _tab = pd.DataFrame({
        "Grösse": ["Pulse gefunden (wahr: etwa 240)", "Jitter local (Prozent)", "Jitter RAP (Prozent)",
                   "Jitter PPQ5 (Prozent)", "Shimmer local (Prozent)", "Shimmer local (dB)",
                   "Shimmer APQ3 (Prozent)", "HNR (dB)"],
        "Praat": [_q["pulse"], _q["jitter_local"] * 100, _q["jitter_rap"] * 100, _q["jitter_ppq5"] * 100,
                  _q["shimmer_local"] * 100, _q["shimmer_db"], _q["shimmer_apq3"] * 100, _q["hnr"]],
    })
    _tab["Praat"] = _tab["Praat"].astype(float).round(2)
    mo.vstack([
        mo.ui.table(_tab, selection=None, pagination=False),
        mo.md(f"Erwarteter Jitter local bei unabhängigen Perioden: etwa $2/\\sqrt{{\\pi}}$ mal wahre "
              f"Standardabweichung = **{_erw:.2f} Prozent** (ohne Vibrato, ohne Hauch)."),
        mo.audio(als_wav(_x)),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Probiere aus und beobachte:**

    - **Jitter 0,01, sonst Standard:** Praat misst etwa 1 Prozent, nah an der Erwartung von 1,13 Prozent.
      Die HNR sinkt durch Jitter von etwa 28 (Jitter 0) auf etwa 18 dB, obwohl kein Rauschen dazukam (Lektion 15:
      unregelmässige Perioden sind für die Autokorrelation \"weniger periodisch\").
    - **Jitter 0,05 und mehr:** Jitter local bleibt deutlich **unter** der Erwartung. Stell den maximum period
      factor auf 1,1: Der Wert fällt weiter (bei 0,10 etwa 3,7 statt 8,9 Prozent). Mit Faktor 3 steigt er
      (etwa 11,5 Prozent, Erwartung 11,3).
      Die Stimme ist dieselbe, nur die Regel, welche Periodenpaare gezählt werden, hat sich geändert. Bei sehr
      rauen Stimmen hängt die Zahl also stark an diesem Parameter, und die Pulssuche selbst wird unsicher
      (bei Jitter 0,10 findet Praat nur noch etwa 195 statt 240 Pulse).
    - **Vibrato 0,03:** Jitter local steigt auf etwa 0,5 Prozent, RAP und PPQ5 bleiben fast null. RAP und PPQ5
      vergleichen mit einem gleitenden Mittelwert über 3 bzw. 5 Perioden und ignorieren damit langsame
      Änderungen (Lektion 15, Tiefpass aus Lektion 10).
    - **Hauch 0,1:** Die HNR fällt von etwa 28 auf etwa 10 dB, Shimmer steigt, und auch Jitter steigt etwas,
      weil das Rauschen die Pulszeitpunkte verschiebt. Bei Hauch 0,3 wird die Pulssuche unzuverlässig (die
      Zahl der Pulse weicht von etwa 240 ab). Dann sind alle Perturbationswerte fragwürdig.

    ## 4. Formanten in Praat

    ```python
    call(s, "To Formant (burg)", 0.0, 5, 5000, 0.025, 50)
    ```

    | Parameter | Standard | in Worten |
    |---|---|---|
    | time step | 0 (automatisch) | ein Viertel der Fensterlänge |
    | **max. number of formants** | 5 | wie viele Resonanzen Praat erwartet |
    | **maximum formant** | 5500 Hz | bis zu welcher Frequenz die 5 Formanten gesucht werden |
    | window length | 0,025 s | Praat nimmt intern ein doppelt so langes Gauss-Fenster |
    | pre-emphasis from | 50 Hz | Hochpass, der den Abfall von 6 dB pro Oktave ausgleicht (Lektion 10) |

    Praat wandelt das Signal intern auf die doppelte Maximalfrequenz um (bei 5000 Hz also auf 10 kHz) und
    rechnet dann LPC nach Burg mit Ordnung 2 mal Anzahl Formanten (Lektion 14). Die beiden Zahlen **5** und
    **maximum formant** sind also zusammen eine Aussage: \"In dieser Stimme liegen 5 Resonanzen unter 5000 Hz.\"
    Bei einem Männer-Vokaltrakt (etwa 17,5 cm) stimmt das ungefähr für **5000 Hz**, bei Frauen mit kürzerem
    Vokaltrakt für **5500 Hz**, bei Kindern deutlich höher. Liegt die Annahme daneben, verschmilzt LPC zwei
    Formanten (zu tiefes Maximum) oder erfindet einen Geisterformanten zwischen zwei echten (zu hohes
    Maximum), wie in Lektion 14.

    ### Demo D: maximum formant für Mann und Frau
    """)
    return


@app.cell
def _(mo):
    vokal_d = mo.ui.dropdown(["a", "e", "i", "o", "u"], value="i", label="Vokal")
    person_d = mo.ui.radio(["Mann (F0 110 Hz)", "Frau (F0 210 Hz, Formanten 17 Prozent höher)"],
                           value="Frau (F0 210 Hz, Formanten 17 Prozent höher)", label="Person")
    maxf_d = mo.ui.slider(3500, 7000, value=5000, step=250, label="maximum formant (Hz)", show_value=True)
    mo.vstack([mo.hstack([vokal_d, maxf_d], justify="start"), person_d])
    return maxf_d, person_d, vokal_d


@app.cell
def _(VOKALE, formanten, maxf_d, mo, np, pd, person_d, plt, sound, vokal, vokal_d):
    _mann = person_d.value.startswith("Mann")
    _skal = 1.0 if _mann else 1.17
    _f0 = 110.0 if _mann else 210.0
    _x = vokal(vokal_d.value, f0=_f0, skal=_skal)
    _wahr = np.array(VOKALE[vokal_d.value]) * _skal
    _gitter = np.arange(3500, 7001, 250)
    _kurven = np.array([formanten(sound(_x), float(m)) for m in _gitter])
    _jetzt = formanten(sound(_x), float(maxf_d.value))
    _fig, _ax = plt.subplots(figsize=(9, 3.6))
    for _k, _c in enumerate(("tab:red", "tab:orange", "tab:green")):
        _ax.plot(_gitter, _kurven[:, _k], "o-", ms=3, color=_c, label=f"gemessen F{_k + 1}")
        _ax.axhline(_wahr[_k], color=_c, ls="--", lw=1)
    _ax.axvline(maxf_d.value, color="k", lw=1)
    _ax.axvline(5000, color="gray", ls=":", lw=1)
    _ax.axvline(5500, color="gray", ls=":", lw=1)
    _ax.set_xlabel("maximum formant (Hz)")
    _ax.set_ylabel("Hz (gestrichelt: wahr)")
    _ax.legend(fontsize=8, loc="upper left")
    plt.tight_layout()
    _tab = pd.DataFrame({"Formant": ["F1", "F2", "F3"], "wahr": _wahr.round(0),
                         f"Praat bei {maxf_d.value} Hz": np.round(_jetzt, 0)})
    mo.vstack([_fig, mo.ui.table(_tab, selection=None, pagination=False)])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Was du sehen solltest:**

    - **Mann, i, 5000 Hz:** F1 bis F3 liegen fast auf den wahren Werten (etwa 285 / 2281 / 3006 Hz).
    - **Frau, i, 5000 Hz:** F2 springt auf etwa 1400 Hz, ein **Geisterformant**, weil Praat fünf
      Resonanzen unter 5000 Hz erzwingt, die Frauenstimme dort aber nur vier hat. Bei **5500 Hz** stimmt es
      wieder (etwa 343 / 2698 / 3541 Hz).
    - **Beide bei 4000 Hz:** Formanten verschmelzen oder rutschen nach unten, weil zu wenig Platz für fünf
      Resonanzen ist.
    - **Vokal a:** F1 und F2 bleiben bei Mann und Frau zwischen 5000 und 5500 Hz stabil, nur F3 der Frau
      kippt bei 5000 Hz (etwa 1760 statt 2855 Hz). Der Fehler hängt also auch vom **Vokal** und vom Formant
      ab, nicht nur von der Person.

    **Merke:** Ein Gruppenvergleich Männer gegen Frauen mit einem gemeinsamen maximum formant vergleicht nicht
    nur Stimmen, sondern auch Messfehler.

    ## 5. Gleiches Signal, zwei Werkzeuge: Praat gegen eGeMAPS

    In Lektion 18 hat eGeMAPS F0, Jitter, Shimmer, HNR und Formanten berechnet, heute Praat. Beide verwenden
    dieselben **Namen**, aber nicht dieselben **Rechenwege**:

    | Grösse | Praat (Voice Report) | eGeMAPS v02 |
    |---|---|---|
    | F0 | Autokorrelation / Kreuzkorrelation, Viterbi, Suchbereich frei wählbar | Subharmonic Summation, 55 bis 1000 Hz fest |
    | Jitter, Shimmer | aus dem PointProcess über die ganze Aufnahme, mit Periodenfaktor 1,3 | pro 60-ms-Rahmen, danach gemittelt |
    | HNR | Harmonicity (cc), periods per window 1,0 | aus der Autokorrelation pro Rahmen, eigene Normierung |
    | Formanten | Burg, 5 Formanten bis frei wählbarem Maximum | eigene LPC-Variante, feste Einstellungen |
    | nichts messbar | undefined (NaN) | 0 |

    ### Demo E: dieselben Vokale durch beide Werkzeuge

    Fünf ausgehaltene a-Vokale (2 s). Die Berechnung dauert beim ersten Mal einige Sekunden.
    """)
    return


@app.cell
def _(egemaps, formanten, mo, np, pd, pitch_cc, sound, stimmqualitaet, vokal):
    _faelle = {
        "Mann 120 Hz, sauber": dict(f0=120.0),
        "Mann 120 Hz, Jitter 1 %": dict(f0=120.0, jitter=0.01),
        "Mann 120 Hz, Hauch": dict(f0=120.0, hauch=0.1),
        "Mann 90 Hz, sauber": dict(f0=90.0),
        "Frau 220 Hz, sauber": dict(f0=220.0, skal=1.17),
    }
    _zeilen = []
    for _name, _kw in _faelle.items():
        _x = vokal("a", **_kw)
        _s = sound(_x)
        _frau = "skal" in _kw
        _fl, _ce, _mf = (100.0, 500.0, 5500.0) if _frau else (75.0, 300.0, 5000.0)
        _q = stimmqualitaet(_s, _fl, _ce)
        _fa = pitch_cc(_s, _fl, _ce).selected_array["frequency"]
        _f1, _f2, _ = formanten(_s, _mf)
        _e = egemaps(_x)
        _zeilen.append({
            "Stimme": _name,
            "wahre F1 / F2": "854 / 1275" if _frau else "730 / 1090",
            "F0 Praat": round(float(np.median(_fa[_fa > 0])), 1),
            "F0 eGeMAPS": round(27.5 * 2 ** (_e["F0semitoneFrom27.5Hz_sma3nz_amean"] / 12), 1),
            "Jitter % Praat": round(_q["jitter_local"] * 100, 2),
            "Jitter % eGeMAPS": round(_e["jitterLocal_sma3nz_amean"] * 100, 2),
            "Shimmer dB Praat": round(_q["shimmer_db"], 2),
            "Shimmer dB eGeMAPS": round(_e["shimmerLocaldB_sma3nz_amean"], 2),
            "HNR Praat": round(_q["hnr"], 1),
            "HNR eGeMAPS": round(_e["HNRdBACF_sma3nz_amean"], 1),
            "F1 / F2 Praat": f"{_f1:.0f} / {_f2:.0f}",
            "F1 / F2 eGeMAPS": f"{_e['F1frequency_sma3nz_amean']:.0f} / {_e['F2frequency_sma3nz_amean']:.0f}",
        })
    vergleich_e = pd.DataFrame(_zeilen)
    mo.ui.table(vergleich_e, selection=None, pagination=False)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Was du sehen solltest:**

    - **F0:** praktisch identisch (Abweichung unter 1 Prozent, Praat als Median der Pitch-Kurve). F0 ist die robusteste Grösse, das deckt sich
      mit den Programmvergleichen in der Literatur (Amir et al., 2009; Oğuz et al., 2011).
    - **Jitter und Shimmer:** auf diesen sauberen Vokalen sehr ähnlich (zum Beispiel etwa 0,95 gegen 1,0
      Prozent beim Jitter von 1 Prozent). Bei Hauch gehen sie auseinander (etwa 0,5 gegen 0,8 Prozent).
    - **HNR:** völlig verschiedene Skalen. Derselbe saubere Vokal hat in Praat etwa **30 dB**, in eGeMAPS
      etwa **9 dB**. Die **Reihenfolge** bleibt erhalten (sauber höher als Jitter, höher als Hauch), die Zahl
      nicht. Eine HNR-Grenze aus einer Praat-Studie auf eGeMAPS-Werte anzuwenden, wäre sinnlos.
    - **Formanten:** Praat trifft F1 und F2 beim Mann auf etwa 10 Hz genau (723 / 1088 Hz), bei der Frau auf
      etwa 3 Prozent (878 / 1318 statt 854 / 1275 Hz). eGeMAPS liefert
      auf **diesen** synthetischen Vokalen F1 um 420 Hz und F2 um 1240 Hz, weit daneben, mit F1-Bandbreiten
      über 1000 Hz. Wir haben die Ursache nicht im Detail untersucht; es kann an unserem künstlichen Signal
      liegen. **Korrektur zu Lektion 18:** Dort stand, die eGeMAPS-Formanten seien beim Flüstern
      \"sinnvoll\". Nach diesem Test gilt: Die eGeMAPS-Formantwerte müssen an bekannten Signalen geprüft
      werden, bevor man ihnen glaubt, beim Flüstern genauso wie bei normaler Stimme.

    **Die Lehre:** Ein Merkmalsname ist keine Messvorschrift. \"HNR = 12 dB\" ist ohne Werkzeug, Version und
    Parameter keine vollständige Angabe. Maryn et al. (2009) schlossen aus ihrem Vergleich von MDVP und Praat,
    dass Perturbationswerte zwischen Programmen kaum vergleichbar sind; Keung et al. (2022) raten, Werte
    verschiedener Programme **nicht zu kombinieren** und Signale vor der Analyse anzuschauen.

    ## 6. Flüstern und Stille in Praat

    Erinnerung (Lektion 2, 5, 9, 12 bis 18): Beim Flüstern schwingen die Stimmlippen **nicht**. Die Quelle ist
    **Rauschen** an der leicht geöffneten Stimmritze, der Filter (Vokaltrakt) arbeitet weiter. Darum hört man
    Vokale und Wörter, aber keine Melodie. Es gibt also **keine** F0, **keine** Perioden, **keinen** Jitter.

    Ein ehrliches Werkzeug müsste sagen: \"nicht messbar\". Praat kann das grundsätzlich (undefined), aber nur,
    wenn die Pitch-Analyse die Rahmen auch als stimmlos erkennt. Und hier gibt es eine Falle: Ein
    Resonanzfilter macht aus Rauschen ein **Klingeln**. Je schmaler die Formant-Bandbreite, desto länger
    klingt jede Resonanz nach, und zwei nah beieinander liegende Formanten erzeugen zusammen eine
    **Schwebung**, deren Wiederholung die Autokorrelation als \"Periode\" missversteht. Beim a ist der
    Abstand F2 minus F1 etwa 360 Hz, und genau dort meldet Praat bei schmalen Bandbreiten seine \"F0\".

    > **Analogie: Weinglas und Wind.** Bläst Wind (Rauschen) über ein Weinglas, singt das Glas leise seinen Ton.
    > Niemand schlägt im Takt an, und trotzdem hörst du eine Tonhöhe. Ein Tonhöhenmesser würde sie messen und
    > sogar \"Jitter\" berechnen. Ein gedämpftes Glas (mit Finger am Rand, also breite Bandbreite) klingt kaum
    > nach, und es entsteht kein Ton.

    Beim echten Flüstern ist die Stimmritze offen, und eine offene Stimmritze **dämpft** die Resonanzen
    zusätzlich (Kent & Vorperian, 2018, nennen die Öffnung der Glottis als einen der Faktoren der
    Formantbandbreite); ausserdem liegen F1 und F2 beim Flüstern meist höher (Houle & Levi, 2020). Wie stark
    Praat beim Flüstern danebenliegt, hängt also davon ab, wie sehr die Resonanzen nachklingen.

    ### Demo F: Flüstern, Bandbreite und voicing threshold
    """)
    return


@app.cell
def _(mo):
    bw_f = mo.ui.slider(1.0, 3.0, value=1.0, step=0.25, label="Bandbreitenfaktor beim Flüstern (1 = schmal)",
                        show_value=True)
    vt_f = mo.ui.slider(0.30, 0.80, value=0.45, step=0.05, label="voicing threshold", show_value=True)
    art_f = mo.ui.radio(["geflüstertes a", "stimmhaftes a (zum Vergleich)", "digitale Stille", "weisses Rauschen"],
                        value="geflüstertes a", label="Aufnahme", inline=True)
    mo.vstack([art_f, mo.hstack([bw_f, vt_f])])
    return art_f, bw_f, vt_f


@app.cell
def _(als_wav, art_f, bw_f, egemaps, mo, np, pd, pitch_cc, sound, stimmhaft_anteil, stimmqualitaet, vokal,
      vt_f):
    if art_f.value == "geflüstertes a":
        _x = vokal("a", gefluestert=True, bw_faktor=bw_f.value)
    elif art_f.value.startswith("stimmhaft"):
        _x = vokal("a", f0=120.0, bw_faktor=bw_f.value)
    elif art_f.value == "digitale Stille":
        _x = np.zeros(32000)
    else:
        _x = np.random.default_rng(1).standard_normal(32000) * 0.1
    _s = sound(_x)
    _pitch = pitch_cc(_s, 75.0, 600.0, voicing=vt_f.value)
    _anteil = stimmhaft_anteil(_pitch)
    _f = _pitch.selected_array["frequency"]
    _q = stimmqualitaet(_s, 75.0, 600.0)
    _e = egemaps(_x)
    _e_anteil = _e["VoicedSegmentsPerSec"] * _e["MeanVoicedSegmentLengthSec"]
    _tab = pd.DataFrame({
        "Grösse": ["stimmhafte Rahmen (Prozent)", "F0 Median (Hz)", "Jitter local (Prozent)", "HNR (dB)"],
        f"Praat (voicing {vt_f.value:.2f})": [round(_anteil * 100, 1),
                                               round(float(np.median(_f[_f > 0])), 1) if np.any(_f > 0) else np.nan,
                                               round(_q["jitter_local"] * 100, 2), round(_q["hnr"], 2)],
        "eGeMAPS": [round(float(_e_anteil) * 100, 1),
                    round(27.5 * 2 ** (_e["F0semitoneFrom27.5Hz_sma3nz_amean"] / 12), 1)
                    if _e["F0semitoneFrom27.5Hz_sma3nz_amean"] > 0 else 0.0,
                    round(float(_e["jitterLocal_sma3nz_amean"]) * 100, 2), round(float(_e["HNRdBACF_sma3nz_amean"]), 2)],
    })
    _regel = ("**Plausibilitätsprüfung:** weniger als 50 Prozent stimmhafte Rahmen in einem ausgehaltenen Vokal. "
              "F0, Jitter, Shimmer und HNR auf **NaN** setzen, Aufnahme als \"nicht anwendbar\" markieren."
              if _anteil < 0.5 else "**Plausibilitätsprüfung:** genug stimmhafte Rahmen. Aber: Ist das wirklich "
              "eine schwingende Stimme? Anhören und Spektrogramm anschauen!")
    _inhalt = [mo.ui.table(_tab, selection=None, pagination=False), mo.md(_regel)]
    if np.max(np.abs(_x)) > 0:
        _inhalt.append(mo.audio(als_wav(_x)))
    mo.vstack(_inhalt)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Was du sehen solltest:**

    - **Geflüstert, Bandbreitenfaktor 1, voicing 0,45:** Praat hält rund **64 Prozent** der Rahmen für
      stimmhaft und meldet eine \"F0\" um **363 Hz** (die Schwebung zwischen F1 und F2), Jitter um 6 Prozent,
      HNR um 2 dB. eGeMAPS meldet ähnliche Zufallszahlen (etwa 20 Prozent \"stimmhaft\", F0 um 353 Hz,
      Jitter 5,5 Prozent). Auf schmal-resonantem Flüstern ist Praat mit
      Standardwerten also **nicht** sicherer als eGeMAPS.
    - **voicing threshold auf 0,6:** Der stimmhafte Anteil fällt auf etwa 7 Prozent. Jitter und HNR ändern
      sich in der Tabelle nicht, weil PointProcess und Harmonicity ihre eigene Pulssuche haben und die
      Pitch-Schwelle nicht kennen: Eine Plausibilitätsprüfung muss man **selbst** auf alle Werte anwenden. Der Schwellenwert ist
      also eine echte Stellschraube, aber Vorsicht: Bei leisen oder behauchten echten Stimmen verliert man
      mit einer hohen Schwelle auch echte Stimmhaftigkeit (Lektion 18, Abschnitt 5b).
    - **Bandbreitenfaktor 2,5:** Die Resonanzen klingen kaum nach, Praat findet praktisch nichts, und Jitter
      und Shimmer werden **undefined (NaN)**. eGeMAPS gibt an derselben Stelle 0 aus.
    - **Digitale Stille und weisses Rauschen:** Praat gibt für F0, Jitter und Shimmer NaN aus. Beim Rauschen
      gibt `Get mean` der Harmonicity trotzdem einen negativen Wert aus. Auch Praat ist also nicht
      durchgehend konsequent.

    **Faustregel für deine Pipeline:** Nie dem Werkzeug allein die Entscheidung \"stimmhaft oder nicht\"
    überlassen. Prüfe (1) den stimmhaften Anteil gegen eine **vorab festgelegte** Schwelle, die zur Aufgabe
    passt (ausgehaltener Vokal: fast 100 Prozent erwartet), (2) ob die F0 im erwarteten Bereich der Person
    liegt, (3) bei Zweifel: anhören und Spektrogramm anschauen (Lektion 9: beim Flüstern fehlen die
    waagrechten Harmonischen-Streifen).

    ## 7. Klinische Anwendung: Praat als De-facto-Standard

    **Warum Praat in der Stimmdiagnostik so verbreitet ist.** Es ist frei, läuft überall, ist seit Jahrzehnten
    dokumentiert, und viele klinische Masse sind direkt in Praat definiert. Zwei Beispiele:

    - **CPPS** (smoothed cepstral peak prominence, Lektion 12): Die Praat-Version stimmt fast perfekt mit der
      ursprünglichen Implementierung überein (Maryn & Weenink, 2015, 289 Personen mit Stimmstörungen).
    - **AVQI** (Acoustic Voice Quality Index): ein gewichteter Index aus sechs Massen (unter anderem CPPS,
      HNR, Shimmer, Spektralneigung) aus ausgehaltenem Vokal **und** fortlaufender Sprache, als Mass für den
      Schweregrad einer Dysphonie und für Therapieverläufe (Maryn, De Bodt & Roy, 2010). Er wird als
      Praat-Skript verteilt; die Formel ist also an Praat gebunden.

    **Reproduzierbarkeit.** Ein Praat-Skript oder ein Python-Skript mit parselmouth ist eine **vollständige
    Messvorschrift**, wenn es alle Parameter enthält. Grillo und Wolfberg (2020) verglichen mehrere
    Praat-Versionen: Für ausgehaltene Vokale gab es keine bedeutsamen Unterschiede, in fortlaufender Sprache
    aber schon (zum Beispiel bei der F0-Streuung und der CPPS in einem Satz). Darum: **Praat-Version
    berichten**, auch wenn man über parselmouth rechnet (`parselmouth.PRAAT_VERSION`). Neuere Praat-Versionen
    (ab 6.4) haben zudem die Pitch-Befehle umbenannt und eine neue Standardmethode eingeführt; ein altes Skript
    kann dort andere Namen oder Standardwerte vorfinden.

    **Biomarker-Studien.** Für Parkinson, Depression oder Stimmstörungen gilt dasselbe wie bei eGeMAPS
    (Lektion 18): Messwerkzeug, Version und Parameter gehören zur Definition des Biomarkers. Ein in Praat
    validierter Grenzwert gilt nur für Praat mit denselben Einstellungen und derselben Sprechaufgabe. Und
    floor und ceiling sind bei Parkinson besonders heikel: Eine leise, monotone, tiefe Männerstimme mit
    Knarren am Satzende (Lektion 13 und 16) verliert bei einem zu hohen floor genau die Rahmen, die die Krankheit
    zeigen könnten.

    ## 8. Wichtige Zahlen und Faustregeln

    | Grösse | Wert |
    |---|---|
    | Praat-Pitch Standard | floor 75 Hz, ceiling 600 Hz, voicing threshold 0,45, silence 0,03, octave cost 0,01, octave-jump cost 0,35, voiced/unvoiced cost 0,14 |
    | Faustwerte floor / ceiling | Männer 75 / 300 Hz, Frauen 100 / 500 Hz |
    | Zwei-Durchgang-Regel | floor ≈ 0,75 × erstes Quartil, ceiling ≈ 1,5 × drittes Quartil |
    | Zeitschritt automatisch | 0,75 / floor (bei 75 Hz: 10 ms) |
    | Fenster ac | 3 Perioden des floor (bei 75 Hz: 40 ms) |
    | Jitter / Shimmer | shortest period 0,0001 s, longest period 0,02 s, max. period factor 1,3, max. amplitude factor 1,6 |
    | Harmonicity (cc) | Zeitschritt 0,01 s, minimum pitch 75 Hz, silence 0,1, periods per window 1,0 |
    | Formant (burg) | 5 Formanten, maximum formant 5000 Hz (Männer) / 5500 Hz (Frauen), Fenster 25 ms, pre-emphasis ab 50 Hz |
    | Praat gegen eGeMAPS (Demo E) | F0 gleich; Jitter/Shimmer ähnlich auf sauberen Vokalen; HNR etwa 30 gegen 9 dB |
    | Erwartung Jitter local | etwa 1,13 × Standardabweichung der Perioden (unabhängige Störung) |

    ## 9. Typische Fehler und Missverständnisse

    - **\"parselmouth ist eine Nachbildung von Praat.\"** Nein, es ist Praat; dieselbe Version liefert
      dieselben Zahlen.
    - **Standardwerte 75 bis 600 Hz für alle verwenden.** Oktavfehler bei hohen Stimmen mit zu tiefem ceiling,
      verlorene Rahmen bei tiefen Stimmen mit zu hohem floor.
    - **Parameter in `call` vertauschen.** Keine Fehlermeldung, nur eine andere Zahl. Immer mit dem
      Praat-Dialog oder dem Handbuch abgleichen.
    - **Die Nullen im Pitch-Array mitmitteln.** `selected_array["frequency"]` enthält 0 für stimmlos.
    - **Jitter aus fortlaufender Sprache berichten.** Die Satzmelodie bläht Jitter local auf.
    - **Einen gemeinsamen maximum formant für Männer, Frauen und Kinder** verwenden.
    - **Grenzwerte zwischen Programmen übertragen** (MDVP, Praat, eGeMAPS).
    - **Glauben, dass Praat beim Flüstern automatisch NaN liefert.** Mit Standardwerten nicht immer.
    - **Version nicht berichten.**

    ## 10. Bezug zu anderen Lektionen

    - **Lektion 2, 5, 9:** Rauschquelle beim Flüstern, Formanten als Resonanzen, Schwebung im Spektrogramm.
    - **Lektion 3, 8:** Zeitauflösung und Fensterlänge (floor bestimmt das Fenster).
    - **Lektion 12:** CPPS, in Praat implementiert.
    - **Lektion 13:** Autokorrelation, Oktavfehler, Viterbi/HMM, NaN statt 0.
    - **Lektion 14:** Burg, LPC-Ordnung, Geisterformanten.
    - **Lektion 15:** Jitter, Shimmer, HNR, Pulssuche, Grenzwerte.
    - **Lektion 18:** eGeMAPS als zweite Implementierung; Plausibilitätsprüfung.
    - **Ausblick:** Lektion 20 (Datensätze und sprecherunabhängige Aufteilung), Lektion 21 (Klassifikatoren auf
      diesen Merkmalen), Lektion 28 (Aufnahmequalität).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 11. Übung: deine eigene Stimmanalyse-Pipeline

    In `uebung` liegen fünf ausgehaltene a-Vokale als numpy-Arrays (16 kHz), jeweils mit der Angabe, ob es sich
    um einen Mann oder eine Frau handelt: `mann_jitter` (Mann, 1 Prozent Jitter), `frau` (Frau, 220 Hz),
    `frau_hoch` (Frau, 330 Hz), `gefluestert` (Frau, flüstert) und `stille` (Mann, Aufnahmefehler).

    Schreibe zwei Funktionen:

    1. `einstellungen(geschlecht)`: gibt ein Dictionary mit `floor`, `ceiling` und `max_formant` zurück
       (Mann: 75 / 300 / 5000; Frau: 100 / 500 / 5500).
    2. `stimmbericht(x, geschlecht, min_anteil=0.5)`: macht aus `x` mit `sound(x)` einen Praat-Sound, rechnet
       mit **deinen** Einstellungen und gibt ein Dictionary zurück mit `anteil_stimmhaft` (aus
       `To Pitch (cc)`, Hilfsfunktion `pitch_cc` und `stimmhaft_anteil`), `f0_median` (Hz, ohne Nullen),
       `jitter_local` (Prozent), `shimmer_db`, `hnr`, `f1`, `f2` sowie `praat_version`. Liegt der stimmhafte
       Anteil unter `min_anteil`, setze **alle** Stimmwerte (F0, Jitter, Shimmer, HNR, F1, F2) auf `np.nan`.

    Du kannst die Hilfsfunktionen `pitch_cc`, `stimmhaft_anteil`, `stimmqualitaet` und `formanten` aus diesem
    Notebook benutzen. Die Zelle darunter vergleicht dein Ergebnis mit einer **naiven** Analyse (Praat-Standard
    75 bis 600 Hz, maximum formant 5500 für alle, keine Prüfung).

    **Fragen dazu:** (a) Bei welcher Aufnahme unterscheidet sich die F0 zwischen naiv und deinen Einstellungen,
    und warum? (b) Welche Aufnahme fängt deine Plausibilitätsprüfung ab, die die naive Analyse als
    \"stark gestörte Stimme\" ausgeben würde? (c) Warum ist `praat_version` Teil des Ergebnisses?
    """)
    return


@app.cell
def _(np, vokal):
    uebung = {
        "mann_jitter": (vokal("a", f0=110.0, jitter=0.01, seed=5), "Mann"),
        "frau": (vokal("a", f0=220.0, skal=1.17, seed=5), "Frau"),
        "frau_hoch": (vokal("a", f0=330.0, skal=1.17, seed=5), "Frau"),
        "gefluestert": (vokal("a", gefluestert=True, skal=1.17, seed=5), "Frau"),
        "stille": (np.zeros(32000), "Mann"),
    }
    return (uebung,)


@app.cell
def _(PRAAT_VERSION, formanten, mo, np, pd, pitch_cc, sound, stimmhaft_anteil, stimmqualitaet, uebung):
    # DEINE LÖSUNG
    def einstellungen(geschlecht):
        return None  # hier ausfüllen: dict(floor=..., ceiling=..., max_formant=...)

    def stimmbericht(x, geschlecht, min_anteil=0.5):
        return None  # hier ausfüllen

    def _naiv(x):
        _s = sound(x)
        _p = pitch_cc(_s, 75.0, 600.0)
        _f = _p.selected_array["frequency"]
        _q = stimmqualitaet(_s, 75.0, 600.0)
        _f1, _f2, _ = formanten(_s, 5500.0)
        return dict(anteil_stimmhaft=stimmhaft_anteil(_p), f0_median=float(np.median(_f[_f > 0])) if np.any(_f > 0) else np.nan,
                    jitter_local=_q["jitter_local"] * 100, shimmer_db=_q["shimmer_db"], hnr=_q["hnr"], f1=_f1, f2=_f2)

    _naive = pd.DataFrame({k: _naiv(v[0]) for k, v in uebung.items()}).T.astype(float).round(2)
    _ausgabe = [mo.md("**Naive Analyse (75 bis 600 Hz, 5500 Hz für alle, keine Prüfung):**"),
                mo.ui.table(_naive.reset_index(), selection=None, pagination=False)]
    if stimmbericht(uebung["frau"][0], "Frau") is not None:
        _deins = pd.DataFrame({k: stimmbericht(*v) for k, v in uebung.items()}).T
        _ausgabe += [mo.md("**Deine Pipeline:**"), mo.ui.table(_deins.reset_index(), selection=None, pagination=False)]
    else:
        _ausgabe.append(mo.md("*Deine Pipeline: noch nicht ausgefüllt.*"))
    _ausgabe.append(mo.md(f"Praat-Version in diesem Notebook: {PRAAT_VERSION}"))
    mo.vstack(_ausgabe)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion({
        "Lösung anzeigen": mo.md(r"""
```python
def einstellungen(geschlecht):
    if geschlecht == "Mann":
        return dict(floor=75.0, ceiling=300.0, max_formant=5000.0)
    return dict(floor=100.0, ceiling=500.0, max_formant=5500.0)

def stimmbericht(x, geschlecht, min_anteil=0.5):
    e = einstellungen(geschlecht)
    s = sound(x)
    p = pitch_cc(s, e["floor"], e["ceiling"])
    anteil = stimmhaft_anteil(p)
    f = p.selected_array["frequency"]
    q = stimmqualitaet(s, e["floor"], e["ceiling"])
    f1, f2, _ = formanten(s, e["max_formant"])
    erg = dict(anteil_stimmhaft=round(anteil, 3),
               f0_median=float(np.median(f[f > 0])) if np.any(f > 0) else np.nan,
               jitter_local=q["jitter_local"] * 100, shimmer_db=q["shimmer_db"], hnr=q["hnr"],
               f1=f1, f2=f2, praat_version=PRAAT_VERSION, **e)
    if anteil < min_anteil:
        for k in ["f0_median", "jitter_local", "shimmer_db", "hnr", "f1", "f2"]:
            erg[k] = np.nan
    return erg
```

**(a)** Bei keiner Aufnahme, die F0 ist überall gleich (110, 220, 330 Hz), weil beide Bereiche bis
mindestens 500 Hz reichen. Kleine Unterschiede zeigen sich bei den **Formanten** des Mannes (naiv 5500 Hz:
728 / 1084, deine 5000 Hz: 738 / 1096 Hz); beim a ist das wenig, bei einem i wäre es mehr (Demo D). Spannender ist, was passiert, wenn
du in `einstellungen` für Frauen das ceiling auf 300 setzt: Dann fällt `frau_hoch` genau eine Oktave tief
(165 Hz), ohne jede Warnung, und Jitter sinkt scheinbar (man vergleicht nun Doppelperioden). Das ist der Grund, warum man Einstellungen nicht nur nach Geschlecht, sondern bei
auffälligen Stimmen pro Person prüft.

**(b)** `gefluestert`: Die naive Analyse findet in vielen Rahmen eine \"Periode\" (Schwebung der Formanten,
Demo F) und gibt eine F0 um 420 Hz, Jitter über 6 Prozent und eine HNR um 2 dB aus, das Bild einer schwer
gestörten, hohen Stimme. **Mit `min_anteil=0.5` rutscht die Aufnahme bei deiner Pipeline durch**, denn der
stimmhafte Anteil liegt bei etwa 0,67. Probiere `min_anteil=0.8`: Für einen ausgehaltenen Vokal erwartet man
fast 100 Prozent (alle echten Stimmen hier haben 1,0), also ist eine strenge Schwelle gerechtfertigt, und nun
wird das Flüstern abgefangen. Die Lehre: Die Schwelle muss zur **Aufgabe** passen (Satz: etwa 50 bis 60
Prozent, ausgehaltener Vokal: fast 100 Prozent). Die `stille` liefert schon naiv überall NaN: Hier ist Praat
ehrlich, ganz anders als eGeMAPS mit seinen Nullen.

**(c)** Weil dieselben Befehle in anderen Praat-Versionen (oder in eGeMAPS, MDVP) andere Zahlen liefern
können (Grillo & Wolfberg, 2020; Keung et al., 2022). Wer das Ergebnis in zwei Jahren nachrechnen oder mit
einer anderen Studie vergleichen will, braucht die Version und die Einstellungen in derselben Tabelle wie die
Messwerte.
""")
    })
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 12. Verständnisfragen

    Beantworte jede Frage **in eigenen Worten** und kopiere die Antworten danach in den Chat.

    **Frage 1.** Erkläre einer Kollegin ohne Technikhintergrund mit einer **eigenen** Analogie (nicht Küche
    und nicht Wanderroute), was pitch floor und pitch ceiling in Praat bedeuten. Beschreibe dann, was
    **konkret** in den Daten passiert, wenn man bei einer Frau mit 220 Hz das ceiling auf 200 Hz setzt, und was,
    wenn man bei einem Mann mit 100 Hz den floor auf 120 Hz setzt. Welcher der beiden Fehler ist in einer
    Studie schwerer zu bemerken, und warum?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_1 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_1, mo.accordion({"Hinweis": mo.md(
        "Denk an ein Suchfenster mit Unter- und Obergrenze im Alltag (Preisfilter im Onlineshop, Radiosender "
        "suchen). Was macht Praat, wenn der richtige Kandidat ausserhalb liegt: einen anderen Kandidaten nehmen "
        "oder gar keinen? Schau in Demo B auf die Zeile \"verpasst\" und auf den Median. Welcher Fehler "
        "erzeugt eine auffällige Zahl, welcher nur fehlende Daten?"
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Frage 2.** Eine Klinik misst Patientinnen und Patienten mit **Praat**, eine Partnerklinik ihre
    Kontrollgruppe mit **eGeMAPS**. Ergebnis: Die Patientengruppe hat eine um 20 dB höhere HNR. Die Autoren
    schliessen, die Patienten hätten \"klarere Stimmen\". Warum ist dieser Schluss nicht haltbar? Welche
    Grössen aus Demo E wären zwischen den Werkzeugen eher vergleichbar, welche nicht, und was hätte man im
    Studiendesign anders machen müssen?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_2 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_2, mo.accordion({"Hinweis": mo.md(
        "Vergleiche in Demo E die HNR-Spalten für dieselbe Stimme. Ist der Unterschied zwischen den Gruppen "
        "dann eine Eigenschaft der Stimmen oder der Werkzeuge? Welche Grösse war in beiden Werkzeugen fast "
        "gleich? Denk auch an Version, Parameter und daran, dass man Werkzeug und Gruppe nicht miteinander "
        "verknüpfen darf (Confound, Lektion 12 und 18)."
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Frage 3.** Eine Person **flüstert** ein langes a. Praat mit Standardwerten meldet: 64 Prozent stimmhafte
    Rahmen, F0 363 Hz, Jitter 6 Prozent. Erkläre mit dem **Quelle-Filter-Modell**, warum es hier eigentlich
    keine F0 und keinen Jitter geben kann, und woher die 363 Hz trotzdem kommen (Tipp: Formanten des a).
    Warum liefert Praat bei breiteren Formant-Bandbreiten \"undefined\", und was sollte deine Pipeline
    **vor** jeder Statistik prüfen? Ist \"undefined\" für diese Aufnahme ein Fehler oder die richtige Antwort?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_3 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_3, mo.accordion({"Hinweis": mo.md(
        "Welche Quelle arbeitet beim Flüstern, und hat sie Perioden (Lektion 2 und 5)? Was macht ein schmaler "
        "Resonator mit Rauschen (Weinglas im Wind)? Rechne F2 minus F1 für das a (Tabelle oben im Notebook). "
        "Was ändert eine breitere Bandbreite am Nachklingen? Und: Wenn es nichts zu messen gibt, was ist dann "
        "die ehrlichste Zahl?"
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Literatur

    - Amir, O., Wolf, M., & Amir, N. (2009). A clinical comparison between two acoustic analysis softwares: MDVP and Praat. *Biomedical Signal Processing and Control, 4*(3), 202 bis 205. doi:10.1016/j.bspc.2008.11.002
    - Boersma, P. (1993). Accurate short-term analysis of the fundamental frequency and the harmonics-to-noise ratio of a sampled sound. *Proceedings of the Institute of Phonetic Sciences, University of Amsterdam, 17*, 97 bis 110.
    - Boersma, P. (2001). Praat, a system for doing phonetics by computer. *Glot International, 5*(9/10), 341 bis 345.
    - Boersma, P., & Weenink, D. (laufend). *Praat: doing phonetics by computer* [Computerprogramm]. https://www.praat.org (in diesem Notebook: Version 6.1.38 über parselmouth 0.4)
    - Grillo, E. U., & Wolfberg, J. (2020; online). An assessment of different Praat versions for acoustic measures analyzed automatically by VoiceEvalU8 and manually by two raters. *Journal of Voice*. doi:10.1016/j.jvoice.2020.12.003
    - Hirst, D. J., & De Looze, C. (2021). Fundamental frequency and pitch. In R.-A. Knight & J. Setter (Hrsg.), *The Cambridge Handbook of Phonetics* (S. 336 bis 361). Cambridge University Press. doi:10.1017/9781108644198
    - Houle, N., & Levi, S. V. (2020). Acoustic differences between voiced and whispered speech in gender diverse speakers. *Journal of the Acoustical Society of America*. doi:10.1121/10.0002952
    - Jadoul, Y., de Boer, B., & Ravignani, A. (2023). Parselmouth for bioacoustics: automated acoustic analysis in Python. *Bioacoustics*. doi:10.1080/09524622.2023.2259327
    - Jadoul, Y., Thompson, B., & de Boer, B. (2018). Introducing Parselmouth: A Python interface to Praat. *Journal of Phonetics, 71*, 1 bis 15. doi:10.1016/j.wocn.2018.07.001
    - Kent, R. D., & Vorperian, H. K. (2018). Static measurements of vowel formant frequencies and bandwidths: A review. *Journal of Communication Disorders, 74*, 74 bis 97. doi:10.1016/j.jcomdis.2018.05.004
    - Keung, L.-C., Richardson, K. C., et al. (2022; online). A comparison of healthy and disordered voices using Multi-Dimensional Voice Program, Praat, and TF32. *Journal of Voice*. doi:10.1016/j.jvoice.2022.01.010
    - Maryn, Y., Corthals, P., De Bodt, M., Van Cauwenberge, P., & Deliyski, D. (2009). Perturbation measures of voice: A comparative study between Multi-Dimensional Voice Program and Praat. *Folia Phoniatrica et Logopaedica, 61*(4), 217 bis 226. doi:10.1159/000227999
    - Maryn, Y., De Bodt, M., & Roy, N. (2010). The Acoustic Voice Quality Index: toward improved treatment outcomes assessment in voice disorders. *Journal of Communication Disorders, 43*(3), 161 bis 174. doi:10.1016/j.jcomdis.2009.12.004
    - Maryn, Y., & Weenink, D. (2015). Objective dysphonia measures in the program Praat: smoothed cepstral peak prominence and acoustic voice quality index. *Journal of Voice, 29*(1), 35 bis 43. doi:10.1016/j.jvoice.2014.06.015
    - Oğuz, H., Kılıç, M. A., & Şafak, M. A. (2011). Comparison of results in two acoustic analysis programs: Praat and MDVP. *Turkish Journal of Medical Sciences*. doi:10.3906/sag-0909-290
    - Peterson, G. E., & Barney, H. L. (1952). Control methods used in a study of the vowels. *Journal of the Acoustical Society of America, 24*(2), 175 bis 184. doi:10.1121/1.1906875
    - Teixeira, J. P., Oliveira, C., & Lopes, C. (2013). Vocal acoustic analysis: jitter, shimmer and HNR parameters. *Procedia Technology, 9*, 1112 bis 1122. doi:10.1016/j.protcy.2013.12.124
    - Software: audEERING. *opensmile* Python-Paket, Merkmalsset eGeMAPSv02. https://github.com/audeering/opensmile-python
    """)
    return


if __name__ == "__main__":
    app.run()
