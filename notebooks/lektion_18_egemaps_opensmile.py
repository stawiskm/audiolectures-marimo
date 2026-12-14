# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "numpy",
#     "scipy",
#     "matplotlib",
#     "pandas",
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
    from scipy.io import wavfile
    from scipy.signal import butter, lfilter, sosfilt

    # Chrome kennt den WAV-Namen von Python 3.14 nicht. Ohne diese Zeile bleiben die Töne stumm.
    mimetypes.add_type("audio/wav", ".wav")

    return butter, io, lfilter, lru_cache, mo, np, opensmile, pd, plt, sosfilt, wavfile


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lektion 18: Standardisierte Merkmalssets: eGeMAPS und openSMILE

    *Modul 3: Sprachmerkmale*

    **Rückblick:** In Lektion 17 haben wir gesehen, dass jede Pausenmessung auf einer Voice Activity Detection
    steht und dass deren Einstellungen (Schwelle, Hangover, Rauschschätzung) die Pausenwerte systematisch
    verschieben. Heute fassen wir fast alles zusammen, was wir seit Lektion 6 einzeln gebaut haben: Ein
    **standardisiertes Merkmalsset** rechnet F0, Lautheit, Jitter, Shimmer, HNR, Formanten, Spektralneigung,
    MFCC und Zeitmasse mit **festgelegten** Einstellungen aus, damit Studien vergleichbar werden.

    ## Lernziele

    Nach dieser Lektion kannst du

    1. erklären, **warum** standardisierte Merkmalssets entstanden sind und was eGeMAPS von grossen
       \"Brute-Force\"-Sets wie ComParE unterscheidet (Eyben et al., 2016),
    2. den Unterschied zwischen **Low-Level-Deskriptoren** (LLD, ein Wert pro Rahmen) und **Funktionalen**
       (eine Zusammenfassung pro Aufnahme) in eigenen Worten erklären und Funktionale selbst nachrechnen,
    3. für die meisten der 25 LLDs von eGeMAPS sagen, **in welcher Lektion** wir sie schon kennengelernt
       haben und was sie physikalisch messen,
    4. die **Standardeinstellungen** benennen, die das Ergebnis prägen (F0-Suchbereich 55 bis 1000 Hz,
       Stimmhaftigkeitsschwelle, keine echte VAD, Nullen statt \"nicht messbar\"), und begründen, wo eGeMAPS
       beim **Flüstern** und bei **Stille** irreführende Zahlen liefert,
    5. erklären, warum **viele Merkmale bei wenigen Personen** zu übertrieben guten Ergebnissen führen, und wie
       man das vermeidet (Vabalas et al., 2019; Berisha et al., 2022).
    """)
    return


@app.cell
def _(butter, io, lfilter, lru_cache, np, opensmile, sosfilt, wavfile):
    SR = 16000
    VOKALE = {
        "a": (730, 1090, 2440),
        "e": (530, 1840, 2480),
        "i": (270, 2290, 3010),
        "o": (570, 840, 2410),
        "u": (300, 870, 2240),
    }
    SMILE_F = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                              feature_level=opensmile.FeatureLevel.Functionals)
    SMILE_L = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                              feature_level=opensmile.FeatureLevel.LowLevelDescriptors)
    _SOS_S = butter(4, [3500, 7000], btype="bandpass", fs=SR, output="sos")
    _SOS_LUFT = butter(2, 300, btype="lowpass", fs=SR, output="sos")


    def als_wav(x, sr=SR):
        puffer = io.BytesIO()
        x = x / max(np.max(np.abs(x)), 1e-9) * 0.8
        wavfile.write(puffer, sr, (x * 32767).astype(np.int16))
        return puffer.getvalue()


    def resonanz(x, fm, bw=90, sr=SR):
        r = np.exp(-np.pi * bw / sr)
        th = 2 * np.pi * fm / sr
        return lfilter([1 - r], [1, -2 * r * np.cos(th), r * r], x)


    def pulszug(n, f0_kurve, jitter, shimmer, rng):
        """Stimmlippen-Pulse: Abstand = 1/F0, mit zufälliger Störung von Periode (Jitter) und Höhe (Shimmer).
        Die Pulse werden auf zwei Nachbar-Abtastwerte verteilt, damit keine Rundung auf ganze Samples
        künstlichen Jitter erzeugt (Lektion 3 und 15)."""
        q = np.zeros(n + 2)
        t = 0.0
        while t < n - 1:
            i = int(t)
            a = 1.0 + shimmer * rng.standard_normal()
            frac = t - i
            q[i] += a * (1 - frac)
            q[i + 1] += a * frac
            periode = SR / f0_kurve[min(i, n - 1)]
            t += periode * (1 + jitter * rng.standard_normal())
        return q[:n]


    @lru_cache(maxsize=64)
    def satz(n_silben=30, n_pausen=4, pausendauer=0.6, f0_basis=125.0, ton_umfang=4.0, jitter=0.0,
             shimmer=0.0, hauch=0.02, gefluestert=False, seed=0):
        """Künstlicher Satz wie in Lektion 16 und 17: Silben aus Konsonant plus Vokal, dazwischen Pausen.
        Gibt das Signal (Spitzenwert 0,2) und die wahren Pausendauern in Sekunden zurück."""
        rng = np.random.default_rng(seed)
        stuecke = [np.zeros(int(0.4 * SR))]
        t = 0.4
        pausen = []
        pausen_nach = set(np.linspace(0, n_silben, n_pausen + 2)[1:-1].astype(int) - 1)
        for k in range(n_silben):
            dauer = 0.2 * (1 + 0.15 * rng.uniform(-1, 1))
            art = rng.choice(["stop", "frikativ", "offen"], p=[0.4, 0.3, 0.3])
            vokal = rng.choice(list(VOKALE))
            teile = []
            if art == "stop":
                teile += [np.zeros(int(rng.uniform(0.06, 0.11) * SR)), 0.08 * rng.standard_normal(int(0.010 * SR))]
            elif art == "frikativ":
                n_s = int(0.08 * SR)
                s = sosfilt(_SOS_S, rng.standard_normal(n_s))
                teile.append(s / np.max(np.abs(s)) * 0.08 * np.sin(np.pi * np.arange(n_s) / n_s))
            n_kons = sum(len(p) for p in teile)
            n_vok = max(int(dauer * SR) - n_kons, int(0.06 * SR))
            tv = np.arange(n_vok) / SR
            akzent = rng.uniform(0, 1)
            rausch_q = rng.standard_normal(n_vok)
            if gefluestert:
                quelle = rausch_q * 0.3
            else:
                f0 = f0_basis * 2 ** ((-2 * (t / 10) + ton_umfang * np.sin(np.pi * tv / tv[-1]) * akzent) / 12)
                quelle = lfilter([1], [1, -0.95], pulszug(n_vok, f0, jitter, shimmer, rng)) + hauch * rausch_q
            v = quelle
            for fm in VOKALE[vokal]:
                v = resonanz(v, fm)
            v = v / np.max(np.abs(v)) * rng.uniform(0.6, 1.0) * np.clip(np.sin(np.pi * tv / tv[-1]), 0, None) ** 0.6
            teile.append(v)
            silbe = np.concatenate(teile)
            stuecke.append(silbe)
            t += len(silbe) / SR
            if k in pausen_nach:
                d = pausendauer * (1 + 0.5 * rng.uniform(-1, 1))
                stuecke.append(np.zeros(int(d * SR)))
                pausen.append(d)
                t += d
        stuecke.append(np.zeros(int(0.4 * SR)))
        x = np.concatenate(stuecke)
        x = x / np.max(np.abs(x)) * 0.2
        if gefluestert:
            x = x * 0.25
        return x, tuple(pausen)


    def mit_raum(x, rausch_db=-80.0, art="weiss", seed=7):
        """Leises Raumrauschen dazugeben (Pegel in dB relativ zum Vollausschlag, Lektion 4)."""
        rng = np.random.default_rng(seed)
        r = rng.standard_normal(len(x))
        if art == "Lüftung":
            r = sosfilt(_SOS_LUFT, r)
        r = r / np.sqrt(np.mean(r ** 2)) * 10 ** (rausch_db / 20)
        return x + r


    @lru_cache(maxsize=128)
    def _funktionale(schluessel):
        x = np.frombuffer(schluessel, dtype=np.float32)
        return SMILE_F.process_signal(x, SR).iloc[0]


    @lru_cache(maxsize=64)
    def _llds(schluessel):
        x = np.frombuffer(schluessel, dtype=np.float32)
        df = SMILE_L.process_signal(x, SR)
        df.index = df.index.get_level_values("start").total_seconds()
        return df


    def funktionale(x):
        """Die 88 eGeMAPS-Funktionale einer Aufnahme (pandas Series)."""
        return _funktionale(np.asarray(x, dtype=np.float32).tobytes()).copy()


    def llds(x):
        """Die 25 eGeMAPS-LLDs, eine Zeile pro 10-ms-Rahmen (pandas DataFrame, Index = Zeit in s)."""
        return _llds(np.asarray(x, dtype=np.float32).tobytes()).copy()


    def st_nach_hz(st):
        """eGeMAPS gibt F0 in Halbtönen über 27,5 Hz an. Zurückrechnen in Hertz."""
        return 27.5 * 2 ** (np.asarray(st, dtype=float) / 12)


    def stimmhafter_anteil(f):
        """Anteil der Zeit, die eGeMAPS als stimmhaft einstuft (Segmente pro s mal mittlere Segmentlänge)."""
        return f["VoicedSegmentsPerSec"] * f["MeanVoicedSegmentLengthSec"]
    return (
        SR,
        SMILE_F,
        als_wav,
        funktionale,
        llds,
        mit_raum,
        satz,
        st_nach_hz,
        stimmhafter_anteil,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Warum braucht man ein Standardset?

    Bis hierhin hast du in jeder Lektion selbst entschieden: Wie lang ist das Fenster? Welcher F0-Suchbereich?
    Jitter local oder RAP? Shimmer in Prozent oder dB? Pausen ab 150 oder 250 ms? Jede dieser Entscheidungen
    verändert die Zahl. Genau das ist in der Forschung passiert: Viele Gruppen haben \"Jitter\" oder
    \"Spektralneigung\" berichtet, aber jede mit einer **anderen Umsetzung**. Eyben und Kolleginnen (2016)
    schreiben, dass dadurch eine Flut von Parametern entstanden ist, die \"nicht immer auf ähnliche Weise
    extrahiert\" werden, und Ergebnisse zwischen Studien kaum vergleichbar sind.

    > **Alltagsbeispiel: das Standard-Blutbild.** Wenn deine Hausärztin ein kleines Blutbild bestellt, misst
    > jedes Labor dieselben Werte (Hämoglobin, Leukozyten, Thrombozyten, ...) mit festgelegten Verfahren und
    > Einheiten. Darum kann eine andere Ärztin den Befund lesen und mit dem vom letzten Jahr vergleichen.
    > Würde jedes Labor \"Blutwerte\" nach eigenem Geschmack auswählen und anders messen, wäre jeder Befund
    > eine Einzelanfertigung. **eGeMAPS ist das kleine Blutbild der Stimme.** Und wie beim Blutbild gilt:
    > Das Panel ist standardisiert, aber Probenentnahme, Transport und Gerät beeinflussen trotzdem das
    > Ergebnis (bei uns: Mikrofon, Raum, Sprechaufgabe).

    ### openSMILE und die Merkmalssets

    **openSMILE** (\"open-source Speech and Music Interpretation by Large-space Extraction\") ist ein
    Werkzeug, das aus Audio sehr viele Merkmale in einem Durchlauf berechnet (Eyben, Wöllmer & Schuller, 2010;
    Eyben et al., 2013). Welche Merkmale, steht in einer **Konfigurationsdatei**. Einige Konfigurationen sind
    berühmt geworden, weil sie in internationalen Wettbewerben als gemeinsame Grundlage (Baseline) dienten:

    | Set | Anzahl Merkmale | Idee | Quelle |
    |---|---|---|---|
    | IS09 (Emotion Challenge) | 384 | wenige LLDs mal viele Statistiken | Schuller, Steidl & Batliner (2009) |
    | ComParE | 6373 | \"Brute Force\": alles, was je geholfen hat, mal sehr viele Statistiken | Schuller et al. (2013) |
    | GeMAPS | 62 | **minimalistisch**, theoretisch begründet | Eyben et al. (2016) |
    | **eGeMAPS** (extended) | **88** | GeMAPS plus einige spektrale Merkmale (MFCC 1 bis 4, Spectral Flux, Formant-Bandbreiten, Leq) | Eyben et al. (2016) |

    Die Merkmale von GeMAPS wurden nach **drei Kriterien** ausgewählt (Eyben et al., 2016):

    1. Sie können **physiologische Veränderungen** der Stimmproduktion abbilden (zum Beispiel Anspannung,
       Erregung, Atmung).
    2. Sie haben sich in früheren Studien **bewährt** und lassen sich **automatisch** zuverlässig berechnen.
    3. Sie haben eine **theoretische Bedeutung**, man kann also erklären, was sie messen.

    Das ist der Gegenentwurf zu ComParE: lieber 88 Merkmale, die man versteht, als 6373, von denen man die
    meisten nicht interpretieren kann. Trotzdem lag eGeMAPS in den Vergleichen der Autoren \"im Verhältnis zu
    seiner Grösse\" erstaunlich nah an den grossen Sets.

    ## 2. Low-Level-Deskriptoren und Funktionale

    eGeMAPS rechnet in **zwei Stufen**:

    **Stufe 1: Low-Level-Deskriptoren (LLD).** Für jeden kurzen Rahmen (alle 10 ms) werden 25 Werte berechnet:
    F0, Lautheit, Jitter, Formanten und so weiter. Das sind Kurven über die Zeit, genau wie unsere RMS-Kurve
    (Lektion 6) oder F0-Kurve (Lektion 13). Technische Details: F0, Jitter, Shimmer, HNR und Formanten werden
    aus **60-ms-Rahmen** mit Gauss-Fenster berechnet (lang genug für tiefe Stimmen, Lektion 8), die spektralen
    Merkmale und die Lautheit aus **20-ms-Rahmen** mit Hamming-Fenster. Danach wird jede Kurve mit einem
    gleitenden Mittelwert über **3 Rahmen** geglättet (Kürzel `sma3`, ein einfacher Tiefpass, Lektion 10).

    **Stufe 2: Funktionale.** Eine Aufnahme von 10 Sekunden hat 1000 Rahmen. Für einen Klassifikator oder einen
    Gruppenvergleich braucht man aber **einen** Vektor pro Aufnahme. Darum wird jede LLD-Kurve mit Statistiken
    zusammengefasst: Mittelwert, Variationskoeffizient, Perzentile. Das nennt man **Funktionale** (englisch
    *functionals*): Funktionen, die eine ganze Kurve auf eine Zahl abbilden.

    > **Analogie: Wetterstation und Klimatabelle.** Eine Wetterstation misst alle 10 Minuten die Temperatur
    > (das sind die LLDs). In der Klimatabelle einer Stadt steht pro Monat aber nur: Mittelwert, wie stark es
    > schwankt, der typische kühle und der typische warme Tag (das sind die Funktionale). Die Klimatabelle ist
    > handlich und vergleichbar, aber aus ihr kannst du nicht mehr ablesen, **wann** das Gewitter war. Genauso
    > verliert ein Funktional die zeitliche Reihenfolge: Ob die Stimme am Anfang oder am Ende des Satzes
    > monoton wird, steht nicht mehr drin.

    **Zwei Kürzel, die du in jedem Merkmalsnamen findest:**

    - `nz` (*non-zero*): Das Funktional wird **nur über stimmhafte Rahmen** gerechnet. Stimmlose Rahmen haben
      bei F0, Jitter, HNR oder Formanten den Wert 0 und werden ausgelassen. Das ist das Gegenstück zu unserem
      NaN aus Lektion 13.
    - `V` und `UV`: dasselbe spektrale Merkmal, einmal über **stimmhafte** (*voiced*), einmal über
      **stimmlose** (*unvoiced*) Abschnitte gemittelt. `alphaRatioV` beschreibt also die Vokale,
      `alphaRatioUV` die Zischlaute, Bursts und Pausen.

    ### Demo A: Von der Kurve zur Zahl

    Wähle eine Stimme und einen LLD. Oben siehst du die LLD-Kurve (grau hinterlegt: Rahmen, die eGeMAPS als
    stimmhaft einstuft), darunter die Funktionale, die openSMILE daraus macht, und daneben dieselben Zahlen,
    von Hand aus der Kurve nachgerechnet.
    """)
    return


@app.cell
def _(mo):
    stimme_a = mo.ui.dropdown(
        ["normal", "monoton", "hauchig", "geflüstert", "sehr nah am Mikrofon (4-fach lauter)"],
        value="normal", label="Stimme")
    lld_a = mo.ui.dropdown(
        ["F0semitoneFrom27.5Hz_sma3nz", "Loudness_sma3", "jitterLocal_sma3nz", "shimmerLocaldB_sma3nz",
         "HNRdBACF_sma3nz", "F1frequency_sma3nz", "F2frequency_sma3nz", "alphaRatio_sma3",
         "hammarbergIndex_sma3", "logRelF0-H1-H2_sma3nz", "mfcc1_sma3", "spectralFlux_sma3"],
        value="F0semitoneFrom27.5Hz_sma3nz", label="LLD")
    mo.hstack([stimme_a, lld_a], justify="start")
    return lld_a, stimme_a


@app.cell
def _(als_wav, funktionale, lld_a, llds, mit_raum, mo, np, pd, plt, satz, stimme_a):
    _param = {
        "normal": dict(),
        "monoton": dict(ton_umfang=0.0),
        "hauchig": dict(hauch=0.3),
        "geflüstert": dict(gefluestert=True),
        "sehr nah am Mikrofon (4-fach lauter)": dict(),
    }[stimme_a.value]
    _x, _ = satz(**_param)
    if stimme_a.value.startswith("sehr nah"):
        _x = _x * 4
    _x = mit_raum(_x)
    _L = llds(_x)
    _F = funktionale(_x)
    _name = lld_a.value
    _kurve = _L[_name].values
    _t = _L.index.values
    _stimmhaft = _L["F0semitoneFrom27.5Hz_sma3nz"].values > 0
    _nz = _name.endswith("nz")
    _werte = _kurve[_kurve > 0] if _nz else _kurve

    _fig, _ax = plt.subplots(figsize=(11, 3.4))
    _ax.plot(_t, _kurve, color="tab:blue", lw=1)
    _ax.fill_between(_t, np.nanmin(_kurve), np.nanmax(_kurve), where=_stimmhaft, color="gray", alpha=0.15,
                     step="mid", label="stimmhaft laut eGeMAPS")
    if len(_werte):
        _ax.axhline(np.mean(_werte), color="tab:red", lw=1, label="Mittelwert" + (" (nur stimmhaft)" if _nz else ""))
        for _p, _ls in [(20, ":"), (80, ":")]:
            _ax.axhline(np.percentile(_werte, _p), color="tab:red", ls=_ls, lw=1)
    _ax.set_xlabel("Zeit (s)")
    _ax.set_ylabel(_name)
    _ax.legend(fontsize=8, loc="upper right")
    _ax.set_title(f"{stimme_a.value}: LLD-Kurve, rot = Mittelwert, gepunktet = 20. und 80. Perzentil")
    plt.tight_layout()

    _praefix = {
        "F0semitoneFrom27.5Hz_sma3nz": ["F0semitoneFrom27.5Hz_sma3nz_"],
        "Loudness_sma3": ["loudness_sma3_"],
        "alphaRatio_sma3": ["alphaRatioV_", "alphaRatioUV_"],
        "hammarbergIndex_sma3": ["hammarbergIndexV_", "hammarbergIndexUV_"],
        "mfcc1_sma3": ["mfcc1_sma3_", "mfcc1V_"],
        "spectralFlux_sma3": ["spectralFlux_sma3_", "spectralFluxV_", "spectralFluxUV_"],
    }.get(_name, [_name + "_"])
    _os = _F[[n for n in _F.index if any(n.startswith(p) for p in _praefix)]]
    _tab_os = pd.DataFrame({"openSMILE-Funktional": _os.index, "Wert": np.round(_os.values.astype(float), 3)})
    if len(_werte):
        _hand = pd.DataFrame({
            "von Hand": ["Mittelwert (amean)", "Variationskoeffizient (stddevNorm)", "20. Perzentil",
                         "50. Perzentil", "80. Perzentil", "Spanne 20 bis 80 (pctlrange0-2)",
                         "Anteil verwendeter Rahmen"],
            "Wert": np.round([np.mean(_werte), np.std(_werte) / np.mean(_werte), *np.percentile(_werte, [20, 50, 80]),
                              np.percentile(_werte, 80) - np.percentile(_werte, 20), len(_werte) / len(_kurve)], 3),
        })
    else:
        _hand = pd.DataFrame({"von Hand": ["keine stimmhaften Rahmen"], "Wert": [np.nan]})
    mo.vstack([_fig, mo.hstack([mo.ui.table(_tab_os, selection=None, pagination=False),
                                mo.ui.table(_hand, selection=None, pagination=False)], widths=[1, 1]),
               mo.audio(als_wav(_x))])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Probiere aus und beobachte:**

    - **Normal, F0:** Der Mittelwert liegt bei etwa 27 Halbtönen über 27,5 Hz. Zurückgerechnet sind das
      $27{,}5 \cdot 2^{27/12} \approx 131$ Hz, etwas über unserer Grundfrequenz von 125 Hz, weil die
      Satzmelodie die Stimme in den Akzenten anhebt. Deine Handrechnung trifft die openSMILE-Werte für
      Mittelwert, Variationskoeffizient und Perzentile fast exakt: Funktionale sind keine Magie, sondern
      einfache Statistik.
    - **Normal, F0, genauer hingeschaut:** Die Spanne vom 20. zum 80. Perzentil ist nur etwa 1,8 Halbtöne, der
      Variationskoeffizient aber etwa 0,16. Das entspräche einer Standardabweichung von gut 4 Halbtönen. Schau
      auf die Kurve: 1 bis 2 Prozent der Rahmen, meist an Zischlauten und Bursts, werden als stimmhaft mit
      rund 58 Halbtönen (etwa 800 Hz) eingestuft. Mittelwert und Standardabweichung sind **empfindlich gegen
      Ausreisser**, Perzentile nicht (Lektion 13: Fehlsprünge verfälschen die Variabilität).
    - **Monoton:** Die Perzentil-Spanne der F0 wird kleiner (etwa 1,2 statt 1,8 Halbtöne). Sie wird nicht
      null, weil die Deklination (langsames Absinken über den Satz) bleibt.
    - **Sehr nah am Mikrofon:** Dieselbe Stimme, nur lauter aufgenommen. Lautheit steigt stark, die F0-Werte
      bleiben fast gleich; der Variationskoeffizient steigt etwas (etwa 0,18 statt 0,16), weil ein paar
      Zischlaut-Rahmen mehr über die Stimmhaftigkeitsschwelle rutschen.
    - **Geflüstert, F0:** Fast keine stimmhaften Rahmen, aber **nicht null**. Die wenigen Rahmen ergeben einen
      F0-Mittelwert um 42 Halbtöne (rund 300 Hz). Dazu mehr in Abschnitt 5.
    - **Loudness:** kein `nz`, also über **alle** Rahmen, auch die Pausen. Längere Pausen senken die mittlere
      Lautheit, obwohl die Stimme gleich laut ist.

    ## 3. Die 25 LLDs: ein Wiedersehen mit dem ganzen Kurs

    Fast alles in eGeMAPS kennst du schon. Die Tabelle ordnet die 25 LLDs in die vier Gruppen von Eyben et al.
    (2016) und zeigt, wo wir sie behandelt haben.

    | Gruppe | LLD in eGeMAPS | Was es misst, in einfachen Worten | Lektion |
    |---|---|---|---|
    | Frequenz | **F0** in Halbtönen über 27,5 Hz | Tonhöhe der Stimme, logarithmisch wie das Ohr | 13, 16 |
    | Frequenz | **Jitter** (local) | Unregelmässigkeit der Periodendauer von Puls zu Puls | 15 |
    | Frequenz | **Formanten F1, F2, F3** (Frequenz) | Resonanzen des Vokaltrakts: Mundöffnung, Zungenlage | 14 |
    | Frequenz | **Bandbreiten F1, F2, F3** | Wie breit die Resonanz ist (gedämpft oder scharf) | 14 |
    | Energie | **Lautheit** (*loudness*) | wahrgenommene Lautstärke aus einem gehörgerechten Spektrum | 4, 6, 11 |
    | Energie | **Shimmer** (local, dB) | Unregelmässigkeit der Pulshöhe | 15 |
    | Energie | **HNR** (aus Autokorrelation) | Verhältnis von periodischem Anteil zu Rauschen | 15 |
    | Spektrum | **Alpha Ratio** | Energie 1 bis 5 kHz im Verhältnis zu 50 bis 1000 Hz, in dB | 10 |
    | Spektrum | **Hammarberg-Index** | stärkste Spitze 0 bis 2 kHz im Verhältnis zur stärksten 2 bis 5 kHz | 10 |
    | Spektrum | **Spektrale Steigung** 0 bis 500 Hz und 500 bis 1500 Hz | Neigung des log-Spektrums (Regressionsgerade) | 10 |
    | Spektrum | **H1 minus H2** | erste minus zweite Harmonische in dB: Hauch | 9, 15 |
    | Spektrum | **H1 minus A3** | erste Harmonische minus stärkste Harmonische nahe F3 | 9, 14 |
    | Spektrum | **Formant-Amplituden** F1, F2, F3 relativ zur F0-Harmonischen | wie stark die Resonanzen hervortreten | 14 |
    | Spektrum (nur e) | **MFCC 1 bis 4** | grobe Form der spektralen Hüllkurve | 12 |
    | Spektrum (nur e) | **Spectral Flux** | wie stark sich das Spektrum von Rahmen zu Rahmen ändert | 8, 9 |

    Ein paar dieser Grössen in Formeln, jeweils in Worten erklärt:

    **F0 in Halbtönen über 27,5 Hz:**

    $$F0_{\text{st}} = 12 \cdot \log_2\!\left(\frac{F0}{27{,}5\ \text{Hz}}\right), \qquad F0 = 27{,}5\ \text{Hz} \cdot 2^{F0_{\text{st}}/12}$$

    **In Worten:** Wie viele Klaviertasten liegt die Stimme über dem tiefsten Klavierton A (27,5 Hz)? Jede
    Verdopplung der Frequenz sind 12 Halbtöne (Lektion 13). 125 Hz sind etwa 26,2 Halbtöne, 220 Hz genau 36.

    **Alpha Ratio:**

    $$\alpha = 10 \cdot \log_{10}\!\left(\frac{E_{1\text{ bis }5\ \text{kHz}}}{E_{50\text{ bis }1000\ \text{Hz}}}\right)$$

    **In Worten:** Wie viel Energie steckt oben (1 bis 5 kHz) im Vergleich zu unten (bis 1 kHz)? Weil Sprache
    unten viel mehr Energie hat (minus 6 dB pro Oktave, Lektion 10), ist der Wert meist **negativ**. Wird die
    Stimme lauter und gespannter, gibt es mehr Obertöne, und der Wert steigt Richtung null (Patel et al.,
    2011). Der **Hammarberg-Index** misst dasselbe mit Spitzenwerten statt Summen (Hammarberg et al., 1980):
    Je grösser er ist, desto stärker fällt das Spektrum nach oben ab.

    **H1 minus H2:** Die Amplitude der ersten Harmonischen (bei F0) minus die der zweiten (bei 2·F0), in dB.
    Bei behauchter Stimme schliessen die Stimmlippen nicht ganz, der Puls wird weicher und der Grundton
    dominiert: H1 minus H2 wird grösser (Lektion 15). Damit das nicht von den Formanten verfälscht wird,
    korrigiert eGeMAPS die Harmonischen um den Einfluss der Formanten (Eyben et al., 2016).

    **Lautheit:** nicht einfach RMS (Lektion 6), sondern eine Schätzung der **wahrgenommenen** Lautstärke aus
    einem Spektrum in gehörgerechten Bändern (Lektion 11). Wichtig: Sie ist **nicht kalibriert**. Ohne
    bekannten Mikrofonabstand und Verstärkung ist sie eine relative Zahl, genau wie dBFS in Lektion 4.

    **Wie F0 gefunden wird:** nicht mit YIN oder Autokorrelation (Lektion 13), sondern mit **Subharmonic
    Summation** (SHS; Hermes, 1988). Die Idee: Für jeden Kandidaten F0 addiert man die Spektralenergie bei
    F0, 2·F0, 3·F0 und so weiter (mit abnehmendem Gewicht). Der Kandidat, bei dem die Summe am grössten ist,
    gewinnt; die Stärke des Gewinners wird zur **Stimmhaftigkeit**. Danach glättet ein Viterbi-Verfahren die
    Kurve, ähnlich wie das HMM bei pYIN (Lektion 13).

    ## 4. Die 88 Funktionale

    | Was | Welche Funktionale | Anzahl |
    |---|---|---|
    | F0 und Lautheit | Mittelwert, Variationskoeffizient, 20./50./80. Perzentil, Spanne 20 bis 80, mittlere Steigung und deren Streuung in steigenden und in fallenden Abschnitten | 2 × 10 = 20 |
    | Stimmqualität, Formanten, Spektrum in **stimmhaften** Abschnitten | Mittelwert und Variationskoeffizient für Jitter, Shimmer, HNR, H1 minus H2, H1 minus A3, F1 bis F3 (Frequenz, Bandbreite, Amplitude), Alpha Ratio, Hammarberg, 2 Steigungen, Spectral Flux, MFCC 1 bis 4 | 23 × 2 = 46 |
    | Spectral Flux und MFCC 1 bis 4 über **alle** Rahmen | Mittelwert und Variationskoeffizient | 5 × 2 = 10 |
    | Spektrum in **stimmlosen** Abschnitten | Mittelwert von Alpha Ratio, Hammarberg, 2 Steigungen, Spectral Flux | 5 |
    | **Zeitmasse** | Lautheitsgipfel pro Sekunde; stimmhafte Abschnitte pro Sekunde; mittlere Länge und Streuung der stimmhaften und der stimmlosen Abschnitte | 6 |
    | **Leq** | äquivalenter Dauerschallpegel (mittlere Energie in dB) | 1 |
    | | **Summe** | **88** |

    **Variationskoeffizient** (`stddevNorm`):

    $$\text{CV} = \frac{\sigma}{\mu}$$

    **In Worten:** Standardabweichung geteilt durch Mittelwert. Er sagt, wie stark eine Grösse **im Verhältnis
    zu ihrer eigenen Höhe** schwankt. Achtung bei der F0: eGeMAPS rechnet den CV auf der **Halbton-Skala über
    27,5 Hz**. Ein CV von 0,03 bei einem Mittelwert von 26 Halbtönen heisst eine Standardabweichung von etwa
    $0{,}03 \cdot 26 \approx 0{,}8$ Halbtönen. Das ist nicht dasselbe wie die F0-Standardabweichung in
    Halbtönen aus Lektion 13 und 16, und der CV hängt sogar vom willkürlichen Bezugston 27,5 Hz ab.

    **Die Zeitmasse sind eine Brücke zu Lektion 16 und 17:**

    - `loudnessPeaksPerSec`: Gipfel der Lautheitskurve pro Sekunde, eine grobe Silbenrate (wie unser
      Silbenzähler aus Lektion 16, aber **ohne** Stimmhaftigkeitsprüfung).
    - `VoicedSegmentsPerSec` und `MeanVoicedSegmentLengthSec`: zusammenhängende Abschnitte mit F0.
    - `MeanUnvoicedSegmentLength`: mittlere Länge der Abschnitte **ohne** F0. Das wird oft als \"Pausenmass\"
      benutzt, ist aber keines: Ein stimmloser Abschnitt kann eine Pause sein, aber auch ein s, ein f, eine
      Verschlusslücke vor p, t, k. eGeMAPS enthält **keine echte VAD** (Lektion 17). In der
      Konfigurationsdatei von openSMILE steht dazu sogar ein ehrlicher Kommentar der Entwickler: Das seien nur
      stimmlose Segmente, für echte Pausen müsse man sie mit Energie oder Lautheit kombinieren.

    ### Demo B: Was eGeMAPS an einer veränderten Stimme bemerkt

    Wir verändern **eine** Eigenschaft der Stimme und vergleichen ausgewählte Funktionale mit der normalen
    Stimme. Die letzte Spalte sagt, was wir aus den Lektionen 13 bis 17 erwarten würden.
    """)
    return


@app.cell
def _(mo):
    variante_b = mo.ui.dropdown(
        ["monoton (keine Satzmelodie)", "hauchig (viel Rauschen in der Quelle)", "jittrig und shimmrig",
         "tiefe Stimme (90 Hz)", "hohe Stimme (220 Hz)", "lange Pausen (1,2 s)", "nur lauter aufgenommen (4-fach)"],
        value="hauchig (viel Rauschen in der Quelle)", label="Veränderung")
    variante_b
    return (variante_b,)


@app.cell
def _(als_wav, funktionale, mit_raum, mo, np, pd, satz, st_nach_hz, variante_b):
    _p = {
        "monoton (keine Satzmelodie)": dict(ton_umfang=0.0),
        "hauchig (viel Rauschen in der Quelle)": dict(hauch=0.3),
        "jittrig und shimmrig": dict(jitter=0.02, shimmer=0.15),
        "tiefe Stimme (90 Hz)": dict(f0_basis=90.0),
        "hohe Stimme (220 Hz)": dict(f0_basis=220.0),
        "lange Pausen (1,2 s)": dict(pausendauer=1.2),
        "nur lauter aufgenommen (4-fach)": dict(),
    }[variante_b.value]
    _x0, _ = satz()
    _x1, _ = satz(**_p)
    if variante_b.value.startswith("nur lauter"):
        _x1 = _x1 * 4
    _f0 = funktionale(mit_raum(_x0))
    _f1 = funktionale(mit_raum(_x1))
    _zeilen = [
        ("F0 Mittelwert (in Hz zurückgerechnet)", "F0semitoneFrom27.5Hz_sma3nz_amean", "hz"),
        ("F0 Spanne 20. bis 80. Perzentil (Halbtöne)", "F0semitoneFrom27.5Hz_sma3nz_pctlrange0-2", ""),
        ("F0 Variationskoeffizient", "F0semitoneFrom27.5Hz_sma3nz_stddevNorm", ""),
        ("Lautheit Mittelwert", "loudness_sma3_amean", ""),
        ("Jitter local (Anteil)", "jitterLocal_sma3nz_amean", ""),
        ("Shimmer local (dB)", "shimmerLocaldB_sma3nz_amean", ""),
        ("HNR (dB)", "HNRdBACF_sma3nz_amean", ""),
        ("H1 minus H2 (dB)", "logRelF0-H1-H2_sma3nz_amean", ""),
        ("Alpha Ratio stimmhaft (dB)", "alphaRatioV_sma3nz_amean", ""),
        ("Hammarberg stimmhaft (dB)", "hammarbergIndexV_sma3nz_amean", ""),
        ("Lautheitsgipfel pro s", "loudnessPeaksPerSec", ""),
        ("mittlere stimmlose Abschnittslänge (s)", "MeanUnvoicedSegmentLength", ""),
        ("Leq (dB)", "equivalentSoundLevel_dBp", ""),
    ]
    _erwartung = {
        "monoton (keine Satzmelodie)": "F0-Spanne kleiner, Rest gleich",
        "hauchig (viel Rauschen in der Quelle)": "HNR runter, Alpha Ratio rauf (mehr Rauschen oben), Shimmer rauf (L15); bei echter Hauchstimme auch H1 minus H2 rauf",
        "jittrig und shimmrig": "Jitter und Shimmer rauf, HNR runter (L15)",
        "tiefe Stimme (90 Hz)": "F0 runter, sonst wenig; HNR kann bei tiefer F0 künstlich sinken",
        "hohe Stimme (220 Hz)": "F0 rauf; Formantwerte können zur Harmonischen gezogen werden (L14)",
        "lange Pausen (1,2 s)": "stimmlose Abschnitte länger, Lautheit im Mittel tiefer, Stimmqualität gleich",
        "nur lauter aufgenommen (4-fach)": "nur Lautheit und Leq sollten steigen (Leq um 12 dB); alles andere gleich?",
    }[variante_b.value]

    def _wert(f, key, art):
        v = float(f[key])
        return float(st_nach_hz(v)) if art == "hz" else v

    _tab = pd.DataFrame({
        "Merkmal": [z[0] for z in _zeilen],
        "normal": [round(_wert(_f0, k, a), 3) for _, k, a in _zeilen],
        variante_b.value: [round(_wert(_f1, k, a), 3) for _, k, a in _zeilen],
    })
    mo.vstack([
        mo.md(f"**Erwartung:** {_erwartung}"),
        mo.ui.table(_tab, selection=None, pagination=False),
        mo.hstack([mo.vstack([mo.md("normal"), mo.audio(als_wav(_x0))]),
                   mo.vstack([mo.md("verändert"), mo.audio(als_wav(_x1))])]),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Was du sehen solltest:**

    - **Hauchig:** HNR fällt deutlich (von etwa 6 auf unter 2 dB), Shimmer und sogar Jitter steigen (das
      Rauschen stört die Pulssuche), Alpha Ratio wird weniger negativ und der Hammarberg-Index kleiner, weil
      das Rauschen Energie in die hohen Frequenzen bringt. Das ist das Muster aus Lektion 15. H1 minus H2
      bleibt hier fast gleich: Unsere künstliche Hauchstimme fügt nur Rauschen dazu, macht den Puls aber nicht
      weicher. Bei echten behauchten Stimmen schliessen die Stimmlippen unvollständig, und H1 minus H2 steigt.
    - **Monoton:** Die F0-Spanne schrumpft, und **Jitter local fällt** von etwa 1,4 auf 0,2 Prozent. Die
      Satzmelodie selbst hatte Jitter local aufgebläht, weil sich die Periode von Puls zu Puls ändert, wenn die
      Tonhöhe gleitet (Lektion 15: genau dafür gibt es RAP und PPQ5).
    - **Jittrig und shimmrig:** Jitter (etwa 1,4 auf 2,4 Prozent) und Shimmer steigen, HNR sinkt mit, denn unregelmässige Perioden sind für
      die Autokorrelation \"weniger periodisch\" (Lektion 15). Merkmale messen also nie nur eine Ursache.
    - **Lange Pausen:** Die mittlere stimmlose Abschnittslänge steigt, aber **viel weniger**, als die Pausen
      gewachsen sind, weil sie mit vielen kurzen stimmlosen Abschnitten (Konsonanten, Verschlüsse) gemittelt
      wird. Die Lautheit im Mittel sinkt, obwohl die Stimme gleich ist.
    - **Nur lauter aufgenommen:** Leq steigt um 12 dB (Faktor 4 in der Amplitude, Lektion 4), die Lautheit
      mehr als verdoppelt sich, F0, Jitter, Shimmer und HNR bleiben praktisch gleich. Lautheit und Leq sagen
      also mindestens so viel über **Mikrofonabstand und Verstärkung** wie über die Stimme.
    - **Tiefe Stimme (90 Hz):** F0 runter, aber auch die HNR fällt (etwa 6 auf 4 dB), ohne dass die Quelle
      rauer wäre. Das untersuchen wir in Demo C.

    ## 5. Standardisiert heisst nicht fehlerfrei: Einstellungen und Grenzen

    Ein Standard legt die Einstellungen fest. Damit legt er auch fest, **wo** das Verfahren systematisch irrt.
    Die wichtigsten Stellen:

    **(a) Der F0-Suchbereich ist 55 bis 1000 Hz.** Eine Stimme unter 55 Hz (zum Beispiel Knarrstimme, *vocal
    fry*, oder eine sehr tiefe Männerstimme gegen Satzende) kann nicht richtig gefunden werden. In Lektion 13
    hast du gesehen, was dann passiert: Oktavfehler oder \"stimmlos\". Ein eigener *pitch floor* je Geschlecht,
    wie man ihn in Praat setzen würde, ist im Standard nicht vorgesehen.

    **(b) Die Stimmhaftigkeitsschwelle ist fest (0,7).** Was knapp darunter liegt (leise, behauchte,
    dysphone Stimmen), zählt als stimmlos und fällt aus allen `nz`-Funktionalen heraus. Was knapp darüber
    liegt (manche Zischlaute oder Rauschen), zählt plötzlich mit.

    **(c) Keine echte VAD.** Stimmlose Abschnitte mischen Pausen und stimmlose Laute (Abschnitt 4).

    **(d) Nullen statt \"nicht messbar\".** Findet eGeMAPS **keinen einzigen** stimmhaften Rahmen, gibt es für
    F0, Jitter, Shimmer, HNR und Formanten den Wert **0** aus, nicht NaN. In einer Tabelle sieht Jitter = 0
    aus wie eine perfekt regelmässige Stimme, und F1 = 0 Hz zieht jeden Gruppenmittelwert nach unten. Das ist
    genau der Fehler, vor dem wir seit Lektion 13 warnen: \"nicht messbar\" ist nicht \"null\".

    **(e) Keine Prüfung auf Flüstern.** Beim Flüstern ist die Quelle **Rauschen** an der leicht geöffneten
    Stimmritze, die Stimmlippen schwingen nicht (Quelle-Filter-Modell, Lektion 2). Trotzdem findet SHS in
    einzelnen Rahmen zufällig eine \"Periode\" über der Schwelle. Aus diesen wenigen Zufallsrahmen rechnet
    eGeMAPS F0, Jitter und HNR, und die Zahlen sehen aus wie eine **hohe, extrem raue Stimme**.

    **(f) Version und Implementierung.** GeMAPS v01a, v01b und eGeMAPS v02 unterscheiden sich in Details
    (Fehlerkorrekturen). Wer Werte vergleicht, muss die **Version** berichten.

    ### Demo C: Der F0-Suchbereich als unsichtbare Annahme

    Wir erzeugen denselben Satz mit verschiedenen Grundfrequenzen und vergleichen die wahre F0 mit dem
    Median, den eGeMAPS findet (zurückgerechnet in Hz), dazu den Anteil stimmhafter Zeit und die HNR. Die
    Kurve wird beim ersten Mal in einigen Sekunden berechnet. Die Satzmelodie ist hier ausgeschaltet.
    """)
    return


@app.cell
def _(mo):
    f0_c = mo.ui.slider(40, 300, value=60, step=5, label="wahre Grundfrequenz (Hz)", show_value=True)
    f0_c
    return (f0_c,)


@app.cell
def _(f0_c, funktionale, mit_raum, mo, np, plt, satz, st_nach_hz, stimmhafter_anteil):
    _gitter = np.arange(40, 305, 10)

    def _messen(f):
        _x, _ = satz(f0_basis=float(f), ton_umfang=0.0)
        _F = funktionale(mit_raum(_x))
        _anteil = float(stimmhafter_anteil(_F))
        _med = float(st_nach_hz(_F["F0semitoneFrom27.5Hz_sma3nz_percentile50.0"])) if _anteil > 0 else np.nan
        return _med, _anteil, float(_F["HNRdBACF_sma3nz_amean"])

    _kurve = np.array([_messen(f) for f in _gitter])
    _jetzt = _messen(f0_c.value)

    _fig, _ax = plt.subplots(1, 3, figsize=(12, 3.4))
    _ax[0].plot(_gitter, _gitter, "k--", lw=1, label="perfekt")
    _ax[0].plot(_gitter, _kurve[:, 0], "o-", color="tab:blue", ms=3, label="eGeMAPS Median")
    _ax[0].axvline(55, color="tab:red", ls=":", label="Suchgrenze 55 Hz")
    _ax[0].plot(f0_c.value, _jetzt[0], "o", color="tab:orange", ms=9)
    _ax[0].set_yscale("log")
    _ax[0].set_xlabel("wahre F0 (Hz)")
    _ax[0].set_ylabel("gemessene F0 (Hz, log)")
    _ax[0].legend(fontsize=7)
    _ax[1].plot(_gitter, _kurve[:, 1] * 100, "o-", color="tab:green", ms=3)
    _ax[1].plot(f0_c.value, _jetzt[1] * 100, "o", color="tab:orange", ms=9)
    _ax[1].axvline(55, color="tab:red", ls=":")
    _ax[1].set_xlabel("wahre F0 (Hz)")
    _ax[1].set_ylabel("stimmhafte Zeit (%)")
    _ax[2].plot(_gitter, _kurve[:, 2], "o-", color="tab:purple", ms=3)
    _ax[2].plot(f0_c.value, _jetzt[2], "o", color="tab:orange", ms=9)
    _ax[2].axvline(55, color="tab:red", ls=":")
    _ax[2].set_xlabel("wahre F0 (Hz)")
    _ax[2].set_ylabel("HNR (dB)")
    plt.tight_layout()
    mo.vstack([
        _fig,
        mo.md(f"**Wahre F0 {f0_c.value} Hz:** gemessen {_jetzt[0]:.0f} Hz, stimmhafte Zeit "
              f"{_jetzt[1] * 100:.0f} Prozent, HNR {_jetzt[2]:.1f} dB."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Was du sehen solltest:**

    - **Ab etwa 70 Hz** liegt die gemessene F0 knapp unter der Diagonale (etwa 5 Prozent tiefer, weil unser
      Satz eine Deklination von 2 Halbtönen eingebaut hat). Gut.
    - **Die HNR steigt mit der F0** von etwa 2 dB bei 70 Hz über etwa 7 dB bei 130 Hz bis etwa 14 dB bei
      300 Hz, obwohl unsere Quelle bei allen F0 gleich sauber ist. Im festen 60-ms-Fenster liegen bei tiefer
      F0 weniger Perioden, und die Messung wird schlechter (Lektion 8 und 15). Ein HNR-Unterschied zwischen
      Männern und Frauen kann also teilweise ein **Messeffekt** sein.
    - **Bei 60 Hz**, also noch **über** der Suchgrenze, gilt nur noch etwa 8 Prozent der Zeit als stimmhaft
      (statt rund 45). Bei **50 Hz** findet eGeMAPS gar nichts, bei **40 Hz** meldet es rund 700 Hz, einen
      Oberton. Das Werkzeug liefert immer eine Zahl, und nichts in der Ausgabe warnt dich. Eine Knarrstimme
      am Satzende oder eine sehr tiefe Männerstimme fällt damit still aus den `nz`-Merkmalen heraus.

    ### Demo D: Flüstern, Rauschen, Stille: Zahlen ohne Bedeutung
    """)
    return


@app.cell
def _(mo):
    quelle_d = mo.ui.radio(["stimmhaft", "geflüstert", "nur Lüftungsrauschen (niemand spricht)",
                            "digitale Stille"], value="geflüstert", label="Aufnahme", inline=True)
    quelle_d
    return (quelle_d,)


@app.cell
def _(SR, als_wav, funktionale, mit_raum, mo, np, pd, quelle_d, satz, st_nach_hz, stimmhafter_anteil):
    if quelle_d.value == "stimmhaft":
        _x = mit_raum(satz()[0])
    elif quelle_d.value == "geflüstert":
        _x = mit_raum(satz(gefluestert=True)[0])
    elif quelle_d.value.startswith("nur Lüftung"):
        _x = mit_raum(np.zeros(8 * SR), rausch_db=-30, art="Lüftung")
    else:
        _x = np.zeros(8 * SR)
    _F = funktionale(_x)
    _anteil = float(stimmhafter_anteil(_F))
    _zeilen = [
        ("stimmhafte Zeit (%)", _anteil * 100),
        ("F0 Mittelwert (Hz)", float(st_nach_hz(_F["F0semitoneFrom27.5Hz_sma3nz_amean"]))
         if _F["F0semitoneFrom27.5Hz_sma3nz_amean"] > 0 else 0.0),
        ("F0 roh in Halbtönen", float(_F["F0semitoneFrom27.5Hz_sma3nz_amean"])),
        ("Jitter local (Prozent)", float(_F["jitterLocal_sma3nz_amean"]) * 100),
        ("Shimmer local (dB)", float(_F["shimmerLocaldB_sma3nz_amean"])),
        ("HNR (dB)", float(_F["HNRdBACF_sma3nz_amean"])),
        ("F1 Mittelwert (Hz)", float(_F["F1frequency_sma3nz_amean"])),
        ("Lautheit Mittelwert", float(_F["loudness_sma3_amean"])),
        ("Lautheitsgipfel pro s", float(_F["loudnessPeaksPerSec"])),
        ("mittlere stimmlose Abschnittslänge (s)", float(_F["MeanUnvoicedSegmentLength"])),
    ]
    _tab = pd.DataFrame({"Merkmal": [z[0] for z in _zeilen], "eGeMAPS sagt": [round(z[1], 3) for z in _zeilen]})
    _warnung = ("**Plausibilitätsprüfung:** weniger als 5 Prozent stimmhafte Zeit. Stimmqualitäts- und F0-Werte "
                "sind hier **nicht messbar** und sollten als NaN behandelt werden."
                if _anteil < 0.05 else "**Plausibilitätsprüfung:** genug stimmhafte Zeit, Werte interpretierbar.")
    _inhalt = [mo.ui.table(_tab, selection=None, pagination=False), mo.md(_warnung)]
    if np.max(np.abs(_x)) > 0:
        _inhalt.append(mo.audio(als_wav(_x)))
    mo.vstack(_inhalt)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Was du sehen solltest:**

    - **Stimmhaft:** rund 50 Prozent stimmhafte Zeit, F0 um 130 Hz, Jitter um 1,4 Prozent (durch die
      Satzmelodie aufgebläht, siehe Demo B), HNR um 6 dB (unsere künstliche Stimme hat etwas Hauch).
    - **Geflüstert:** nur rund 1,5 Prozent \"stimmhafte\" Zeit, aber eGeMAPS meldet eine F0 um 300 Hz,
      Jitter um 6 Prozent und eine HNR um 2 dB. Nach den Grenzwerten aus Lektion 15 (Jitter über 1,04 Prozent)
      wäre das eine schwer gestörte, hohe Stimme. In Wahrheit gibt es **gar keine Stimmlippenschwingung**:
      Die Zahlen stammen aus wenigen Rauschrahmen, in denen SHS zufällig ein harmonisches Muster gefunden hat.
      Die Formanten (F1 um 850 Hz, höher als beim stimmhaften Satz, weil beim Flüstern die Stimmritze offen
      ist und der Vokaltrakt etwas anders koppelt) und die Lautheit sind dagegen sinnvoll, denn der **Filter** arbeitet beim
      Flüstern weiter.
    - **Nur Lüftungsrauschen:** Niemand spricht, und trotzdem meldet eGeMAPS über 11 Lautheitsgipfel pro
      Sekunde (mehr \"Silben\" als jeder Mensch spricht), eine Lautheit und Spektralwerte. F0, Jitter und
      Formanten sind **0**, und die \"mittlere stimmlose Abschnittslänge\" ist die ganze Aufnahme.
    - **Digitale Stille:** Alles, was eine Periode braucht, ist **0**, Leq ist minus 120 dB. Eine Null in
      der Tabelle heisst also \"nichts gefunden\", nicht \"gemessen und klein\".

    **Faustregel:** Vor jeder Statistik den stimmhaften Anteil prüfen. Liegt er sehr tief (hier: unter 5
    Prozent), werden alle `nz`-Merkmale auf NaN gesetzt und die Aufnahme wird als \"nicht anwendbar\"
    markiert, nicht als \"krank\" oder \"gesund\".

    ### Demo E: Die Zeitmasse von eGeMAPS sind keine Pausenmasse

    Wir verlängern die Pausen im Satz und vergleichen die **wahre** mittlere Pause mit
    `MeanUnvoicedSegmentLength`.
    """)
    return


@app.cell
def _(mo):
    pause_e = mo.ui.slider(0.2, 1.6, value=0.6, step=0.1, label="mittlere Pausendauer im Satz (s)",
                           show_value=True)
    pause_e
    return (pause_e,)


@app.cell
def _(funktionale, mit_raum, mo, np, pause_e, plt, satz):
    _werte = np.round(np.arange(0.2, 1.65, 0.2), 1)

    def _messen(p):
        _x, _pausen = satz(pausendauer=float(p))
        _F = funktionale(mit_raum(_x))
        return np.mean(_pausen), float(_F["MeanUnvoicedSegmentLength"]), float(_F["loudnessPeaksPerSec"])

    _kurve = np.array([_messen(p) for p in _werte])
    _jetzt = _messen(pause_e.value)
    _fig, _ax = plt.subplots(figsize=(6.5, 3.6))
    _ax.plot(_kurve[:, 0], _kurve[:, 0], "k--", lw=1, label="perfektes Pausenmass")
    _ax.plot(_kurve[:, 0], _kurve[:, 1], "o-", color="tab:blue", label="MeanUnvoicedSegmentLength")
    _ax.plot(_jetzt[0], _jetzt[1], "o", color="tab:orange", ms=10)
    _ax.set_xlabel("wahre mittlere Pause (s)")
    _ax.set_ylabel("Sekunden")
    _ax.legend(fontsize=8)
    plt.tight_layout()
    mo.vstack([_fig, mo.md(
        f"Wahre mittlere Pause: **{_jetzt[0]:.2f} s**. MeanUnvoicedSegmentLength: **{_jetzt[1]:.2f} s**. "
        f"Lautheitsgipfel pro s: {_jetzt[2]:.2f} (der Satz hat immer 30 Silben).")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Was du sehen solltest:** Die Kurve steigt, aber viel flacher als die Diagonale. Wenn die echten
    Pausen von etwa 0,25 auf 1,75 s wachsen (Faktor 7), steigt `MeanUnvoicedSegmentLength` nur von etwa
    0,13 auf 0,36 s. Auch wenn sich die echten Pausen verdreifachen, wächst `MeanUnvoicedSegmentLength` nur um einen Bruchteil, weil der Mittelwert
    über alle stimmlosen Abschnitte läuft, und die meisten davon sind kurze Konsonanten und Verschlüsse.
    Gleichzeitig sinken die Lautheitsgipfel pro Sekunde, obwohl die Person nicht weniger Silben spricht:
    Sie ist eine Art **Sprechrate** (Silben durch Gesamtzeit), keine Artikulationsrate (Lektion 16). Wer
    Pausen messen will, braucht die Werkzeuge aus Lektion 16 und 17.

    ## 6. Klinische Anwendung: eGeMAPS als Baseline in Biomarker-Studien

    **Warum eGeMAPS in der Klinik so beliebt ist.** Es ist frei verfügbar, schnell, gut dokumentiert und
    interpretierbar. Viele Studien zu Depression, Parkinson, Alzheimer oder Stimmstörungen berichten eGeMAPS
    als **Baseline**, also als einfache Vergleichsgrundlage für komplexere Modelle. Ein Beispiel: Haider, de la
    Fuente und Luz (2020) verglichen mehrere openSMILE-Sets für die Erkennung von Alzheimer-Demenz aus
    spontaner Sprache. eGeMAPS war mit 71 Prozent Genauigkeit einzeln das beste der Sets, die Kombination
    mehrerer Sets erreichte knapp 79 Prozent.

    **Die grosse Gefahr: viele Merkmale, wenige Personen.** Klinische Studien haben oft 20 bis 60 Personen.
    Bei 88 Merkmalen findet man **immer** einige, die in **dieser** Stichprobe zufällig zwischen den Gruppen
    unterscheiden. Wählt man diese Merkmale anhand **aller** Daten aus und prüft danach mit Kreuzvalidierung,
    hat das Modell die Testpersonen schon \"gesehen\". Vabalas et al. (2019) zeigten mit Simulationen, dass
    genau diese Merkmalsauswahl vor der Kreuzvalidierung die Ergebnisse stark nach oben verzerrt, und dass
    der Fehler bei kleinen Stichproben am grössten ist. Berisha et al. (2022) haben 77 Studien zur Erkennung
    von Demenz aus Sprache ausgewertet: Je **kleiner** die Stichprobe, desto **höher** die berichtete
    Genauigkeit. Eigentlich müsste es umgekehrt sein, denn mehr Daten machen ein Modell besser. Die Autoren
    erklären das mit Überanpassung (*overfitting*) und Publikationsbias. Berisha und Liss (2024) empfehlen
    deshalb wenige, **theoretisch begründete** und einzeln validierte Merkmale statt hochdimensionaler Sets.

    > **Analogie: die Lottozahlen von gestern.** Wenn du dir 88 Zahlenreihen anschaust und dann die zehn
    > aussuchst, die gestern \"gewonnen\" hätten, hast du ein perfektes System, für gestern. Für die nächste
    > Ziehung ist es wertlos. Merkmalsauswahl auf denselben Daten, auf denen man testet, ist genau das.

    **Mikrofon und Raum bleiben Störfaktoren.** Ein Standardset standardisiert die **Rechnung**, nicht die
    **Aufnahme**. Fahed et al. (2022) fanden zwischen Studiomikrofon und Smartphone gute Übereinstimmung für
    F0 und Jitter, aber systematische Abweichungen für HNR und Shimmer. Busquet, Efthymiou und Hildebrand
    (2024) zeigten, dass Geräte nah am Mund (Headset) die Amplitude überschätzen und entfernte Geräte (Laptop)
    sie unterschätzen und sogar die F0 verzerren können. Werden Patientinnen in der Klinik und Kontrollen zu
    Hause aufgenommen, misst eGeMAPS zuverlässig auch den **Raum** (Lektion 10, 17, 28).

    **Vorschau auf Lektion 20:** Selbst mit richtiger Merkmalsauswahl kann ein Modell lernen, **wer** spricht,
    statt **ob** jemand krank ist, wenn dieselbe Person in Training und Test vorkommt.

    ### Demo F: 88 Merkmale aus reinem Zufall

    Wir simulieren eine Studie, in der die Merkmale **reines Rauschen** sind: Es gibt **keinen** echten
    Unterschied zwischen den Gruppen, die richtige Genauigkeit ist also 50 Prozent (Münzwurf). Der
    Klassifikator ist ein einfacher \"nächster Gruppenmittelpunkt\" auf den 10 ausgewählten Merkmalen,
    geprüft mit 5-facher Kreuzvalidierung, 20 Wiederholungen.
    """)
    return


@app.cell
def _(mo):
    n_f = mo.ui.slider(10, 200, value=24, step=2, label="Personen (je Hälfte krank / gesund)", show_value=True)
    p_f = mo.ui.radio({"25 (nur eGeMAPS-LLD-Mittelwerte)": 25, "88 (eGeMAPS)": 88, "6373 (ComParE)": 6373},
                      value="88 (eGeMAPS)", label="Anzahl Merkmale", inline=True)
    k_f = mo.ui.slider(2, 20, value=10, step=1, label="ausgewählte Merkmale", show_value=True)
    innen_f = mo.ui.checkbox(value=False, label="Merkmalsauswahl INNERHALB jedes Trainings-Folds (richtig)")
    mo.vstack([mo.hstack([n_f, k_f]), p_f, innen_f])
    return innen_f, k_f, n_f, p_f


@app.cell
def _(innen_f, k_f, mo, n_f, np, p_f, plt):
    def _tstat(X, y):
        a, b = X[y == 1], X[y == 0]
        return np.abs(a.mean(0) - b.mean(0)) / np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b) + 1e-12)

    def _mittelpunkt(Xtr, ytr, Xte, yte):
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
        Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
        c1, c0 = Xtr[ytr == 1].mean(0), Xtr[ytr == 0].mean(0)
        pred = (((Xte - c1) ** 2).sum(1) < ((Xte - c0) ** 2).sum(1)).astype(int)
        return np.mean(pred == yte)

    def _studie(n, p, k, innen, rng, folds=5):
        X = rng.standard_normal((n, p))
        y = np.r_[np.ones(n // 2), np.zeros(n - n // 2)].astype(int)
        rng.shuffle(y)
        idx = rng.permutation(n)
        teile = np.array_split(idx, folds)
        if not innen:
            auswahl = np.argsort(_tstat(X, y))[-k:]
        acc = []
        for f in range(folds):
            te = teile[f]
            tr = np.setdiff1d(idx, te)
            s = np.argsort(_tstat(X[tr], y[tr]))[-k:] if innen else auswahl
            acc.append(_mittelpunkt(X[tr][:, s], y[tr], X[te][:, s], y[te]))
        return np.mean(acc)

    _rng = np.random.default_rng(42)
    _k = min(k_f.value, p_f.value)
    _acc = np.array([_studie(n_f.value, p_f.value, _k, innen_f.value, _rng) for _ in range(20)])
    _fig, _ax = plt.subplots(figsize=(7, 3.2))
    _ax.hist(_acc * 100, bins=np.arange(0, 102.5, 5), color="tab:red" if not innen_f.value else "tab:green",
             alpha=0.7)
    _ax.axvline(50, color="k", ls="--", lw=1, label="Wahrheit: 50 % (Zufall)")
    _ax.axvline(np.mean(_acc) * 100, color="tab:blue", lw=2, label=f"Mittel: {np.mean(_acc) * 100:.0f} %")
    _ax.set_xlabel("berichtete Genauigkeit (%)")
    _ax.set_ylabel("Anzahl simulierter Studien")
    _ax.legend(fontsize=8)
    plt.tight_layout()
    mo.vstack([_fig, mo.md(
        f"**{n_f.value} Personen, {p_f.value} Merkmale, {_k} ausgewählt, Auswahl "
        f"{'innerhalb der Folds' if innen_f.value else 'auf allen Daten vor der Kreuzvalidierung'}:** "
        f"mittlere \"Genauigkeit\" {np.mean(_acc) * 100:.0f} Prozent, beste der 20 Studien "
        f"{np.max(_acc) * 100:.0f} Prozent.")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Probiere aus und beobachte:**

    - **24 Personen, 88 Merkmale, Auswahl auf allen Daten:** im Mittel etwa 85 Prozent Genauigkeit aus reinem
      Rauschen. Eine solche Zahl würde in einem Abstract beeindrucken.
    - **6373 Merkmale (ComParE):** fast 100 Prozent. Je mehr Merkmale, desto mehr Zufallstreffer zur Auswahl.
    - **Personen auf 200 erhöhen:** Die Verzerrung schrumpft (etwa 62 Prozent), verschwindet aber nicht. Das ist das Muster aus
      Berisha et al. (2022): kleine Studien, hohe Zahlen.
    - **Häkchen \"innerhalb\" setzen:** Die Genauigkeit fällt auf etwa 50 Prozent, also auf die Wahrheit. Die
      Streuung zwischen den Studien bleibt bei kleinem n trotzdem gross: Einzelne der 20 Studien erreichen auch
      so über 70 Prozent, andere 25 Prozent, rein zufällig. Darum braucht es Konfidenzintervalle (Lektion 26).

    ## 7. Wichtige Zahlen und Faustregeln

    | Grösse | Wert |
    |---|---|
    | GeMAPS / eGeMAPS | 62 / 88 Funktionale; eGeMAPS hat 25 LLDs |
    | ComParE | 6373 Funktionale |
    | Rahmen | 60 ms (Gauss) für F0, Jitter, Shimmer, HNR, Formanten; 20 ms (Hamming) für Spektrum, Lautheit, MFCC; Schritt 10 ms |
    | Glättung | gleitender Mittelwert über 3 Rahmen (`sma3`) |
    | F0 | SHS (Hermes, 1988), Suchbereich 55 bis 1000 Hz, Halbtöne über 27,5 Hz |
    | Halbtöne zurück in Hz | $F0 = 27{,}5 \cdot 2^{\text{st}/12}$; 26 st ≈ 123 Hz, 36 st = 220 Hz |
    | `nz` | Funktional nur über stimmhafte Rahmen; ohne stimmhafte Rahmen Ausgabe 0 |
    | Plausibilität | stimmhafte Zeit = VoicedSegmentsPerSec × MeanVoicedSegmentLengthSec; in unseren Lesesätzen etwa 35 bis 50 Prozent, beim Flüstern fast 0 |
    | Faustregel Stichprobe | Merkmalsauswahl und Normalisierung immer nur auf Trainingsdaten, nie auf allen Daten |

    ## 8. Typische Fehler und Missverständnisse

    - **\"Standardisiert, also korrekt.\"** Der Standard legt die Rechnung fest, nicht die Gültigkeit für deine
      Stimmen, dein Mikrofon und deine Aufgabe.
    - **Nullen als Messwerte behandeln.** F0 = 0, Jitter = 0 oder F1 = 0 heisst \"nichts gefunden\". Vor der
      Statistik in NaN umwandeln.
    - **Flüster- oder Stille-Aufnahmen nicht aussortieren.** eGeMAPS liefert dann plausibel aussehende, aber
      bedeutungslose Stimmqualitätswerte.
    - **`MeanUnvoicedSegmentLength` als Pausenmass berichten.** Es mischt Pausen und stimmlose Laute.
    - **Den F0-Variationskoeffizienten als Monotonie-Mass in Halbtönen lesen.** Er ist ein CV auf einer Skala
      mit willkürlichem Nullpunkt (27,5 Hz) und reagiert stark auf einzelne Fehlrahmen. Robuster: die
      Perzentil-Spanne (`pctlrange0-2`).
    - **Lautheit oder Leq zwischen Aufnahmen vergleichen**, ohne Abstand und Verstärkung zu kennen.
    - **Alle 88 Merkmale in eine kleine Studie werfen** und die besten auf allen Daten auswählen.
    - **Version nicht berichten** (eGeMAPSv01a, v01b, v02 unterscheiden sich).

    ## 9. Bezug zu anderen Lektionen

    - **Lektion 2 und 5:** Rauschquelle beim Flüstern; erklärt, warum eGeMAPS dort Zufallszahlen liefert.
    - **Lektion 4 und 6:** Dezibel, Leq, warum Lautheit nicht absolut ist.
    - **Lektion 8 bis 12:** Fenster, Spektrum, Spektralneigung, Mel/Bark, MFCC.
    - **Lektion 13 bis 15:** F0, Halbtöne, Formanten, Jitter, Shimmer, HNR, jetzt alle in einem Set.
    - **Lektion 16 und 17:** Zeitmasse, Silbenrate, Pausen und VAD; eGeMAPS ersetzt sie nicht.
    - **Ausblick:** Lektion 19 (Praat und parselmouth: dieselben Merkmale mit anderer Implementierung),
      Lektion 20 (Datenlecks, sprecherunabhängige Aufteilung), Lektion 21 (Klassifikatoren auf
      Merkmalsvektoren), Lektion 26 (Statistik kleiner Stichproben), Lektion 28 (Aufnahmequalität).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 10. Übung: Funktionale selbst berechnen und eine Plausibilitätsprüfung bauen

    In `uebung["lld"]` liegen die eGeMAPS-LLDs eines Satzes (eine Zeile pro 10 ms), in `uebung["func"]` die
    88 Funktionale, die openSMILE daraus berechnet hat. In `uebung["tabelle"]` stehen die Funktionale von vier
    Aufnahmen (normal, hauchig, geflüstert, Stille).

    Schreibe vier Funktionen:

    1. `st_zu_hz(st)`: Halbtöne über 27,5 Hz in Hertz umrechnen.
    2. `meine_funktionale(kurve)`: Aus einer `nz`-Kurve (stimmlose Rahmen = 0) nur die stimmhaften Werte nehmen
       und ein Dictionary mit `amean`, `stddevNorm` (Standardabweichung durch Mittelwert, `np.std` ohne
       ddof), `p20`, `p50`, `p80` und `pctlrange` (p80 minus p20) zurückgeben.
    3. `stimmhaft_anteil(zeile)`: stimmhafter Zeitanteil aus `VoicedSegmentsPerSec` und
       `MeanVoicedSegmentLengthSec`.
    4. `bereinigen(zeile, min_anteil=0.05)`: Kopie der Zeile, in der **alle** Merkmale mit `sma3nz` im Namen
       auf `np.nan` gesetzt werden, wenn der stimmhafte Anteil unter `min_anteil` liegt.

    Die Zelle darunter vergleicht deine Funktionale mit openSMILE und zeigt die bereinigte Tabelle.

    **Fragen dazu:** (a) Stimmen deine Werte mit openSMILE überein? (b) Würde die einfache Regel \"setze NaN,
    wenn `VoicedSegmentsPerSec` gleich 0 ist\" die Flüster-Aufnahme erwischen? (c) Was passiert mit dem
    Mittelwert von Jitter über die vier Aufnahmen, mit und ohne Bereinigung?
    """)
    return


@app.cell
def _(funktionale, llds, mit_raum, np, pd, satz):
    _x, _ = satz(seed=3)
    _x = mit_raum(_x)
    _tab = pd.DataFrame({
        "normal": funktionale(_x),
        "hauchig": funktionale(mit_raum(satz(hauch=0.3, seed=3)[0])),
        "geflüstert": funktionale(mit_raum(satz(gefluestert=True, seed=3)[0])),
        "Stille": funktionale(np.zeros(16000 * 6)),
    }).T
    uebung = dict(lld=llds(_x), func=funktionale(_x), tabelle=_tab)
    return (uebung,)


@app.cell
def _(mo, np, pd, uebung):
    # DEINE LÖSUNG
    def st_zu_hz(st):
        return None  # hier ausfüllen

    def meine_funktionale(kurve):
        return None  # hier ausfüllen: dict mit amean, stddevNorm, p20, p50, p80, pctlrange

    def stimmhaft_anteil(zeile):
        return None  # hier ausfüllen

    def bereinigen(zeile, min_anteil=0.05):
        return None  # hier ausfüllen

    _ausgabe = []
    _mf = meine_funktionale(uebung["lld"]["F0semitoneFrom27.5Hz_sma3nz"].values)
    if _mf is not None:
        _os = uebung["func"]
        _vgl = pd.DataFrame({
            "Funktional": ["amean", "stddevNorm", "p20", "p50", "p80", "pctlrange"],
            "deine Rechnung": [_mf["amean"], _mf["stddevNorm"], _mf["p20"], _mf["p50"], _mf["p80"], _mf["pctlrange"]],
            "openSMILE": [_os[f"F0semitoneFrom27.5Hz_sma3nz_{n}"] for n in
                          ["amean", "stddevNorm", "percentile20.0", "percentile50.0", "percentile80.0", "pctlrange0-2"]],
        })
        _ausgabe.append(mo.ui.table(_vgl.round(4), selection=None, pagination=False))
        if st_zu_hz(26.0) is not None:
            _ausgabe.append(mo.md(f"Mittlere F0 in Hz: **{st_zu_hz(_mf['amean']):.1f} Hz**"))
    if stimmhaft_anteil(uebung["tabelle"].iloc[0]) is not None and bereinigen(uebung["tabelle"].iloc[0]) is not None:
        _sp = ["jitterLocal_sma3nz_amean", "HNRdBACF_sma3nz_amean", "F0semitoneFrom27.5Hz_sma3nz_amean"]
        _roh = uebung["tabelle"][_sp]
        _ber = pd.DataFrame([bereinigen(z) for _, z in uebung["tabelle"].iterrows()],
                            index=uebung["tabelle"].index)[_sp]
        _ant = pd.Series([stimmhaft_anteil(z) for _, z in uebung["tabelle"].iterrows()],
                         index=uebung["tabelle"].index, name="stimmhafter Anteil")
        _ausgabe += [mo.md("**Roh:**"), mo.ui.table(pd.concat([_ant, _roh], axis=1).round(3).reset_index(),
                                                       selection=None, pagination=False),
                     mo.md("**Bereinigt:**"), mo.ui.table(pd.concat([_ant, _ber], axis=1).round(3).reset_index(),
                                                           selection=None, pagination=False),
                     mo.md(f"Mittlerer Jitter über alle vier Aufnahmen: roh "
                           f"{np.mean(_roh.iloc[:, 0]) * 100:.2f} Prozent, bereinigt "
                           f"{np.nanmean(_ber.iloc[:, 0]) * 100:.2f} Prozent.")]
    mo.vstack(_ausgabe) if _ausgabe else mo.md("*Noch nicht ausgefüllt.*")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion({
        "Lösung anzeigen": mo.md(r"""
```python
def st_zu_hz(st):
    return 27.5 * 2 ** (np.asarray(st, dtype=float) / 12)

def meine_funktionale(kurve):
    w = kurve[kurve > 0]                 # nz: nur stimmhafte Rahmen
    p20, p50, p80 = np.percentile(w, [20, 50, 80])
    return dict(amean=np.mean(w), stddevNorm=np.std(w) / np.mean(w),
                p20=p20, p50=p50, p80=p80, pctlrange=p80 - p20)

def stimmhaft_anteil(zeile):
    return zeile["VoicedSegmentsPerSec"] * zeile["MeanVoicedSegmentLengthSec"]

def bereinigen(zeile, min_anteil=0.05):
    z = zeile.copy()
    if stimmhaft_anteil(z) < min_anteil:
        z[[n for n in z.index if "sma3nz" in n]] = np.nan
    return z
```

**(a)** Ja, bis auf Rundung in der vierten Nachkommastelle. openSMILE rechnet die Standardabweichung wie
`np.std` (durch n, nicht n minus 1) und die Perzentile mit linearer Interpolation. Die F0 liegt bei etwa
27,1 Halbtönen, also rund 132 Hz. Beachte: `stddevNorm` ist etwa 0,12, obwohl die Spanne 20 bis 80 nur
etwa 2 Halbtöne beträgt; die wenigen Ausreisser-Rahmen treiben die Standardabweichung.

**(b)** Nein. Beim Flüstern ist `VoicedSegmentsPerSec` **nicht** null (etwa 0,55 pro Sekunde), weil SHS in
einzelnen Rauschrahmen ein harmonisches Muster zu finden glaubt. Erst der **Anteil** (etwa 0,55 pro Sekunde
mal 0,03 s, also knapp 2 Prozent) zeigt, dass praktisch nichts stimmhaft ist. Nur die Stille hätte die
einfache Regel erwischt.

**(c)** Roh wird der Mittelwert von zwei Seiten verfälscht: Die Flüster-Aufnahme bringt einen hohen
Zufalls-Jitter (etwa 4 Prozent) hinein, die Stille eine 0, die so tut, als sei die Stimme perfekt. Hier
heben sich die beiden Fehler **zufällig fast auf** (roh etwa 2,02, bereinigt etwa 2,05 Prozent). Das ist
Glück, nicht Methode: Mit einer Flüster-Aufnahme mehr oder einer Stille weniger kippt das Ergebnis, und die
Streuung und jeder Einzelwert sind roh falsch. Bereinigt bleiben nur normal und hauchig übrig, und der
Mittelwert beschreibt wirklich schwingende Stimmlippen. Die
Schwelle von 5 Prozent ist eine pragmatische Wahl für diese Demo; in einer Studie legt man sie **vorher**
fest und berichtet sie.
""")
    })
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 11. Verständnisfragen

    Beantworte jede Frage **in eigenen Worten** und kopiere die Antworten danach in den Chat.

    **Frage 1.** Erkläre einem Kollegen ohne Technikhintergrund mit einer **eigenen** Analogie (nicht Blutbild
    und nicht Wetterstation), was ein Low-Level-Deskriptor und was ein Funktional ist und was beim Schritt vom
    einen zum anderen verloren geht. Warum macht ein festgelegtes Set wie eGeMAPS Studien vergleichbarer, und
    nenne eine Situation, in der zwei Studien **trotz** eGeMAPS nicht vergleichbar sind.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_1 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_1, mo.accordion({"Hinweis": mo.md(
        "Denk an etwas, das oft gemessen und dann zusammengefasst wird: Schritte pro Tag, Kontostand, "
        "Noten im Semester. Was weisst du nach der Zusammenfassung nicht mehr? Für die Vergleichbarkeit: Was "
        "legt eGeMAPS fest, und was legt es nicht fest (Mikrofon, Raum, Aufgabe, Version, Stimmen unter 55 Hz)?"
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Frage 2.** Eine Pilotstudie mit 24 Personen (12 mit Parkinson, 12 gesund) berechnet alle 88
    eGeMAPS-Merkmale, wählt die 10 mit dem grössten Gruppenunterschied aus und meldet danach mit
    Kreuzvalidierung 88 Prozent Genauigkeit. Warum ist diese Zahl wahrscheinlich zu optimistisch? Was würde
    passieren, wenn dieselbe Gruppe ComParE mit 6373 Merkmalen nähme? Und wie müsste man es richtig machen?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_2 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_2, mo.accordion({"Hinweis": mo.md(
        "Welche Daten haben bei der Merkmalsauswahl schon mitgeredet, bevor getestet wurde? Wie viele Merkmale "
        "unterscheiden bei 24 Personen rein zufällig zwischen zwei Gruppen, wenn man 88 oder 6373 anschaut? "
        "Spiele Demo F mit und ohne Häkchen. Was zeigt Berisha et al. (2022) über kleine Studien?"
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Frage 3.** Eine Person **flüstert** einen Text. eGeMAPS gibt aus: F0 etwa 300 Hz, Jitter 6 Prozent, HNR
    etwa 2 dB, `VoicedSegmentsPerSec` 0,4. Eine Kollegin schliesst: \"schwere Stimmstörung mit hoher, rauer
    Stimme\". Erkläre mit dem Quelle-Filter-Modell, warum diese Zahlen entstehen und warum der Schluss falsch
    ist. Welche eGeMAPS-Werte darf man beim Flüstern trotzdem sinnvoll lesen? Und bei völliger Stille gibt
    eGeMAPS F0 = 0 und Jitter = 0 aus: Warum ist das gefährlich, und was solltest du vor jeder Statistik tun?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_3 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_3, mo.accordion({"Hinweis": mo.md(
        "Welche Quelle arbeitet beim Flüstern (Lektion 2 und 5), und hat sie Perioden? Woraus rechnet eGeMAPS "
        "dann F0 und Jitter, wenn es doch ein paar \"stimmhafte\" Rahmen findet (Demo D)? Was macht der Filter "
        "beim Flüstern? Und: Ist \"nichts gefunden\" dasselbe wie \"null gemessen\"? Wie würde sich eine 0 auf "
        "einen Gruppenmittelwert auswirken?"
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Literatur

    - Berisha, V., Krantsevich, C., Stegmann, G., Hahn, S., & Liss, J. (2022). Are reported accuracies in the clinical speech machine learning literature overoptimistic? In *Proceedings of Interspeech 2022*. doi:10.21437/Interspeech.2022-691
    - Berisha, V., & Liss, J. M. (2024). Responsible development of clinical speech AI: Bridging the gap between clinical research and technology. *npj Digital Medicine, 7*, 208. doi:10.1038/s41746-024-01199-1
    - Busquet, F., Efthymiou, F., & Hildebrand, C. (2024; online 2023). Voice analytics in the wild: Validity and predictive accuracy of common audio-recording devices. *Behavior Research Methods, 56*(3), 2114 bis 2134. doi:10.3758/s13428-023-02139-9
    - Eyben, F., Scherer, K. R., Schuller, B. W., Sundberg, J., André, E., Busso, C., Devillers, L. Y., Epps, J., Laukka, P., Narayanan, S. S., & Truong, K. P. (2016). The Geneva Minimalistic Acoustic Parameter Set (GeMAPS) for voice research and affective computing. *IEEE Transactions on Affective Computing, 7*(2), 190 bis 202. doi:10.1109/TAFFC.2015.2457417
    - Eyben, F., Weninger, F., Gross, F., & Schuller, B. (2013). Recent developments in openSMILE, the Munich open-source multimedia feature extractor. In *Proceedings of the 21st ACM International Conference on Multimedia* (S. 835 bis 838). doi:10.1145/2502081.2502224
    - Eyben, F., Wöllmer, M., & Schuller, B. (2010). openSMILE: The Munich versatile and fast open-source audio feature extractor. In *Proceedings of the 18th ACM International Conference on Multimedia* (S. 1459 bis 1462). doi:10.1145/1873951.1874246
    - Fahed, V. S., Doheny, E. P., Busse, M., Hoblyn, J., & Lowery, M. M. (2022). Comparison of acoustic voice features derived from mobile devices and studio microphone recordings. *Journal of Voice*. doi:10.1016/j.jvoice.2022.10.006
    - Haider, F., de la Fuente, S., & Luz, S. (2020). An assessment of paralinguistic acoustic features for detection of Alzheimer's dementia in spontaneous speech. *IEEE Journal of Selected Topics in Signal Processing, 14*(2), 272 bis 281. doi:10.1109/JSTSP.2019.2955022
    - Hammarberg, B., Fritzell, B., Gauffin, J., Sundberg, J., & Wedin, L. (1980). Perceptual and acoustic correlates of abnormal voice qualities. *Acta Oto-Laryngologica, 90*(5 bis 6), 441 bis 451. doi:10.3109/00016488009131746
    - Hermes, D. J. (1988). Measurement of pitch by subharmonic summation. *Journal of the Acoustical Society of America, 83*(1), 257 bis 264. doi:10.1121/1.396427
    - Patel, S., Scherer, K. R., Björkner, E., & Sundberg, J. (2011). Mapping emotions into acoustic space: The role of voice production. *Biological Psychology, 87*(1), 93 bis 98. doi:10.1016/j.biopsycho.2011.02.010
    - Schuller, B., Steidl, S., & Batliner, A. (2009). The INTERSPEECH 2009 Emotion Challenge. In *Proceedings of Interspeech 2009* (S. 312 bis 315). Brighton.
    - Schuller, B., Steidl, S., Batliner, A., Vinciarelli, A., Scherer, K., Ringeval, F., Chetouani, M., et al. (2013). The INTERSPEECH 2013 Computational Paralinguistics Challenge: Social signals, conflict, emotion, autism. In *Proceedings of Interspeech 2013* (S. 148 bis 152). Lyon.
    - Vabalas, A., Gowen, E., Poliakoff, E., & Casson, A. J. (2019). Machine learning algorithm validation with a limited sample size. *PLoS ONE, 14*(11), e0224365. doi:10.1371/journal.pone.0224365
    - Software: audEERING (2024). *opensmile* Python-Paket (Merkmalsset `eGeMAPSv02`). https://github.com/audeering/opensmile-python
    """)
    return


if __name__ == "__main__":
    app.run()
