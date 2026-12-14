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
    from functools import lru_cache

    import librosa
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.io import wavfile
    from scipy.signal import butter, lfilter, sosfilt

    # Chrome kennt den WAV-Namen von Python 3.14 nicht. Ohne diese Zeile bleiben die Töne stumm.
    mimetypes.add_type("audio/wav", ".wav")

    return butter, io, lfilter, librosa, lru_cache, mo, np, plt, sosfilt, wavfile


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lektion 17: Voice Activity Detection (VAD)

    *Modul 3: Sprachmerkmale*

    **Rückblick:** In Lektion 16 haben wir Sprechrate, Artikulationsrate und Pausen gemessen. Die Pausen haben
    wir mit einer einfachen Regel gefunden: Ein Rahmen ist \"still\", wenn seine Energie mehr als 25 dB unter dem
    lautesten Rahmen liegt, und eine Pause muss mindestens 250 ms dauern.

    Diese Regel funktioniert in einer ruhigen Aufnahme. Heute fragen wir: Was passiert, wenn im Raum eine
    Lüftung rauscht, jemand an die Tür klopft oder die Person flüstert? Die Aufgabe, **Sprache von
    Nicht-Sprache zu trennen**, heisst **Voice Activity Detection**, kurz **VAD**. Sie ist der unscheinbare
    erste Schritt fast jeder Sprachpipeline, und ihre Fehler wandern in jedes Pausenmass weiter.

    ## Lernziele

    Nach dieser Lektion kannst du

    1. in eigenen Worten erklären, was eine VAD entscheidet und welche **zwei Fehlerarten** sie machen kann
       (verpasste Sprache und Fehlalarm), und warum man nie beide gleichzeitig auf null bringt,
    2. erklären, warum die **feste Energie-Schwelle** aus Lektion 16 bei Raumrauschen scheitert, und was eine
       **adaptive** Schwelle mit Rauschschätzung und Nulldurchgangsrate verbessert (Rabiner & Sambur, 1975),
    3. die Idee der **statistischen VAD** nach Sohn, Kim und Sung (1999) beschreiben: pro Frequenz fragen,
       ob \"Sprache plus Rauschen\" die Messung besser erklärt als \"nur Rauschen\",
    4. erklären, was die **Nachlaufzeit (Hangover)** tut, warum sie für Spracherkennung hilft und warum sie
       **Pausenmessungen verfälscht**,
    5. begründen, warum eine **energie- oder spektralbasierte** VAD Flüstern erkennt, eine **F0-basierte**
       Stimmhaftigkeitsprüfung aber nicht (Quelle-Filter-Modell, Lektion 2),
    6. einschätzen, wie VAD-Fehler klinische Pausenmasse bei Parkinson, ALS oder Alzheimer **systematisch**
       verzerren können (Green, Beukelman & Ball, 2004; Barnett et al., 2020).
    """)
    return


@app.cell
def _(butter, io, lfilter, librosa, lru_cache, np, sosfilt, wavfile):
    SR = 16000
    FENSTER = 0.025
    SCHRITT = 0.010
    VOKALE = {
        "a": (730, 1090, 2440),
        "e": (530, 1840, 2480),
        "i": (270, 2290, 3010),
        "o": (570, 840, 2410),
        "u": (300, 870, 2240),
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


    _SOS_S = butter(4, [3500, 7000], btype="bandpass", fs=SR, output="sos")
    _SOS_LUFT = butter(2, 300, btype="lowpass", fs=SR, output="sos")


    @lru_cache(maxsize=32)
    def satz(n_silben=36, n_pausen=5, pausendauer=0.6, gefluestert=False, seed=0):
        """Künstlicher Satz (wie Lektion 16): Silben aus Konsonant plus Vokal, dazwischen stille Pausen.
        Gibt das saubere Signal und die wahren Sprechabschnitte (Start, Ende) in Sekunden zurück."""
        rng = np.random.default_rng(seed)
        vorlauf = 0.6
        stuecke = [np.zeros(int(vorlauf * SR))]
        t = vorlauf
        abschnitte, start = [], vorlauf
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
                f0 = 125 * 2 ** ((-2 * (t / 10) + 1.5 * np.sin(np.pi * tv / tv[-1]) * akzent) / 12)
                phase = np.cumsum(f0 / SR)
                quelle = np.diff(np.floor(phase), prepend=0).astype(float)
                quelle = lfilter([1], [1, -0.95], quelle) + 0.02 * rausch_q
            v = quelle
            for fm in VOKALE[vokal]:
                v = resonanz(v, fm)
            v = v / np.max(np.abs(v)) * rng.uniform(0.6, 1.0) * np.clip(np.sin(np.pi * tv / tv[-1]), 0, None) ** 0.6
            teile.append(v)
            silbe = np.concatenate(teile)
            stuecke.append(silbe)
            t += len(silbe) / SR
            if k in pausen_nach:
                abschnitte.append((start, t))
                d = pausendauer * (1 + 0.5 * rng.uniform(-1, 1))
                stuecke.append(np.zeros(int(d * SR)))
                t += d
                start = t
        abschnitte.append((start, t))
        stuecke.append(np.zeros(int(0.6 * SR)))
        x = np.concatenate(stuecke)
        if gefluestert:
            x = x * 0.25   # Flüstern ist deutlich leiser
        return x, tuple(abschnitte)


    def rauschen(n, art, rng):
        if art == "weiss":
            return rng.standard_normal(n)
        if art == "Lüftung (tief)":
            r = sosfilt(_SOS_LUFT, rng.standard_normal(n))
            return r / np.std(r)
        if art == "Klopfen":
            r = 0.05 * rng.standard_normal(n)
            for pos in rng.uniform(0.2, n / SR - 0.2, size=int(n / SR / 1.2)):
                i = int(pos * SR)
                m = int(0.04 * SR)
                r[i:i + m] += 6 * rng.standard_normal(m) * np.exp(-np.arange(m) / (0.008 * SR))
            return r / np.std(r)
        raise ValueError(art)


    def mischen(x, abschnitte, snr_db, art, seed=1):
        """Rauschen so dazugeben, dass das Verhältnis Sprachleistung zu Rauschleistung snr_db beträgt."""
        rng = np.random.default_rng(seed)
        aktiv = wahrheit_samples(len(x), abschnitte)
        p_s = np.mean(x[aktiv] ** 2)
        r = rauschen(len(x), art, rng)
        r = r / np.sqrt(np.mean(r ** 2)) * np.sqrt(p_s / 10 ** (snr_db / 10))
        return x + r


    def wahrheit_samples(n, abschnitte):
        m = np.zeros(n, bool)
        for a, b in abschnitte:
            m[int(a * SR):int(b * SR)] = True
        return m


    def rahmen(x, sr=SR, fenster=FENSTER, schritt=SCHRITT):
        n, h = int(fenster * sr), int(schritt * sr)
        anz = 1 + (len(x) - n) // h
        idx = np.arange(n)[None, :] + h * np.arange(anz)[:, None]
        t = (np.arange(anz) * h + n / 2) / sr
        return t, x[idx]


    def wahrheit_rahmen(t, abschnitte):
        w = np.zeros(len(t), bool)
        for a, b in abschnitte:
            w |= (t >= a) & (t < b)
        return w


    def energie_db(x):
        t, R = rahmen(x)
        w = np.hanning(R.shape[1])
        rms = np.sqrt(np.sum((R * w) ** 2, axis=1) / np.sum(w ** 2))
        return t, 20 * np.log10(rms + 1e-10)


    def zcr(x):
        t, R = rahmen(x)
        return t, np.mean(np.abs(np.diff(np.sign(R), axis=1)) > 0, axis=1)


    def vad_fest(x, unter_max_db=25.0):
        """Lektion 16: Schwelle relativ zum lautesten Rahmen."""
        t, I = energie_db(x)
        s = np.quantile(I, 0.99) - unter_max_db
        return t, I > s, I, s


    def vad_adaptiv(x, abstand_db=8.0):
        """Rauschboden schätzen (10. Perzentil der Energie) und Schwelle darüberlegen.
        Zusätzlich: Rahmen mit hoher Nulldurchgangsrate und etwas Energie zählen als Sprache (s, f, Flüstern)."""
        t, I = energie_db(x)
        _, Z = zcr(x)
        boden = np.percentile(I, 10)
        z_boden = np.median(Z[I < boden + 3])
        laut = I > boden + abstand_db
        zisch = (Z > z_boden + 0.15) & (I > boden + abstand_db / 2)
        return t, laut | zisch, I, boden + abstand_db


    def vad_sohn(x, eta=0.3, alpha=0.9, beta=0.99, n_init=0.25):
        """Statistische VAD nach Sohn, Kim & Sung (1999), vereinfacht.
        Pro Frequenz: Wie viel wahrscheinlicher ist 'Sprache plus Rauschen' als 'nur Rauschen'?"""
        t, R = rahmen(x)
        w = np.hanning(R.shape[1])
        P = np.abs(np.fft.rfft(R * w, n=512, axis=1)) ** 2
        k0 = max(int(n_init / SCHRITT), 1)
        lam = P[:k0].mean(axis=0) + 1e-12
        A2 = np.zeros(P.shape[1])
        llr = np.zeros(len(t))
        for i in range(len(t)):
            gamma = np.minimum(P[i] / lam, 1e4)
            xi = alpha * A2 / lam + (1 - alpha) * np.maximum(gamma - 1, 0)
            xi = np.maximum(xi, 1e-3)
            llr[i] = np.mean(gamma * xi / (1 + xi) - np.log1p(xi))
            G = xi / (1 + xi)
            A2 = G ** 2 * P[i]
            if llr[i] < eta:
                lam = beta * lam + (1 - beta) * P[i]
        return t, llr > eta, llr, eta


    @lru_cache(maxsize=16)
    def _f0_cache(schluessel, sr):
        x = np.frombuffer(schluessel, dtype=np.float64)
        f0, _, _ = librosa.pyin(x, fmin=60, fmax=400, sr=sr, frame_length=1024, hop_length=160)
        return librosa.times_like(f0, sr=sr, hop_length=160), f0


    def vad_f0(x):
        """'Stimmhaft = Sprache': Ein Rahmen zählt nur, wenn pYIN dort eine F0 findet (Lektion 13)."""
        tf, f0 = _f0_cache(np.asarray(x, dtype=np.float64).tobytes(), SR)
        t, _ = rahmen(x)
        k = np.clip(np.searchsorted(tf, t), 0, len(tf) - 1)
        return t, ~np.isnan(f0[k])


    def hangover(v, n_rahmen):
        """Nachlaufzeit: Nach jedem Sprach-Rahmen bleibt die Entscheidung noch n_rahmen lang auf 'Sprache'."""
        aus = v.copy()
        zaehler = 0
        for i in range(len(v)):
            if v[i]:
                zaehler = n_rahmen
            elif zaehler > 0:
                aus[i] = True
                zaehler -= 1
        return aus


    def fehlerraten(v, wahr):
        verpasst = np.mean(~v[wahr]) * 100
        fehlalarm = np.mean(v[~wahr]) * 100
        return verpasst, fehlalarm


    def pausen_aus_vad(t, v, min_pause=0.25):
        if not v.any():
            return []
        erst, letzt = np.argmax(v), len(v) - 1 - np.argmax(v[::-1])
        pausen, start = [], None
        for i in range(erst, letzt + 1):
            if not v[i] and start is None:
                start = i
            if v[i] and start is not None:
                d = (i - start) * SCHRITT
                if d >= min_pause:
                    pausen.append(d)
                start = None
        return pausen


    def pausenmasse(t, v, min_pause=0.25):
        p = pausen_aus_vad(t, v, min_pause)
        if not v.any():
            return 0, np.nan, np.nan
        erst, letzt = np.argmax(v), len(v) - 1 - np.argmax(v[::-1])
        dauer = (letzt - erst + 1) * SCHRITT
        return len(p), (np.mean(p) * 1000 if p else np.nan), sum(p) / dauer * 100


    def pausen_wahr(abschnitte, min_pause=0.25):
        p = [abschnitte[i + 1][0] - abschnitte[i][1] for i in range(len(abschnitte) - 1)]
        p = [d for d in p if d >= min_pause]
        dauer = abschnitte[-1][1] - abschnitte[0][0]
        return len(p), (np.mean(p) * 1000 if p else np.nan), sum(p) / dauer * 100
    return (
        SCHRITT,
        SR,
        als_wav,
        energie_db,
        fehlerraten,
        hangover,
        mischen,
        pausen_wahr,
        pausenmasse,
        rauschen,
        satz,
        vad_adaptiv,
        vad_f0,
        vad_fest,
        vad_sohn,
        wahrheit_rahmen,
        wahrheit_samples,
        zcr,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Was ist VAD, und warum ist sie so wichtig?

    Eine VAD schaut sich jeden kurzen Rahmen (hier 25 ms, Schritt 10 ms, wie in Lektion 8) an und entscheidet
    nur eines: **Sprache: ja oder nein?** Am Ende steht eine Folge von Nullen und Einsen.

    > **Alltagsbeispiele:** In einer Videokonferenz leuchtet dein Rahmen auf, sobald du sprichst, und das
    > Programm unterdrückt Tastaturgeklapper. Beim Handytelefonat wird in deinen Sprechpausen fast nichts
    > übertragen, um Funkkapazität zu sparen; der Empfänger hört stattdessen künstlich erzeugtes, leises
    > \"Komfortrauschen\", damit die Leitung nicht tot wirkt (ITU-T G.729 Anhang B; Benyassine et al., 1997).
    > Dein Sprachassistent schickt nur die Abschnitte mit Sprache an die Spracherkennung.

    > **Analogie: der Bewegungsmelder im Treppenhaus.** Ein Bewegungsmelder soll das Licht einschalten, wenn
    > jemand da ist, und sonst nicht.
    >
    > - Er kann **jemanden übersehen**, der sich nur wenig bewegt (eine leise Person): das Licht bleibt aus.
    >   Bei der VAD heisst das **verpasste Sprache** (englisch *miss* oder *front-end clipping*, wenn der
    >   Wortanfang abgeschnitten wird).
    > - Er kann **ohne Grund anspringen**, weil ein Vorhang im Wind flattert oder eine Katze vorbeiläuft:
    >   **Fehlalarm** (englisch *false alarm*), also Lärm, der als Sprache gilt.
    > - Stellst du ihn **empfindlicher** ein, übersieht er weniger Menschen, springt aber öfter beim Vorhang
    >   an. Stellst du ihn **unempfindlicher** ein, ist es umgekehrt. Beide Fehler gleichzeitig auf null
    >   bringt keine Einstellung.
    > - Damit das Licht nicht mitten im Schritt ausgeht, hat er eine **Nachlaufzeit**: Nach der letzten
    >   Bewegung bleibt das Licht noch eine Weile an. Genau das ist der **Hangover** einer VAD (Abschnitt 5).

    ### Die zwei Fehlerarten und ihre Folgen für Lektion 16

    | Fehler | Was passiert | Folge für die Pausenmasse |
    |---|---|---|
    | **Verpasste Sprache** | leise Silbe, schwacher Konsonant oder Wortende gilt als Stille | zu viele oder zu lange Pausen, Pausenanteil zu hoch, Artikulationsrate zu hoch (weniger Sprechzeit für gleich viele Silben) |
    | **Fehlalarm** | Lüftung, Klopfen, Atmen, Stimme der Interviewerin gilt als Sprache | Pausen verschwinden oder werden kürzer, Pausenanteil zu niedrig, Artikulationsrate zu niedrig |

    Die **Sprechrate** (Silben durch Gesamtzeit) ist am wenigsten betroffen, solange Anfang und Ende der
    Aufnahme stimmen. Alles, was die Zeit in \"Sprechen\" und \"Pause\" **aufteilt**, hängt direkt an der VAD.

    Gemessen wird die Güte einer VAD meist mit zwei Prozentzahlen, die wir in allen Demos zeigen:

    - **Verpasst (%)**: Anteil der echten Sprach-Rahmen, die die VAD als Stille markiert.
    - **Fehlalarm (%)**: Anteil der echten Stille-Rahmen, die die VAD als Sprache markiert.

    ## 2. Stufe 1: die feste Energie-Schwelle (Lektion 16) im Lärm

    Die Regel aus Lektion 16 setzt die Schwelle **relativ zum lautesten Rahmen** (lautester Wert minus 25 dB).
    Das klappt, solange die Stille wirklich still ist. Wie laut das Rauschen im Vergleich zur Sprache ist,
    beschreibt das **Signal-Rausch-Verhältnis** (SNR, englisch *signal-to-noise ratio*):

    $$\text{SNR} = 10 \cdot \log_{10}\!\left(\frac{P_{\text{Sprache}}}{P_{\text{Rauschen}}}\right) \text{ dB}$$

    **In Worten:** Teile die mittlere Leistung der Sprache durch die mittlere Leistung des Rauschens und rechne
    das in Dezibel um (Lektion 4). 30 dB heisst: Die Sprache ist 1000-mal stärker als das Rauschen. 0 dB heisst:
    beide sind gleich stark. Rabiner und Sambur (1975) schrieben über ihren Energie-Detektor, dass er bei einem
    SNR von etwa **30 dB oder besser** zuverlässig arbeitet. Eine Klinik mit Lüftung liegt oft deutlich darunter.

    **Warum scheitert die feste Schwelle?** Liegt der Rauschboden **höher als** \"lautester Wert minus 25 dB\",
    dann ist **jeder** Rahmen über der Schwelle, auch jede Pause. Die VAD sagt durchgehend \"Sprache\", und die
    Pausenmessung findet null Pausen. Die Person hat sich nicht verändert, nur der Raum.

    ### Demo A: Die Regel aus Lektion 16 im Lärm

    Ein künstlicher Satz (36 Silben, 5 eingebaute Pausen) wie in Lektion 16. Grün hinterlegt: wo wirklich
    gesprochen wird. Unten die Energie-Kontur mit der festen Schwelle (rot) und die Entscheidung der VAD
    (blauer Balken).
    """)
    return


@app.cell
def _(mo):
    snr_a = mo.ui.slider(0, 40, value=30, step=1, label="SNR (dB)", show_value=True)
    art_a = mo.ui.radio(["weiss", "Lüftung (tief)", "Klopfen"], value="weiss", label="Rauschart", inline=True)
    mo.vstack([snr_a, art_a])
    return art_a, snr_a


@app.cell
def _(
    SR,
    als_wav,
    art_a,
    fehlerraten,
    mischen,
    mo,
    np,
    pausen_wahr,
    pausenmasse,
    plt,
    satz,
    snr_a,
    vad_fest,
    wahrheit_rahmen,
):
    _x, _ab = satz(seed=4)
    _y = mischen(_x, _ab, snr_a.value, art_a.value)
    _t, _v, _I, _s = vad_fest(_y)
    _w = wahrheit_rahmen(_t, _ab)
    _m, _fa = fehlerraten(_v, _w)

    _fig, _ax = plt.subplots(2, 1, figsize=(11, 5.2), sharex=True)
    _ax[0].plot(np.arange(len(_y)) / SR, _y, color="gray", lw=0.4)
    for _a, _b in _ab:
        _ax[0].axvspan(_a, _b, color="tab:green", alpha=0.15)
    _ax[0].set_title("Signal mit Rauschen, grün = wahre Sprache")
    _ax[1].plot(_t, _I, color="tab:blue", lw=1)
    _ax[1].axhline(_s, color="tab:red", ls="--", lw=1, label="feste Schwelle (lautester Wert minus 25 dB)")
    _unten = np.min(_I) - 3
    _ax[1].fill_between(_t, _unten - 6, _unten - 6 + 4 * _v, color="tab:blue", step="mid", alpha=0.6,
                        label="VAD sagt: Sprache")
    _ax[1].set_ylabel("Energie (dB)")
    _ax[1].set_xlabel("Zeit (s)")
    _ax[1].legend(fontsize=8, loc="lower right")
    plt.tight_layout()

    _nw, _dw, _pw = pausen_wahr(_ab)
    _ng, _dg, _pg = pausenmasse(_t, _v)

    def _f(v, n=0):
        return "n. b." if np.isnan(v) else f"{v:.{n}f}"

    mo.vstack([
        _fig,
        mo.md(
            f"**Verpasst:** {_m:.1f} Prozent. **Fehlalarm:** {_fa:.1f} Prozent.\n\n"
            "| Pausen ab 250 ms | wahr | gemessen |\n|---|---|---|\n"
            f"| Anzahl | {_nw} | {_ng} |\n"
            f"| mittlere Dauer (ms) | {_f(_dw)} | {_f(_dg)} |\n"
            f"| Pausenanteil (%) | {_pw:.1f} | {_f(_pg, 1)} |\n"
        ),
        mo.audio(als_wav(_y)),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Probiere aus und beobachte:**

    - **Weiss, 30 dB:** Die Pausen werden gefunden. Verpasst sind trotzdem gut 25 Prozent der Sprach-Rahmen:
      Das sind vor allem die **Verschlusslücken** vor p, t, k (Lektion 9) und die leisen Ein- und
      Ausschwingphasen der Vokale. Sie gehören zur Sprache, sind aber still. Für die Pausenmessung stört das
      nicht, weil sie kürzer als 250 ms sind.
    - **Weiss, SNR auf 10 dB:** Plötzlich ist alles \"Sprache\", Fehlalarm 100 Prozent, null Pausen.
    - **Lüftung (tief), 20 dB:** Schon hier kippt die Regel. Tiefes Rauschen trägt viel Energie, obwohl man
      es kaum als störend empfindet.
    - **Klopfen:** Jeder Schlag ist laut und kurz. Fällt er in eine Pause, wird die Pause zerteilt oder
      verkürzt.

    ## 3. Stufe 2: adaptive Schwelle und Nulldurchgangsrate

    **Idee 1: Den Rauschboden schätzen, statt das Maximum zu nehmen.** Die Schwelle soll nicht \"25 dB unter
    dem Lautesten\" liegen, sondern \"ein paar dB **über dem Rauschen**\". Woher kennt man das Rauschen? In fast
    jeder Aufnahme gibt es Stille: vor dem ersten Wort, zwischen Sätzen. Nimmt man von allen Rahmen die
    **leisesten 10 Prozent** (das 10. Perzentil der Energie), hat man eine gute Schätzung des Rauschbodens,
    solange die Person nicht ununterbrochen spricht. Verfeinerte Verfahren verfolgen das **Minimum** der
    geglätteten Leistung über ein gleitendes Zeitfenster von etwa einer Sekunde und passen sich so an
    langsam veränderliches Rauschen an (Minimum-Statistik; Martin, 2001).

    $$\text{Sprache, wenn } E_{\text{Rahmen}} > E_{\text{Rauschboden}} + \Delta$$

    **In Worten:** Ein Rahmen zählt als Sprache, wenn seine Energie (in dB) um mehr als einen Abstand
    $\Delta$ (hier 8 dB) über dem geschätzten Rauschboden liegt. Steigt das Rauschen, steigt die Schwelle
    mit.

    **Idee 2: Die Nulldurchgangsrate als zweiter Zeuge.** Schon Rabiner und Sambur (1975) kombinierten die
    Energie mit der **Nulldurchgangsrate** (ZCR, Lektion 6). Der Grund: Ein **s** oder **f** am Wortanfang
    ist leise, aber es hat eine viel höhere ZCR als die Stille davor, weil es aus hochfrequentem Rauschen
    besteht (Rauschquelle an der Engstelle, Lektion 5). Ihr Verfahren findet zuerst die lauten Vokalkerne mit
    der Energie und dehnt die Grenzen dann mit der ZCR nach aussen, damit schwache Reibelaute am Rand nicht
    abgeschnitten werden. Unsere vereinfachte Version zählt einen Rahmen zusätzlich als Sprache, wenn seine
    ZCR deutlich über der ZCR der Stille liegt **und** er wenigstens etwas Energie hat.

    **Grenze:** Beides beruht auf der **Gesamtenergie** über alle Frequenzen. Tiefes Lüftungsrauschen hat viel
    Energie unter 300 Hz, wo die Sprache wenig beiträgt. Es hebt den Boden für **alle** Frequenzen an, obwohl
    die Sprache im Bereich 300 bis 4000 Hz noch deutlich darüber liegt.

    ## 4. Stufe 3: die statistische VAD nach Sohn, Kim und Sung (1999)

    Sohn und Kollegen haben die Frage umformuliert: Statt \"Ist der Rahmen laut?\" fragen sie **für jede
    Frequenz einzeln**: \"Wie gut passt diese Messung zur Annahme 'nur Rauschen', und wie gut zur Annahme
    'Sprache plus Rauschen'?\" Das ist ein **Likelihood-Verhältnis-Test** (englisch *likelihood ratio test*).

    > **Analogie: Fingerabdrücke statt Gewicht.** Ob jemand im Raum war, kannst du an der Waage im Boden
    > ablesen (Gesamtenergie). Steht aber schon ein schwerer Schrank darauf (tiefes Lüftungsrauschen), merkst
    > du einen zusätzlichen Menschen kaum. Schaust du dagegen an jeder Stelle einzeln nach neuen Spuren und
    > vergleichst mit dem bekannten Zustand des leeren Raums, fällt der Mensch auf, auch wenn der Schrank
    > schwer ist.

    Die Schritte für einen Rahmen:

    **1. Rauschspektrum kennen.** Für jede Frequenz $k$ schätzt man die mittlere Rauschleistung $\lambda_k$,
    zuerst aus dem Anfang der Aufnahme (hier die ersten 0,25 s), danach in jedem Rahmen, den die VAD als
    Stille einstuft, langsam nachgeführt.

    **2. A-posteriori-SNR pro Frequenz:**

    $$\gamma_k = \frac{|X_k|^2}{\lambda_k}$$

    **In Worten:** Wie viel Leistung misst du jetzt bei Frequenz $k$, verglichen mit dem, was das Rauschen
    allein normalerweise liefert? Bei reinem Rauschen schwankt $\gamma_k$ um 1.

    **3. A-priori-SNR pro Frequenz** $\xi_k$: die Schätzung, wie stark die **Sprache allein** bei dieser
    Frequenz im Vergleich zum Rauschen ist. Weil man sie nicht direkt messen kann, mischt man den Wert aus dem
    vorigen Rahmen mit dem aktuellen Überschuss $\max(\gamma_k - 1, 0)$ (\"decision-directed\"-Schätzung nach
    Ephraim & Malah, 1984; in der Literatur meist mit Gewicht 0,98 für den alten Wert, hier 0,9, damit kurze
    Silbenanfänge schneller erkannt werden).

    **4. Log-Likelihood-Verhältnis pro Frequenz** (unter der Annahme, dass Sprache und Rauschen in jedem
    Frequenzbin gaussverteilt sind):

    $$\log \Lambda_k = \frac{\gamma_k \, \xi_k}{1 + \xi_k} - \log(1 + \xi_k)$$

    **In Worten:** Der erste Teil wächst, wenn viel mehr Leistung da ist als vom Rauschen erwartet
    ($\gamma_k$ gross) und die Sprache dort plausibel stark ist ($\xi_k$ gross). Der zweite Teil ist eine
    \"Strafe\": Die Annahme \"Sprache plus Rauschen\" erklärt auch zufällige Ausreisser, also muss sie mehr als
    nur ein bisschen besser passen. Ist bei einer Frequenz nichts los, liegt $\log \Lambda_k$ nahe null.

    **5. Entscheidung:** Mittelwert über alle Frequenzen bilden und mit einer Schwelle $\eta$ vergleichen:

    $$\frac{1}{K} \sum_{k=1}^{K} \log \Lambda_k > \eta \;\Rightarrow\; \text{Sprache}$$

    **In Worten:** Wenn im Durchschnitt über alle Frequenzen die Annahme \"Sprache ist da\" deutlich besser
    passt, sagt die VAD ja. Weil die Sprache bei einigen Frequenzen (Harmonische, Formanten, Lektion 9) sehr
    stark über dem Rauschen liegt, ergeben schon wenige Frequenzen einen grossen Beitrag, auch wenn das
    Rauschen bei tiefen Frequenzen die Gesamtenergie dominiert.

    Sohn und Kollegen zeigten, dass dieser Detektor bei niedrigem SNR und Fahrzeuglärm besser abschneidet als
    die VAD des Telefonie-Standards G.729B. Er ist bis heute die Grundlage vieler Weiterentwicklungen, etwa mit
    mehreren Rahmen auf einmal (Ramírez et al., 2004).

    ## 5. Hangover: die Nachlaufzeit

    Selbst ein guter Detektor macht **Löcher** in die Sprache: Verschlusslücken, leise Wortenden, kurze
    Einbrüche im Lärm. Für Spracherkennung oder Telefonie ist ein abgeschnittenes Wortende schlimm. Darum
    hängt man eine **Nachlaufzeit** an: Nach dem letzten Sprach-Rahmen bleibt die Entscheidung noch $n$
    Rahmen lang auf \"Sprache\". Sohn und Kollegen haben dafür ein Markov-Modell verwendet, das die Erfahrung
    nutzt, dass Sprache in zusammenhängenden Stücken kommt; die einfachste Form ist ein Zähler.

    **Der Haken für die Klinik:** Jede Pause wird durch den Hangover um genau die Nachlaufzeit **kürzer**.
    Bei einer Nachlaufzeit von 150 ms wird aus einer echten Pause von 350 ms eine gemessene von 200 ms, und
    die fällt unter die 250-ms-Schwelle aus Lektion 16: Die Pause **verschwindet**. Ein Hangover, der für die
    Spracherkennung ideal ist, ist für die Pausenmessung ein Messfehler.

    ### Demo B: Drei Detektoren im Vergleich

    Oben das Signal mit der wahren Sprache (grün). Darunter vier Zeilen: die Wahrheit und die Entscheidungen
    der drei Detektoren (fest, adaptiv mit ZCR, Sohn), jeweils mit dem eingestellten Hangover.
    """)
    return


@app.cell
def _(mo):
    snr_b = mo.ui.slider(0, 40, value=10, step=1, label="SNR (dB)", show_value=True)
    art_b = mo.ui.radio(["weiss", "Lüftung (tief)", "Klopfen"], value="Lüftung (tief)", label="Rauschart",
                        inline=True)
    hang_b = mo.ui.slider(0, 300, value=150, step=10, label="Hangover (ms)", show_value=True)
    eta_b = mo.ui.slider(0.05, 2.0, value=0.3, step=0.05, label="Sohn-Schwelle eta", show_value=True)
    mo.vstack([mo.hstack([snr_b, hang_b]), mo.hstack([art_b, eta_b])])
    return art_b, eta_b, hang_b, snr_b


@app.cell
def _(
    SCHRITT,
    SR,
    als_wav,
    art_b,
    eta_b,
    fehlerraten,
    hang_b,
    hangover,
    mischen,
    mo,
    np,
    pausen_wahr,
    pausenmasse,
    plt,
    satz,
    snr_b,
    vad_adaptiv,
    vad_fest,
    vad_sohn,
    wahrheit_rahmen,
):
    _x, _ab = satz(seed=4)
    _y = mischen(_x, _ab, snr_b.value, art_b.value)
    _n_hang = int(round(hang_b.value / 1000 / SCHRITT))
    _ergebnisse = {}
    for _name, _vad in [
        ("fest (L16)", lambda s: vad_fest(s)),
        ("adaptiv + ZCR", lambda s: vad_adaptiv(s)),
        ("Sohn (LRT)", lambda s: vad_sohn(s, eta=eta_b.value)),
    ]:
        _t, _v, *_ = _vad(_y)
        _ergebnisse[_name] = hangover(_v, _n_hang)
    _w = wahrheit_rahmen(_t, _ab)

    _fig, _ax = plt.subplots(2, 1, figsize=(11, 5.4), sharex=True, gridspec_kw=dict(height_ratios=[1.2, 1]))
    _ax[0].plot(np.arange(len(_y)) / SR, _y, color="gray", lw=0.4)
    for _a, _b in _ab:
        _ax[0].axvspan(_a, _b, color="tab:green", alpha=0.15)
    _ax[0].set_title(f"{art_b.value}, SNR {snr_b.value} dB, Hangover {hang_b.value} ms")
    _zeilen = [("Wahrheit", _w, "tab:green")] + [
        (n, v, c) for (n, v), c in zip(_ergebnisse.items(), ["tab:red", "tab:orange", "tab:blue"])
    ]
    for _i, (_n, _v, _c) in enumerate(_zeilen):
        _y0 = len(_zeilen) - 1 - _i
        _ax[1].fill_between(_t, _y0, _y0 + 0.8 * _v, step="mid", color=_c, alpha=0.7)
    _ax[1].set_yticks([len(_zeilen) - 1 - i + 0.4 for i in range(len(_zeilen))])
    _ax[1].set_yticklabels([z[0] for z in _zeilen])
    _ax[1].set_xlabel("Zeit (s)")
    plt.tight_layout()

    def _f(v, n=0):
        return "n. b." if np.isnan(v) else f"{v:.{n}f}"

    _nw, _dw, _pw = pausen_wahr(_ab)
    _tab = ("| Detektor | Verpasst % | Fehlalarm % | Pausen ab 250 ms | mittlere Pause (ms) | Pausenanteil % |\n"
            "|---|---|---|---|---|---|\n"
            f"| Wahrheit | 0 | 0 | {_nw} | {_f(_dw)} | {_pw:.1f} |\n")
    for _n, _v in _ergebnisse.items():
        _m, _fa = fehlerraten(_v, _w)
        _np_, _dp, _pp = pausenmasse(_t, _v)
        _tab += f"| {_n} | {_m:.1f} | {_fa:.1f} | {_np_} | {_f(_dp)} | {_f(_pp, 1)} |\n"
    mo.vstack([_fig, mo.md(_tab), mo.audio(als_wav(_y))])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Probiere aus und beobachte:**

    - **Lüftung (tief), 10 dB, Hangover 150 ms:** Die feste Schwelle sagt überall \"Sprache\" (null Pausen).
      Adaptiv und Sohn finden alle 5 Pausen. Senke das SNR auf 0 dB: Die adaptive Schwelle verpasst immer mehr
      Sprache, Sohn bleibt deutlich besser, weil er die Frequenzen oberhalb des Lüftungsrauschens nutzt.
    - **Weiss, 5 dB und dann 0 dB:** Die adaptive Schwelle verpasst bei 0 dB fast alles (sie findet keine
      einzige Pause mehr, weil sie gar keine Sprache mehr sieht). Sohn hält erstaunlich gut durch. Ehrlicher
      Hinweis: Unsere Demo ist für Sohn ideal, denn das Rauschen ist gleichmässig und am Anfang 0,6 s lang
      allein zu hören, sodass das Rauschspektrum perfekt geschätzt wird. In echten Aufnahmen mit wechselndem
      Rauschen ist der Vorsprung kleiner.
    - **Weiss, 30 dB, Hangover auf 0 ms:** Alle Detektoren verpassen rund 20 bis 25 Prozent der Sprache
      (Verschlusslücken, leise Ränder). Alle 5 Pausen werden gefunden, sind aber etwas **zu lang** (etwa
      650 statt 600 ms), weil die leisen Silbenränder zur Pause geschlagen werden. **Hangover auf 300 ms:**
      Verpasst fällt auf etwa 4 Prozent, aber jede Pause wird um 300 ms gekürzt: Die mittlere Dauer fällt auf
      etwa 350 ms, der Pausenanteil halbiert sich (etwa 17 statt 29 Prozent). Echte Pausen unter etwa 550 ms
      würden ganz unter die 250-ms-Schwelle fallen und verschwinden (das siehst du in der Übung).
    - **Sohn-Schwelle eta:** Höher heisst weniger Fehlalarme, mehr Verpasser. Das ist der Regler am
      Bewegungsmelder.
    - **Klopfen:** Alle drei Detektoren halten die Schläge für Sprache, denn ein Klopfen ist laut, breitbandig
      und kurz, genau wie ein Plosiv-Burst. Klassische Detektoren kennen nur \"Rauschen, das sich langsam
      ändert\". Für **nicht-stationären** Lärm braucht es ein Modell davon, wie Sprache aussieht (Abschnitt 7).

    ## 6. Flüstern: Energie sieht es, die F0 nicht

    In Lektion 16 ist der Silbenzähler beim Flüstern auf null gefallen, weil er nur Gipfel mit F0 zählt.
    Manche Pipelines benutzen für die Sprach-Stille-Trennung genau so etwas: \"Sprache ist, wo pYIN eine F0
    findet\" (Lektion 13). Das ist praktisch, denn man bekommt die F0 ohnehin.

    Erinnere dich an das **Quelle-Filter-Modell** (Lektion 2): Beim Flüstern schwingen die Stimmlippen
    **nicht**. Die Quelle ist **Rauschen**, das durch die turbulente Luft an der leicht geöffneten Stimmritze
    entsteht. Der Vokaltrakt (Filter) formt dieses Rauschen trotzdem zu Vokalen mit Formanten (Lektion 14),
    darum versteht man Flüstern.

    - Eine **F0-basierte** Entscheidung findet beim Flüstern **keine Periode** und sagt überall \"keine
      Sprache\". Sie verpasst praktisch alles.
    - Eine **energie- oder spektralbasierte** VAD (adaptiv, Sohn) fragt nur: \"Ist hier mehr Leistung als im
      Rauschen?\" Das Flüsterrauschen ist Leistung, also wird es erkannt, solange es über dem Raumrauschen
      liegt. Die ZCR hilft zusätzlich, weil Flüstern hochfrequent ist.
    - **Aber:** Flüstern ist viel leiser. Im gleichen Raum sinkt das SNR deshalb stark (in der Demo um 12 dB),
      und auch eine gute VAD beginnt, Flüstersilben zu verpassen.

    ### Demo C: Stimmhaft oder geflüstert im selben Raum

    Gleicher Raum, gleiches weisses Rauschen. Das SNR bezieht sich auf die **stimmhafte** Version; die
    geflüsterte ist etwa 12 dB leiser. Die F0-Entscheidung braucht beim ersten Mal ein paar Sekunden
    (pYIN).
    """)
    return


@app.cell
def _(mo):
    quelle_c = mo.ui.radio(["stimmhaft", "geflüstert"], value="geflüstert", label="Quelle", inline=True)
    snr_c = mo.ui.slider(10, 40, value=30, step=2, label="SNR der stimmhaften Version (dB)", show_value=True)
    mo.hstack([quelle_c, snr_c])
    return quelle_c, snr_c


@app.cell
def _(
    SR,
    als_wav,
    fehlerraten,
    hangover,
    mo,
    np,
    pausen_wahr,
    pausenmasse,
    plt,
    quelle_c,
    rauschen,
    satz,
    snr_c,
    vad_adaptiv,
    vad_f0,
    vad_sohn,
    wahrheit_rahmen,
    wahrheit_samples,
):
    _xs, _ab = satz(seed=4)
    _xw, _ = satz(seed=4, gefluestert=True)
    _ps = np.mean(_xs[wahrheit_samples(len(_xs), _ab)] ** 2)
    _r = rauschen(len(_xs), "weiss", np.random.default_rng(1))
    _r = _r / np.std(_r) * np.sqrt(_ps / 10 ** (snr_c.value / 10))
    _x = _xs if quelle_c.value == "stimmhaft" else _xw
    _y = _x + _r
    _ergebnisse = {}
    for _name, _vad in [("adaptiv + ZCR", vad_adaptiv), ("Sohn (LRT)", vad_sohn), ("F0 (pYIN)", vad_f0)]:
        _t, _v, *_ = _vad(_y)
        _ergebnisse[_name] = hangover(_v, 15)
    _w = wahrheit_rahmen(_t, _ab)

    _fig, _ax = plt.subplots(2, 1, figsize=(11, 5.0), sharex=True, gridspec_kw=dict(height_ratios=[1.2, 1]))
    _ax[0].plot(np.arange(len(_y)) / SR, _y, color="gray", lw=0.4)
    for _a, _b in _ab:
        _ax[0].axvspan(_a, _b, color="tab:green", alpha=0.15)
    _ax[0].set_title(f"{quelle_c.value}, Hangover 150 ms")
    _zeilen = [("Wahrheit", _w, "tab:green")] + [
        (n, v, c) for (n, v), c in zip(_ergebnisse.items(), ["tab:orange", "tab:blue", "tab:purple"])
    ]
    for _i, (_n, _v, _c) in enumerate(_zeilen):
        _y0 = len(_zeilen) - 1 - _i
        _ax[1].fill_between(_t, _y0, _y0 + 0.8 * _v, step="mid", color=_c, alpha=0.7)
    _ax[1].set_yticks([len(_zeilen) - 1 - i + 0.4 for i in range(len(_zeilen))])
    _ax[1].set_yticklabels([z[0] for z in _zeilen])
    _ax[1].set_xlabel("Zeit (s)")
    plt.tight_layout()

    def _f(v, n=0):
        return "n. b." if np.isnan(v) else f"{v:.{n}f}"

    _nw, _dw, _pw = pausen_wahr(_ab)
    _tab = ("| Detektor | Verpasst % | Fehlalarm % | Pausen ab 250 ms | Pausenanteil % |\n|---|---|---|---|---|\n"
            f"| Wahrheit | 0 | 0 | {_nw} | {_pw:.1f} |\n")
    for _n, _v in _ergebnisse.items():
        _m, _fa = fehlerraten(_v, _w)
        _np_, _dp, _pp = pausenmasse(_t, _v)
        _tab += f"| {_n} | {_m:.1f} | {_fa:.1f} | {_np_} | {_f(_pp, 1)} |\n"
    mo.vstack([_fig, mo.md(_tab), mo.audio(als_wav(_y))])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Was du sehen solltest:**

    - **Geflüstert, 30 dB:** Adaptiv und Sohn finden die Sprache fast vollständig und alle 5 Pausen. Die
      F0-Zeile ist leer: Verpasst rund 95 Prozent, null Pausen, kein Pausenanteil. Die F0-Methode meldet nicht
      \"diese Person spricht nicht\", sie ist schlicht **nicht anwendbar**.
    - **Geflüstert, SNR runter auf 14 dB:** Das Flüstern liegt jetzt nur noch knapp über dem Rauschen. Die
      adaptive Energie-Schwelle verpasst rund 70 Prozent und erfindet zusätzliche \"Pausen\" (Pausenanteil
      rund 70 statt 29 Prozent). Die Sohn-VAD hält noch durch, weil das Flüstern bei den Formantfrequenzen
      über dem Rauschen liegt; bei 10 dB verpasst aber auch sie schon rund 20 Prozent. Leise Sprache ist für
      jede VAD schwer, und genau das ist das Problem bei leisen Patientinnen und Patienten (Abschnitt 8).
    - **Stimmhaft:** Alle drei Detektoren liegen nah beieinander. Die F0-Methode verpasst zusätzlich die
      stimmlosen Konsonanten (s, Bursts), aber dank Hangover fällt das kaum auf.

    ## 7. Moderne Detektoren: WebRTC und neuronale VAD

    **WebRTC-VAD.** Die VAD aus dem quelloffenen WebRTC-Projekt (Videotelefonie im Browser) ist eine der am
    häufigsten benutzten klassischen VADs. Sie modelliert Sprache und Rauschen mit **Gauss-Mischmodellen** in
    mehreren Frequenzbändern bis 4 kHz, arbeitet mit Rahmen von 10, 20 oder 30 ms und hat vier
    \"Aggressivitäts\"-Stufen (0 bis 3): Je höher, desto eher wird etwas als Nicht-Sprache verworfen. Das ist
    wieder der Regler am Bewegungsmelder.

    **Neuronale VAD.** Hughes und Mierle (2013) haben gezeigt, dass ein **rekurrentes neuronales Netz** (ein
    Netz mit Gedächtnis über die Zeit) die Entscheidung besser treffen kann als klassische Verfahren, weil es
    gelernt hat, wie Sprache **aussieht**, nicht nur, dass sie lauter ist als das Rauschen. **Silero VAD**
    (Silero Team, 2024) ist ein frei verfügbares kleines Netz, das auf grossen Datenmengen trainiert wurde. Es
    liefert für Stücke von 32 ms (512 Abtastwerte bei 16 kHz) eine **Wahrscheinlichkeit** für Sprache, die man
    mit einer Schwelle (Standard 0,5) in ja oder nein übersetzt. Solche Netze unterscheiden Klopfen, Musik
    oder Husten oft gut von Sprache.

    **Aber:** Ein neuronales Netz kann nur, was in seinen Trainingsdaten vorkam. Ob es **dysarthrische**,
    sehr leise, sehr langsame oder **geflüsterte** Sprache zuverlässig erkennt, muss man für die eigene
    Population **prüfen**, an einer Stichprobe mit von Hand markierten Pausen. Und ein Netz erkennt **jede**
    menschliche Stimme als Sprache, auch die der Interviewerin. Wer spricht, ist eine eigene Frage
    (Diarisierung, Lektion 25).

    ## 8. Klinische Anwendung: Sprache als Biomarker

    Jedes Pausenmass aus Lektion 16 steht auf den Schultern einer VAD. Die wichtigsten Punkte:

    **Die Einstellungen bestimmen das Ergebnis.** Green, Beukelman und Ball (2004) haben einen Pausen-Algorithmus
    an 10 Personen mit ALS und 10 Gesunden geprüft. Automatik und Handmessung stimmten gut überein, aber der
    **Pausenanteil hing stark von zwei Einstellungen ab**: der Mindestdauer einer Pause und der minimalen
    Amplitude, ab der ein Abschnitt als Sprache gilt. Die Autoren warnen ausdrücklich davor, Pausenwerte aus
    Aufnahmen mit **unterschiedlichem SNR** zu vergleichen. Ihr Werkzeug (SPA, Speech and Pause Analysis)
    wurde später an 775 Personen mit ALS und 323 Gesunden eingesetzt: Sprechrate, Anzahl und Dauer der Pausen
    waren wiederholbar und unterschieden schon Personen, bei denen die Sprache noch unauffällig klang, mit
    einer Fläche unter der ROC-Kurve von 0,81 von Gesunden (Barnett et al., 2020).

    **VAD-Fehler sind nicht zufällig, sondern systematisch.** Bei Parkinson ist die Stimme oft leise
    (Hypophonie, Lektion 6), bei Dysarthrie sind Konsonanten schwach und Silbenränder verwaschen. Genau diese
    Personen liegen näher am Rauschboden, also **verpasst die VAD bei ihnen mehr Sprache** und misst **mehr
    und längere Pausen**. Das sieht aus wie ein Krankheitseffekt, ist aber teilweise ein Messeffekt. Umgekehrt
    lässt ein Hangover kurze Pausen verschwinden, und gerade die kurzen Pausen unterscheiden in manchen
    Studien die Gruppen (Lektion 16, Campione & Véronis, 2002; He et al., 2025).

    **Verteilungen statt Einzelwerte.** Rosen et al. (2010) haben Pausen aus der Energie-Kontur bei
    Friedreich-Ataxie bestimmt und die Dauern mit **zwei log-normalen Buckeln** beschrieben (kurz und lang).
    Ossewaarde et al. (2024) haben bei primär progressiver Aphasie die Sprache-Stille-Grenzen automatisch mit
    einem Spracherkennungs-Werkzeug (Kaldi) bestimmt und ebenfalls zwei Pausengruppen gefunden, die sich
    zwischen den Varianten unterschieden. Beide Ansätze sind robuster gegen eine einzelne willkürliche
    Schwelle.

    **Klinik-Lärm.** Lüftung, Monitore, Schritte im Flur, Türen. Tiefes, gleichmässiges Rauschen kann eine
    spektrale VAD gut verkraften, Türen und Stimmen im Hintergrund kaum. Robin et al. (2020) empfehlen deshalb
    als ersten Schritt jeder Biomarker-Validierung die **Verifikation**: Aufnahmequalität und den Einfluss
    von Gerät und Raum auf die Messwerte prüfen, bevor man Werte zwischen Gruppen oder Kliniken vergleicht.

    **Praktische Regeln für Studien:**

    1. VAD-Verfahren, Version und **alle Parameter** berichten (Schwelle, Hangover, Mindestdauer).
    2. Für Pausenmessung **ohne oder mit sehr kurzem Hangover** arbeiten oder ihn bei der Pausendauer
       wieder herausrechnen.
    3. An einer Stichprobe **gegen Handmarkierung prüfen**, getrennt für Patientinnen und Kontrollen.
    4. SNR jeder Aufnahme messen und berichten; Aufnahmen mit zu niedrigem SNR ausschliessen oder als
       Kovariate führen.
    5. Gleiche Aufnahmebedingungen für alle Gruppen (Lektion 28).

    ## 9. Wichtige Zahlen und Faustregeln

    | Grösse | Wert |
    |---|---|
    | Rahmen | 10 bis 30 ms, Schritt 10 ms |
    | Energie-Detektor nach Rabiner & Sambur (1975) | zuverlässig ab etwa 30 dB SNR |
    | SNR 0 dB | Sprache und Rauschen gleich stark |
    | Rauschboden | z. B. 10. Perzentil der Rahmenenergie, oder Minimum über etwa 1 s (Martin, 2001) |
    | Adaptive Schwelle | Rauschboden plus einige dB (hier 8 dB) |
    | Sohn-VAD | Log-Likelihood-Verhältnis pro Frequenz, gemittelt, gegen Schwelle eta |
    | Hangover | typisch einige Rahmen (grob 100 bis 300 ms); verkürzt jede Pause um genau diesen Wert |
    | WebRTC-VAD | Rahmen 10, 20 oder 30 ms; Aggressivität 0 bis 3 |
    | Silero VAD | Stücke von 512 Abtastwerten bei 16 kHz (32 ms), Wahrscheinlichkeit, Schwelle 0,5 |
    | Pausenschwelle (Lektion 16) | 250 ms nach Konvention, immer zusammen mit der VAD berichten |

    ## 10. Typische Fehler und Missverständnisse

    - **\"VAD ist ein gelöstes Problem.\"** In ruhigen Aufnahmen gesunder Sprecher fast; in der Klinik, bei
      leiser oder gestörter Sprache und bei Flüstern nicht.
    - **Den Hangover der Standardeinstellung übernehmen**, der für Spracherkennung gedacht ist, und dann
      Pausen messen.
    - **Verpasste Sprache und Fehlalarm** nicht getrennt betrachten. Eine einzige \"Genauigkeit\" in Prozent
      versteckt, in welche Richtung die Pausenmasse verzerrt werden.
    - **Stimmhaftigkeit (F0) mit Sprache gleichsetzen.** Stimmlose Konsonanten und Flüstern sind Sprache
      ohne F0.
    - **Aufnahmen mit unterschiedlichem SNR** zwischen Gruppen vergleichen (Green et al., 2004).
    - **Eine VAD unterscheidet keine Sprecher.** Die Interviewerin ist für sie Sprache.
    - **Gefüllte Pausen** (\"äh\") sind für jede VAD Sprache (Lektion 16).

    ## 11. Bezug zu anderen Lektionen

    - **Lektion 2 und 5:** Rauschquelle bei Flüstern und stimmlosen Lauten.
    - **Lektion 4:** Dezibel, SNR als Verhältnis in dB.
    - **Lektion 6:** RMS, Energie in dB, Nulldurchgangsrate, Hypophonie.
    - **Lektion 7 bis 9:** Spektrum pro Rahmen, die Grundlage der Sohn-VAD; Verschlusslücken.
    - **Lektion 13:** pYIN und NaN für stimmlose Rahmen.
    - **Lektion 16:** Pausen, Sprechrate, Artikulationsrate, Pausenschwelle.
    - **Ausblick:** Lektion 18 (eGeMAPS enthält Pausen- und Stimmhaftigkeitsmasse), Lektion 22 und 23
      (neuronale Netze), Lektion 25 (Diarisierung: wer spricht wann), Lektion 28 (Aufnahmequalität).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 12. Übung: Eine eigene VAD mit Rauschboden und Hangover

    Eine Aufnahme mit Lüftungsrauschen (SNR 12 dB) liegt als Energie-Kontur `uebung["I"]` (dB pro Rahmen,
    Schritt 10 ms) vor, dazu die Wahrheit `uebung["wahr"]` (True = Sprache).

    Schreibe vier Funktionen:

    1. `mein_rauschboden(I)`: das 10. Perzentil der Energie (Tipp: `np.percentile`).
    2. `meine_vad(I, boden, abstand_db)`: True, wo `I` grösser als `boden + abstand_db` ist.
    3. `mein_hangover(v, n)`: Nach jedem True bleibt die Entscheidung noch `n` Rahmen lang True.
    4. `meine_fehlerraten(v, wahr)`: Verpasst in Prozent (Anteil der wahren Sprach-Rahmen, die False sind)
       und Fehlalarm in Prozent (Anteil der wahren Stille-Rahmen, die True sind).

    Die Zelle darunter rechnet mit Abstand 8 dB und Hangover 0, 15 und 30 Rahmen und zeigt Fehlerraten und
    Pausenanteil (Pausen ab 250 ms).

    **Fragen dazu:** (a) Wie verändern sich Verpasst und Fehlalarm mit wachsendem Hangover? (b) Was passiert mit
    dem Pausenanteil im Vergleich zur Wahrheit, und warum? (c) Welche Einstellung würdest du für eine
    Pausenstudie wählen, welche für einen Sprachassistenten?
    """)
    return


@app.cell
def _(energie_db, mischen, satz, wahrheit_rahmen):
    _x, _ab = satz(seed=8)
    _y = mischen(_x, _ab, 12, "Lüftung (tief)", seed=3)
    _t, _I = energie_db(_y)
    uebung = dict(t=_t, I=_I, wahr=wahrheit_rahmen(_t, _ab), abschnitte=_ab)
    return (uebung,)


@app.cell
def _(mo, np, pausen_wahr, pausenmasse, uebung):
    # DEINE LÖSUNG
    def mein_rauschboden(I):
        return None  # hier ausfüllen

    def meine_vad(I, boden, abstand_db):
        return None  # hier ausfüllen

    def mein_hangover(v, n):
        return None  # hier ausfüllen

    def meine_fehlerraten(v, wahr):
        return None  # hier ausfüllen: (verpasst_prozent, fehlalarm_prozent)

    _boden = mein_rauschboden(uebung["I"])
    _roh = None if _boden is None else meine_vad(uebung["I"], _boden, 8.0)
    _zeilen = []
    if _roh is not None:
        for _n in (0, 15, 30):
            _v = mein_hangover(np.asarray(_roh, bool), _n)
            _fr = None if _v is None else meine_fehlerraten(np.asarray(_v, bool), uebung["wahr"])
            if _fr is None:
                _zeilen = []
                break
            _pm = pausenmasse(uebung["t"], np.asarray(_v, bool))
            _zeilen.append(f"| {_n * 10} ms | {_fr[0]:.1f} | {_fr[1]:.1f} | {_pm[0]} | {_pm[2]:.1f} |")
    if _zeilen:
        _pw = pausen_wahr(uebung["abschnitte"])
        _out = mo.md(f"Rauschboden: {_boden:.1f} dB\n\n"
                     "| Hangover | Verpasst % | Fehlalarm % | Pausen ab 250 ms | Pausenanteil % |\n"
                     "|---|---|---|---|---|\n" + "\n".join(_zeilen)
                     + f"\n| Wahrheit | 0 | 0 | {_pw[0]} | {_pw[2]:.1f} |")
    else:
        _out = mo.md("*Noch nicht ausgefüllt.*")
    _out
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion({
        "Lösung anzeigen": mo.md(r"""
```python
def mein_rauschboden(I):
    return np.percentile(I, 10)

def meine_vad(I, boden, abstand_db):
    return I > boden + abstand_db

def mein_hangover(v, n):
    aus = v.copy()
    zaehler = 0
    for i in range(len(v)):
        if v[i]:
            zaehler = n
        elif zaehler > 0:
            aus[i] = True
            zaehler -= 1
    return aus

def meine_fehlerraten(v, wahr):
    verpasst = np.mean(~v[wahr]) * 100
    fehlalarm = np.mean(v[~wahr]) * 100
    return verpasst, fehlalarm
```

Ergebnisse (gerundet, Rauschboden etwa minus 29,5 dB):

| Hangover | Verpasst % | Fehlalarm % | Pausen ab 250 ms | Pausenanteil % |
|---|---|---|---|---|
| 0 ms | 37,9 | 0,0 | 5 | 32,8 |
| 150 ms | 7,0 | 22,5 | 5 | 24,7 |
| 300 ms | 7,0 | 45,7 | 3 | 13,9 |
| Wahrheit | 0 | 0 | 5 | 27,6 |

**(a)** Ohne Hangover verpasst die VAD fast 38 Prozent der Sprach-Rahmen (Verschlusslücken, leise
Vokalränder), macht aber keinen einzigen Fehlalarm. Mit 150 ms sinkt Verpasst auf 7 Prozent, dafür steigt
der Fehlalarm auf gut 22 Prozent: Der Nachlauf ragt in jede Pause hinein. Mit 300 ms bleibt Verpasst bei
7 Prozent (der Hangover verlängert nur **nach hinten**; die restlichen Verpasser sind verschluckte
**Anfänge**, die er nicht retten kann), der Fehlalarm verdoppelt sich.

**(b)** Ohne Hangover ist der Pausenanteil **zu hoch** (32,8 statt 27,6 Prozent), weil die leisen Ränder der
Silben zur Pause geschlagen werden; die mittlere Pause ist etwa 100 ms zu lang. Mit 150 ms ist er **zu
niedrig** (24,7), weil jede Pause um 150 ms gekürzt wird. Mit 300 ms fallen zwei echte Pausen (330 und
390 ms) ganz unter die 250-ms-Schwelle, es bleiben 3 Pausen und nur 13,9 Prozent. Der Hangover verschiebt
also nicht nur, er **löscht** gezielt die kurzen Pausen.

**(c)** Für eine Pausenstudie: kurzer oder kein Hangover, dafür die Pausenschwelle so wählen, dass
Verschlusslücken nicht zählen, und die Einstellung gegen Handmarkierungen prüfen. Für einen
Sprachassistenten: eher langer Hangover (und ein kleiner Vorlauf), weil ein abgeschnittenes Wortende teurer
ist als etwas mitgeschickte Stille.
""")
    })
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 13. Verständnisfragen

    Beantworte jede Frage **in eigenen Worten** und kopiere die Antworten danach in den Chat.

    **Frage 1.** Erkläre einem Kollegen ohne Technikhintergrund mit einer **eigenen** Analogie (nicht der
    Bewegungsmelder), welche zwei Fehler eine VAD machen kann und warum man nicht beide gleichzeitig auf null
    drücken kann. Welcher der beiden Fehler wäre in einer Studie, die bei Alzheimer **längere Pausen**
    nachweisen will, gefährlicher, und warum?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_1 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_1, mo.accordion({"Hinweis": mo.md(
        "Denk an jemanden, der entscheiden muss, ob etwas da ist oder nicht: eine Torhüterin, ein Rauchmelder, "
        "ein Spamfilter. Was ist dort das Übersehen, was der falsche Alarm? Was passiert, wenn man nur einen "
        "Fehler kleiner macht? Und für die Studie: Welcher Fehler erzeugt zusätzliche oder längere Pausen, "
        "welcher lässt Pausen verschwinden? Wer spricht leiser, Patientinnen oder Gesunde?"
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Frage 2.** Eine Klinik nimmt eine fertige VAD aus einem Spracherkennungs-Paket mit **Hangover 300 ms**
    und misst danach Pausen ab 250 ms. Eine andere Klinik misst dieselben Personen mit Hangover 0 ms. Was
    würde mit der Anzahl und der mittleren Dauer der Pausen in der ersten Klinik passieren, und warum ist der
    Unterschied **nicht** einfach ein konstanter Versatz, den man später abziehen könnte? Was würdest du der
    ersten Klinik raten?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_2 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_2, mo.accordion({"Hinweis": mo.md(
        "Rechne ein Beispiel: Wie lang ist eine echte Pause von 400 ms nach dem Hangover, und eine von 500 ms? "
        "Wird die verkürzte Pause noch gezählt? Was passiert also mit dem Mittelwert, wenn die kurzen Pausen "
        "ganz aus der Liste fallen und die langen nur kürzer werden? Spiele Demo B mit Hangover 0 und 300 ms."
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Frage 3.** Eine Person **flüstert** einen Text in einem ruhigen Raum. Pipeline A trennt Sprache und
    Stille mit der Sohn-VAD, Pipeline B mit \"Sprache ist, wo pYIN eine F0 findet\". Pipeline B meldet: \"keine
    Sprache, keine Pausen\". Erkläre mit dem Quelle-Filter-Modell, warum A das Flüstern findet und B nicht.
    Was würde sich ändern, wenn derselbe Raum laut wäre? Und was sollte Pipeline B statt \"keine Sprache\"
    ausgeben?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_3 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_3, mo.accordion({"Hinweis": mo.md(
        "Welche Quelle arbeitet beim Flüstern (Lektion 2 und 5), und erzeugt sie eine Periode? Fragt die "
        "Sohn-VAD nach einer Periode oder nur nach Leistung über dem Rauschen? Wie laut ist Flüstern im "
        "Vergleich zu normaler Stimme (Demo C)? Und: Ist 'nicht messbar' dasselbe wie 'null'?"
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Literatur

    - Barnett, C., Green, J. R., Marzouqah, R., Stipancic, K. L., Berry, J. D., Korngut, L., Genge, A., Shoesmith, C., Briemberg, H., Abrahao, A., Kalra, S., Zinman, L., & Yunusova, Y. (2020). Reliability and validity of speech & pause measures during passage reading in ALS. *Amyotrophic Lateral Sclerosis and Frontotemporal Degeneration, 21*(1 bis 2), 42 bis 50. doi:10.1080/21678421.2019.1697888
    - Benyassine, A., Shlomot, E., Su, H.-Y., Massaloux, D., Lamblin, C., & Petit, J.-P. (1997). ITU-T Recommendation G.729 Annex B: A silence compression scheme for use with G.729 optimized for V.70 digital simultaneous voice and data applications. *IEEE Communications Magazine, 35*(9), 64 bis 73. doi:10.1109/35.620527
    - Campione, E., & Véronis, J. (2002). A large-scale multilingual study of silent pause duration. In *Proceedings of Speech Prosody 2002* (S. 199 bis 202). Aix-en-Provence.
    - Ephraim, Y., & Malah, D. (1984). Speech enhancement using a minimum mean-square error short-time spectral amplitude estimator. *IEEE Transactions on Acoustics, Speech, and Signal Processing, 32*(6), 1109 bis 1121. doi:10.1109/TASSP.1984.1164453
    - Green, J. R., Beukelman, D. R., & Ball, L. J. (2004). Algorithmic estimation of pauses in extended speech samples of dysarthric and typical speech. *Journal of Medical Speech-Language Pathology, 12*(4), 149 bis 154.
    - He, D., Xu, L., et al. (2025). Automated bimodal pause analysis for acoustic markers of cognitive decline and Alzheimer's disease in connected speech. *Alzheimer's & Dementia*. doi:10.1002/alz.70635
    - Hughes, T., & Mierle, K. (2013). Recurrent neural networks for voice activity detection. In *Proceedings of IEEE ICASSP 2013* (S. 7378 bis 7382). doi:10.1109/ICASSP.2013.6639096
    - Martin, R. (2001). Noise power spectral density estimation based on optimal smoothing and minimum statistics. *IEEE Transactions on Speech and Audio Processing, 9*(5), 504 bis 512. doi:10.1109/89.928915
    - Ossewaarde, R., Pijnenburg, Y. A. L., et al. (2024). Role of pause duration in primary progressive aphasia. *Aphasiology*. doi:10.1080/02687038.2024.2366285
    - Rabiner, L. R., & Sambur, M. R. (1975). An algorithm for determining the endpoints of isolated utterances. *Bell System Technical Journal, 54*(2), 297 bis 315. (Kurzfassung: *Journal of the Acoustical Society of America, 56*, 1974, doi:10.1121/1.1914118)
    - Ramírez, J., Segura, J. C., Benítez, C., de la Torre, Á., & Rubio, A. (2004). Efficient voice activity detection algorithms using long-term speech information. *Speech Communication, 42*(3 bis 4), 271 bis 287. doi:10.1016/j.specom.2003.10.002
    - Robin, J., Harrison, J. E., Kaufman, L. D., Rudzicz, F., Simpson, W., & Yancheva, M. (2020). Evaluation of speech-based digital biomarkers: Review and recommendations. *Digital Biomarkers, 4*(3), 99 bis 108. doi:10.1159/000510820
    - Rosen, K. M., Murdoch, B. E., Folker, J. E., Vogel, A. P., Cahill, L. M., Delatycki, M. B., & Corben, L. A. (2010). Automatic method of pause measurement for normal and dysarthric speech. *Clinical Linguistics & Phonetics, 24*(2), 141 bis 154. doi:10.3109/02699200903440983
    - Silero Team (2024). *Silero VAD: pre-trained enterprise-grade Voice Activity Detector.* GitHub-Repositorium, https://github.com/snakers4/silero-vad
    - Sohn, J., Kim, N. S., & Sung, W. (1999). A statistical model-based voice activity detection. *IEEE Signal Processing Letters, 6*(1), 1 bis 3. doi:10.1109/97.736233
    """)
    return


if __name__ == "__main__":
    app.run()
