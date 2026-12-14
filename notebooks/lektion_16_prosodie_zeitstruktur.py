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
    from scipy.signal import butter, find_peaks, lfilter, sosfilt

    # Chrome kennt den WAV-Namen von Python 3.14 nicht. Ohne diese Zeile bleiben die Töne stumm.
    mimetypes.add_type("audio/wav", ".wav")

    return butter, find_peaks, io, lfilter, librosa, lru_cache, mo, np, plt, sosfilt, wavfile


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lektion 16: Prosodie und Zeitstruktur

    *Modul 3: Sprachmerkmale*

    **Rückblick:** In Lektion 15 haben wir gemessen, wie gleichmässig die Stimmlippen **von einer Periode zur
    nächsten** schwingen (Jitter, Shimmer, HNR). Dabei haben RAP und PPQ5 die **langsamen** Änderungen der
    Periodendauer, also die Satzmelodie, absichtlich herausgerechnet, weil sie dort als Störung galten.

    Heute drehen wir den Spiess um: Genau diese langsamen Änderungen, zusammen mit dem **Tempo** und den
    **Pausen**, sind das eigentliche Signal. Wir zoomen von Millisekunden (eine Periode) auf Sekunden (Silben,
    Wörter, Sätze).

    ## Lernziele

    Nach dieser Lektion kannst du

    1. in eigenen Worten erklären, was **Prosodie** ist und welche drei Bausteine wir messen: **Tempo**,
       **Pausen** und **Intonation** (Melodie),
    2. **Sprechrate**, **Artikulationsrate** und **Pausenanteil** unterscheiden und mit einer einfachen
       Formel ineinander umrechnen,
    3. erklären, wie man Silben **ohne Transkription** aus der Energie-Kontur zählt (de Jong & Wempe, 2009)
       und wo diese Methode scheitert (zum Beispiel beim Flüstern),
    4. begründen, warum jede **Pausenschwelle** (zum Beispiel 250 ms) eine willkürliche Entscheidung ist, die
       Ergebnisse verändern kann (Campione & Véronis, 2002),
    5. die Intonation als **F0-Kontur in Halbtönen** beschreiben und Monotonie messen (Anknüpfung an
       Lektion 13),
    6. einschätzen, was diese Masse klinisch bei **Depression**, **Parkinson** und **Alzheimer** zeigen
       (Cummins et al., 2015; Skodda & Schlegel, 2008; Rusz et al., 2011; Pistono et al., 2016).
    """)
    return


@app.cell
def _(butter, io, lfilter, librosa, lru_cache, np, sosfilt, wavfile):
    SR = 16000
    VOKALE = {
        "a": (730, 1090, 2440),
        "e": (530, 1840, 2480),
        "i": (270, 2290, 3010),
        "o": (570, 840, 2410),
        "u": (300, 870, 2240),
    }  # Formanten nach Peterson & Barney (1952), gerundet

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

    _SOS_S = butter(4, [3500, 7000], btype="bandpass", fs=SR, output="sos")

    @lru_cache(maxsize=64)
    def satz(silbenrate=5.0, n_silben=30, n_pausen=3, pausendauer=0.6, f0_start=130.0,
             umfang_st=4.0, deklination_st=-3.0, gefluestert=False, seed=0):
        """Künstlicher 'Satz' aus Silben (Konsonant + Vokal) mit Pausen und Satzmelodie.

        silbenrate: Silben pro Sekunde beim Artikulieren (ohne Pausen)
        n_pausen, pausendauer: eingebaute stille Pausen (s) an Silbengrenzen
        f0_start, umfang_st, deklination_st: Melodie (Startwert in Hz, Akzente und Abfall in Halbtönen)
        Gibt Signal und die wahren Werte zurück (Silbenkerne, Pausen, F0-Ziel).
        """
        rng = np.random.default_rng(seed)
        stuecke, kerne, pausen = [np.zeros(int(0.3 * SR))], [], []
        t_jetzt = 0.3
        pausen_nach = set(np.linspace(0, n_silben, n_pausen + 2)[1:-1].astype(int) - 1) if n_pausen else set()
        # Satzmelodie: Akzent-Ziele pro Silbe in Halbtönen
        akzent = rng.choice([1.0, 0.0, -0.4], size=n_silben, p=[0.3, 0.5, 0.2]) * umfang_st
        gesamt_art = n_silben / silbenrate
        silben_info = []
        for k in range(n_silben):
            dauer = (1 / silbenrate) * (1 + 0.15 * rng.uniform(-1, 1))
            art = rng.choice(["stop", "frikativ", "offen"], p=[0.4, 0.3, 0.3])
            vokal = rng.choice(list(VOKALE))
            silben_info.append((dauer, art, vokal))
        art_zeit = 0.0
        for k, (dauer, art, vokal) in enumerate(silben_info):
            teile = []
            if art == "stop":   # Verschlusslücke (stumm) plus Burst, Lektion 9
                luecke = int(rng.uniform(0.07, 0.12) * SR)
                teile += [np.zeros(luecke), 0.08 * rng.standard_normal(int(0.010 * SR))]
            elif art == "frikativ":   # s: Rauschquelle an der Zunge, Lektion 5
                n_s = int(0.08 * SR)
                s = sosfilt(_SOS_S, rng.standard_normal(n_s))
                s = s / np.max(np.abs(s)) * 0.08 * np.sin(np.pi * np.arange(n_s) / n_s)
                teile.append(s)
            n_kons = sum(len(p) for p in teile)
            n_vok = max(int(dauer * SR) - n_kons, int(0.06 * SR))
            t_vok = np.arange(n_vok) / SR
            # F0-Kontur: Deklination über den ganzen Satz plus Akzent dieser Silbe
            mitte_rel = (art_zeit + (n_kons + n_vok / 2) / SR) / gesamt_art
            st = deklination_st * mitte_rel + akzent[k] * np.sin(np.pi * t_vok / t_vok[-1])
            f0 = f0_start * 2 ** (st / 12)
            if gefluestert:
                quelle = rng.standard_normal(n_vok) * 0.3   # nur Rauschquelle an der Stimmritze
            else:
                phase = np.cumsum(f0 / SR)
                quelle = np.diff(np.floor(phase), prepend=0).astype(float)
                quelle = lfilter([1], [1, -0.95], quelle)
                quelle += 0.02 * rng.standard_normal(n_vok)
            v = quelle
            for fm in VOKALE[vokal]:
                v = resonanz(v, fm)
            v = v / np.max(np.abs(v)) * rng.uniform(0.7, 1.0) * np.clip(np.sin(np.pi * t_vok / t_vok[-1]), 0, None) ** 0.6
            teile.append(v)
            kerne.append(t_jetzt + (n_kons + n_vok / 2) / SR)
            silbe = np.concatenate(teile)
            stuecke.append(silbe)
            t_jetzt += len(silbe) / SR
            art_zeit += len(silbe) / SR
            if k in pausen_nach:
                d = pausendauer * (1 + 0.3 * rng.uniform(-1, 1))
                pausen.append((t_jetzt, t_jetzt + d))
                stuecke.append(np.zeros(int(d * SR)))
                t_jetzt += d
        stuecke.append(np.zeros(int(0.3 * SR)))
        x = np.concatenate(stuecke)
        x = x + 10 ** (-55 / 20) * rng.standard_normal(len(x))   # leises Grundrauschen
        sprech_dauer = t_jetzt - 0.3
        return x, dict(kerne=np.array(kerne), pausen=pausen, dauer=sprech_dauer, n_silben=n_silben)

    def intensitaet_db(x, sr=SR, fenster=0.05, schritt=0.01):
        """Energie-Kontur: RMS pro Rahmen in dB (Lektion 6), Hann-Fenster 50 ms, Schritt 10 ms."""
        n, h = int(fenster * sr), int(schritt * sr)
        w = np.hanning(n)
        anz = 1 + (len(x) - n) // h
        rahmen = np.stack([x[i * h:i * h + n] * w for i in range(anz)])
        rms = np.sqrt(np.sum(rahmen ** 2, axis=1) / np.sum(w ** 2))
        t = (np.arange(anz) * h + n / 2) / sr
        return t, 20 * np.log10(rms + 1e-10)

    @lru_cache(maxsize=64)
    def _f0_cache(schluessel, sr):
        x = np.frombuffer(schluessel, dtype=np.float64)
        f0, stimmhaft, _ = librosa.pyin(x, fmin=60, fmax=450, sr=sr, frame_length=1024, hop_length=160)
        t = librosa.times_like(f0, sr=sr, hop_length=160)
        return t, f0

    def f0_kontur(x, sr=SR):
        """F0 mit pYIN (Lektion 13); stimmlose Rahmen sind NaN, nicht 0."""
        return _f0_cache(np.asarray(x, dtype=np.float64).tobytes(), sr)

    def silbenkerne(t, I, t_f0=None, f0=None, stille_db=25.0, min_dip=2.0):
        """Silbenkerne nach der Idee von de Jong & Wempe (2009).

        1. Gipfel der Energie-Kontur suchen, die über der Stilleschwelle liegen
           (lautester Wert minus stille_db).
        2. Ein Gipfel zählt nur, wenn die Kontur bis zum nächsten Gipfel um mindestens min_dip dB abfällt.
        3. Optional: nur stimmhafte Gipfel behalten (F0 nicht NaN).
        Gibt (gezählte Zeiten, verworfene Zeiten) zurück.
        """
        from scipy.signal import find_peaks as _fp
        schwelle = np.quantile(I, 0.99) - stille_db
        idx, _ = _fp(I)
        idx = idx[I[idx] > schwelle]
        ok, weg = [], []
        for j, i in enumerate(idx):
            if j + 1 < len(idx):
                dip = np.min(I[i:idx[j + 1] + 1])
                gut = I[i] - dip >= min_dip
            else:
                gut = True
            if gut and f0 is not None:
                k = int(np.argmin(np.abs(t_f0 - t[i])))
                gut = not np.isnan(f0[k])
            (ok if gut else weg).append(t[i])
        # gleich hohe Nachbargipfel (Plateau) nur einmal zählen
        return np.array(ok), np.array(weg)

    def pausen_finden(t, I, stille_db=25.0, min_pause=0.25):
        """Stille Pausen: zusammenhängende Rahmen unter der Stilleschwelle, die mindestens min_pause dauern.
        Stille vor dem ersten und nach dem letzten lauten Rahmen zählt nicht."""
        schwelle = np.quantile(I, 0.99) - stille_db
        laut = I > schwelle
        if not laut.any():
            return [], (0.0, 0.0), []
        erst, letzt = np.argmax(laut), len(laut) - 1 - np.argmax(laut[::-1])
        pausen, kurze, start = [], [], None
        schritt = t[1] - t[0]
        for i in range(erst, letzt + 1):
            if not laut[i] and start is None:
                start = i
            if laut[i] and start is not None:
                a, b = t[start] - schritt / 2, t[i] - schritt / 2
                (pausen if b - a >= min_pause else kurze).append((a, b))
                start = None
        return pausen, (t[erst] - schritt / 2, t[letzt] + schritt / 2), kurze

    def zeitmasse(n_silben, dauer, pausen):
        """Sprechrate, Artikulationsrate, Pausenanteil, Anzahl und mittlere Dauer der Pausen."""
        p = np.array([b - a for a, b in pausen]) if len(pausen) else np.array([])
        pausenzeit = p.sum() if p.size else 0.0
        return dict(
            sprechrate=n_silben / dauer,
            artikulationsrate=n_silben / max(dauer - pausenzeit, 1e-9),
            pausenanteil=pausenzeit / dauer * 100,
            n_pausen=int(p.size),
            mittlere_pause=(p.mean() * 1000 if p.size else np.nan),
        )

    def in_halbtoenen(f0, ref=100.0):
        """Halbtöne relativ zu ref (Lektion 13): 12 * log2(F0 / ref)."""
        return 12 * np.log2(f0 / ref)

    return (
        SR,
        als_wav,
        f0_kontur,
        in_halbtoenen,
        intensitaet_db,
        pausen_finden,
        satz,
        silbenkerne,
        zeitmasse,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Was ist Prosodie?

    **Prosodie** ist alles an der Sprache, was **über den einzelnen Laut hinausgeht**: wie schnell jemand
    spricht, wo und wie lange er Pausen macht, wie die Stimme steigt und fällt (Melodie), welche Silben betont
    werden und wie laut. Die Laute selbst (Lektion 5) sind die **Wörter** eines Liedes; die Prosodie ist
    **Rhythmus und Melodie** dieses Liedes.

    > **Alltagsbeispiel:** Der Satz \"Du kommst morgen.\" kann eine Feststellung sein (Melodie fällt am Ende)
    > oder eine Frage (\"Du kommst morgen?\", Melodie steigt). Die Laute sind identisch, nur die Prosodie
    > ändert die Bedeutung. Und eine Freundin, die am Telefon langsam, leise, mit langen Pausen und flacher
    > Stimme spricht, klingt für dich sofort \"nicht wie sonst\", noch bevor du verstehst, was sie sagt.

    > **Analogie: Autofahrt durch die Stadt.** Stell dir eine Fahrt als Sprechen vor.
    >
    > - Die **Fahrgeschwindigkeit, während das Auto rollt**, ist die **Artikulationsrate**: Wie schnell
    >   bewegen sich Zunge und Lippen, wenn tatsächlich gesprochen wird?
    > - Die **roten Ampeln** sind die **Pausen**: Das Auto steht, die Uhr läuft weiter.
    > - Die **Durchschnittsgeschwindigkeit der ganzen Fahrt** (Strecke durch Gesamtzeit inklusive Ampeln) ist
    >   die **Sprechrate**.
    > - Das **Auf und Ab der Strasse** (Hügel, Täler) ist die **Intonation**, die F0-Kontur.
    >
    > Wer spät ankommt, ist entweder langsam gefahren oder hat lange an Ampeln gestanden. Von aussen sieht
    > man nur die Gesamtzeit. Genau diese Unterscheidung ist klinisch entscheidend.

    Wir messen heute drei Bausteine, die alle mit Werkzeugen aus früheren Lektionen gebaut sind:

    | Baustein | Frage | Werkzeug |
    |---|---|---|
    | Tempo | Wie viele Silben pro Sekunde? | Energie-Kontur, RMS (Lektion 6) |
    | Pausen | Wie oft, wie lang, wo? | Energie-Kontur plus Schwelle (Lektion 6, Ausblick VAD Lektion 17) |
    | Intonation | Wie bewegt sich die Melodie? | F0-Kontur in Halbtönen (Lektion 13) |

    **Wichtig:** Prosodie misst man in **fliessender Sprache** (Vorlesen, Bildbeschreibung, freies Erzählen),
    nicht im ausgehaltenen a aus Lektion 15. Dort gibt es weder Silben noch Pausen noch Satzmelodie.

    ## 2. Tempo: Sprechrate und Artikulationsrate

    Gezählt wird fast immer in **Silben** (nicht Wörtern), weil Wörter unterschiedlich lang sind und Silben
    sich akustisch finden lassen.

    $$\text{Sprechrate} = \frac{\text{Anzahl Silben}}{\text{Gesamtdauer (inklusive Pausen)}}
    \qquad
    \text{Artikulationsrate} = \frac{\text{Anzahl Silben}}{\text{Gesamtdauer} - \text{Pausenzeit}}$$

    **In Worten:** Die Sprechrate teilt die Silben durch die ganze Zeit, die Uhr läuft auch in den Pausen. Die
    Artikulationsrate teilt nur durch die Zeit, in der wirklich gesprochen wird. Sie sagt, wie schnell der
    \"Motor\" (Zunge, Lippen, Kiefer) läuft.

    Beide hängen über den **Pausenanteil** $p$ (Pausenzeit geteilt durch Gesamtzeit) zusammen:

    $$\text{Sprechrate} = \text{Artikulationsrate} \cdot (1 - p)$$

    **In Worten:** Wer 20 Prozent der Zeit schweigt, hat eine Sprechrate, die 20 Prozent unter seiner
    Artikulationsrate liegt. Beispiel: Artikulationsrate 6 Silben pro Sekunde, Pausenanteil 25 Prozent,
    Sprechrate also $6 \cdot 0{,}75 = 4{,}5$ Silben pro Sekunde.

    **Grössenordnung:** Beim Vorlesen eines Textes liegt die Silbenrate im Deutschen bei knapp 6 Silben pro
    Sekunde, im Japanischen oder Spanischen bei fast 8; dafür trägt eine Silbe in diesen Sprachen im Schnitt
    weniger Information, sodass die Informationsrate ähnlich ist (Pellegrino, Coupé & Marsico, 2011). In
    spontaner Sprache ist die Sprechrate wegen der vielen Pausen deutlich niedriger, grob 3 bis 5 Silben pro
    Sekunde. Die Werte hängen stark von Aufgabe, Sprache, Alter und Person ab.

    ## 3. Silben zählen ohne Transkription: die Energie-Kontur

    Von Hand Silben zu zählen ist mühsam. De Jong und Wempe (2009) haben ein Praat-Skript veröffentlicht, das
    Silben **automatisch** zählt, ohne zu wissen, was gesagt wurde. Die Idee nutzt, was du aus Lektion 5 und 6
    weisst: Jede Silbe hat einen **Vokal als Kern**, und Vokale sind die lautesten Teile der Sprache.
    Konsonanten dazwischen sind leiser oder sogar stumm (Verschlusslücke beim p, t, k; Lektion 9). Die
    Energie-Kontur sieht deshalb aus wie eine **Hügelkette**: ein Hügel pro Silbe.

    Der Algorithmus in drei Schritten:

    1. **Energie-Kontur berechnen:** RMS in dB pro Rahmen (Lektion 6), hier 50 ms Hann-Fenster, Schritt 10 ms.
    2. **Gipfel suchen**, die über einer **Stilleschwelle** liegen (lautester Wert minus 25 dB). Ein Gipfel
       zählt nur, wenn die Kontur bis zum nächsten Gipfel um mindestens **2 dB** abfällt (\"Dip\"). Sonst
       wären zwei kleine Wellen auf demselben Vokal zwei Silben.
    3. **Stimmhaftigkeit prüfen:** Ein Gipfel zählt nur, wenn dort eine F0 messbar ist. So wird ein lautes
       s (Rauschquelle, keine Silbe) nicht als Silbe gezählt.

    De Jong und Wempe fanden auf zwei niederländischen Korpora hohe Korrelationen zwischen automatisch und von
    Menschen bestimmter Sprechrate. Wichtig: Das Verfahren ist gut, um **Personen und Aufgaben zu
    vergleichen**, aber es macht im Einzelfall Fehler (zwei verschmolzene Silben, ein lauter Konsonant).

    ### Demo A: Silbenkerne finden

    Ein künstlicher \"Satz\" aus 30 Silben (Konsonant plus Vokal, manche mit Verschlusslücke, manche mit s).
    Grüne Linien: gezählte Silbenkerne. Graue Kreuze: verworfene Gipfel. Schwarze Striche unten: wo die
    Vokale wirklich liegen.
    """)
    return


@app.cell
def _(mo):
    rate_a = mo.ui.slider(3.0, 8.0, value=5.0, step=0.5, label="Artikulationsrate (Silben/s)", show_value=True)
    dip_a = mo.ui.slider(0.0, 6.0, value=2.0, step=0.5, label="Mindest-Dip (dB)", show_value=True)
    stille_a = mo.ui.slider(10, 40, value=25, step=1, label="Stilleschwelle (dB unter Maximum)",
                            show_value=True)
    stimm_a = mo.ui.checkbox(value=True, label="Stimmhaftigkeit prüfen (nur Gipfel mit F0)")
    quelle_a = mo.ui.radio(["stimmhaft", "geflüstert"], value="stimmhaft", label="Quelle", inline=True)
    mo.vstack([mo.hstack([rate_a, dip_a]), mo.hstack([stille_a, stimm_a]), quelle_a])
    return dip_a, quelle_a, rate_a, stille_a, stimm_a


@app.cell
def _(
    SR,
    als_wav,
    dip_a,
    f0_kontur,
    intensitaet_db,
    mo,
    np,
    plt,
    quelle_a,
    rate_a,
    satz,
    silbenkerne,
    stille_a,
    stimm_a,
):
    _x, _w = satz(silbenrate=rate_a.value, n_pausen=2, gefluestert=quelle_a.value == "geflüstert", seed=3)
    _t, _I = intensitaet_db(_x)
    _tf, _f0 = f0_kontur(_x)
    if stimm_a.value:
        _ok, _weg = silbenkerne(_t, _I, _tf, _f0, stille_db=stille_a.value, min_dip=dip_a.value)
    else:
        _ok, _weg = silbenkerne(_t, _I, stille_db=stille_a.value, min_dip=dip_a.value)

    _fig, _ax = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True)
    _ax[0].plot(np.arange(len(_x)) / SR, _x, color="gray", lw=0.4)
    _ax[0].set_title("Wellenform")
    _ax[1].plot(_t, _I, color="tab:blue", lw=1.2, label="Energie-Kontur (dB)")
    _ax[1].axhline(np.quantile(_I, 0.99) - stille_a.value, color="tab:red", ls="--", lw=0.8,
                   label="Stilleschwelle")
    for _k in _ok:
        _ax[1].axvline(_k, color="tab:green", lw=1)
    if len(_weg):
        _ax[1].plot(_weg, np.interp(_weg, _t, _I), "x", color="gray", ms=7, label="verworfen")
    _unten = np.min(_I)
    _ax[1].plot(_w["kerne"], np.full(len(_w["kerne"]), _unten + 2), "|", color="black", ms=14,
                label="wahre Vokalmitte")
    _ax[1].set_xlabel("Zeit (s)")
    _ax[1].set_ylabel("dB")
    _ax[1].legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    _stimmhaft = np.mean(~np.isnan(_f0)) * 100
    mo.vstack([
        _fig,
        mo.md(
            f"Wahre Silben: **{_w['n_silben']}**. Gezählt: **{len(_ok)}**. "
            f"Gemessene Sprechrate: **{len(_ok) / _w['dauer']:.2f}** Silben/s "
            f"(wahr: {_w['n_silben'] / _w['dauer']:.2f}). Anteil stimmhafter F0-Rahmen: {_stimmhaft:.0f} Prozent."
        ),
        mo.audio(als_wav(_x)),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Probiere aus und beobachte:**

    - **Standard (5 Silben/s, Dip 2 dB, 25 dB):** Die Zählung liegt nahe an 30. Einzelne Fehler sind normal.
    - **Rate auf 8 Silben/s:** Die Hügel rücken zusammen, die Vokale werden kurz, pYIN erkennt weniger
      stimmhafte Rahmen, und die Zählung unterschätzt deutlich (bei uns etwa 21 statt 30). Schnelle Sprache
      ist schwerer zu zählen.
    - **Stimmhaftigkeit aus:** Gipfel auf s-Lauten und Bursts werden mitgezählt, es werden zu viele (etwa 37).
      Genau dafür gibt es Schritt 3.
    - **Mindest-Dip:** In unserem sauberen, stimmhaften Kunstsatz ist jeder Vokal ein glatter Hügel, darum
      ändert der Dip hier kaum etwas. Er wird wichtig, sobald die Kontur **zackig** ist, zum Beispiel durch
      Rauschen. Das siehst du beim nächsten Punkt.
    - **Geflüstert, Stimmhaftigkeit an:** Die Zählung bricht auf **null** ein. Die Hügel in der Energie-Kontur
      sind noch da (der Vokaltrakt formt das Rauschen weiter zu Vokalen, Lektion 14), aber **es gibt keine
      F0**, weil die Stimmlippen nicht schwingen. Die Quelle ist Rauschen an der Stimmritze (Lektion 2 und 5).
      Der Stimmhaftigkeits-Test verwirft deshalb jeden Gipfel.
    - **Geflüstert, Stimmhaftigkeit aus:** Jetzt wird gezählt, aber das Rauschen macht die Kontur zackig:
      Mit Dip 0 dB kommen etwa 60 \"Silben\" heraus, mit 2 dB etwa 47, erst mit 6 dB wieder etwa 30.
      **Merke:** Ein Werkzeug, das auf stimmhafte Sprache zugeschnitten ist, liefert beim Flüstern eine
      falsche Sprechrate (fast null oder viel zu hoch, je nach Einstellung). Ehrlich wäre: \"Methode hier
      nicht anwendbar\" oder eine eigens für Flüstern geprüfte Einstellung.

    ## 4. Pausen: Anzahl, Dauer, Verteilung

    Eine **stille Pause** ist ein Abschnitt innerhalb des Sprechens, in dem die Energie unter eine
    Stilleschwelle fällt und der **mindestens eine bestimmte Dauer** hat. Daneben gibt es **gefüllte Pausen**
    (\"äh\", \"ähm\"), die akustisch wie Sprache aussehen und nur mit Transkription oder speziellen Detektoren
    gefunden werden.

    **Warum überhaupt eine Mindestdauer?** Weil es in der Sprache **Stille gibt, die keine Pause ist**: die
    Verschlusslücke vor einem p, t oder k (Lektion 9) dauert typischerweise 50 bis 150 ms. Ohne Mindestdauer
    wäre jedes \"Tante\" voller Pausen.

    **Welche Schwelle?** Hier wird es unbequem. Goldman-Eisler (1968) hat in ihren klassischen Studien zur
    Spontansprache **250 ms** verwendet, und das wurde zur verbreiteten Konvention. De Jong und Wempe (2009)
    nutzen in ihrem Skript 300 ms. Andere Studien nehmen 100, 150 oder 200 ms. Campione und Véronis (2002)
    haben rund 6000 Pausen aus 5,5 Stunden Sprache in fünf Sprachen untersucht und zwei wichtige Dinge
    gefunden:

    1. Pausendauern sind **nicht normalverteilt**, sondern **log-normal**: viele kurze, wenige sehr lange.
       Auf einer logarithmischen Achse erscheinen drei Gruppen: **kurz** (unter 200 ms), **mittel** (200 bis
       1000 ms) und **lang** (über 1 s, nur in spontaner Sprache).
    2. Eine feste Schwelle **schneidet einen Teil der Verteilung ab**. Vergleicht man Gruppen, Sprechstile
       oder Sprachen mit einer willkürlichen Schwelle, kann man zu **völlig falschen Schlüssen** kommen.

    Daraus folgt eine Faustregel für die Statistik: Den **Mittelwert** einer schiefen Verteilung nicht naiv
    vergleichen, sondern Median oder Mittelwert der **logarithmierten** Dauern verwenden.

    **Was man über Pausen misst:**

    - Anzahl der Pausen (pro Minute oder pro 100 Silben)
    - mittlere oder mediane Pausendauer
    - Pausenanteil (Pausenzeit durch Gesamtzeit)
    - **Ort** der Pausen: zwischen Sätzen und an Satzgrenzen ist normal (Atmen, Gliedern); **mitten in einer
      Phrase** oder vor einem Inhaltswort deutet eher auf Planungs- oder Wortfindungsprobleme. Für den Ort
      braucht man allerdings eine Transkription.

    ### Demo B: Pausen finden und die Schwelle verschieben

    Für die Pausensuche nehmen wir ein **kürzeres Fenster (20 ms)** als für die Silben. Ein 50-ms-Fenster
    würde eine Lücke von 80 ms fast ganz zuschmieren (Zeit gegen Frequenz, Lektion 8). Stilleschwelle wieder
    lautester Wert minus 25 dB.
    """)
    return


@app.cell
def _(mo):
    minp_b = mo.ui.slider(0.02, 1.0, value=0.25, step=0.01, label="Mindestdauer einer Pause (s)",
                          show_value=True)
    npaus_b = mo.ui.slider(0, 8, value=4, step=1, label="Eingebaute Pausen", show_value=True)
    pdauer_b = mo.ui.slider(0.1, 1.5, value=0.5, step=0.05, label="Mittlere Dauer der eingebauten Pausen (s)",
                            show_value=True)
    mo.vstack([minp_b, mo.hstack([npaus_b, pdauer_b])])
    return minp_b, npaus_b, pdauer_b


@app.cell
def _(
    SR,
    als_wav,
    intensitaet_db,
    minp_b,
    mo,
    np,
    npaus_b,
    pausen_finden,
    pdauer_b,
    plt,
    satz,
    zeitmasse,
):
    _x, _w = satz(silbenrate=5.0, n_pausen=npaus_b.value, pausendauer=pdauer_b.value, seed=5)
    _t, _I = intensitaet_db(_x, fenster=0.02)   # kurzes Fenster: kurze Lücken nicht verschmieren
    _p, (_a, _b), _kurz = pausen_finden(_t, _I, min_pause=minp_b.value)
    _gem = zeitmasse(_w["n_silben"], _b - _a, _p)
    _wahr = zeitmasse(_w["n_silben"], _w["dauer"], _w["pausen"])

    _fig, _ax = plt.subplots(1, 1, figsize=(11, 3.6))
    _ax.plot(np.arange(len(_x)) / SR, _x, color="gray", lw=0.4)
    for _s, _e in _p:
        _ax.axvspan(_s, _e, color="tab:red", alpha=0.3)
    for _s, _e in _kurz:
        _ax.axvspan(_s, _e, color="tab:orange", alpha=0.25)
    for _s, _e in _w["pausen"]:
        _ax.plot([_s, _e], [0.95, 0.95], color="black", lw=4)
    _ax.set_title("Rot: als Pause gezählt. Orange: Stille, aber kürzer als die Mindestdauer. "
                  "Schwarzer Balken: eingebaute Pause", fontsize=9)
    _ax.set_xlabel("Zeit (s)")
    plt.tight_layout()

    def _f(v, n=2):
        return "n. b." if np.isnan(v) else f"{v:.{n}f}"

    _tab = (
        "| Mass | wahr (Bauplan) | gemessen |\n|---|---|---|\n"
        f"| Anzahl Pausen | {_wahr['n_pausen']} | {_gem['n_pausen']} |\n"
        f"| mittlere Pausendauer (ms) | {_f(_wahr['mittlere_pause'], 0)} | {_f(_gem['mittlere_pause'], 0)} |\n"
        f"| Pausenanteil (%) | {_wahr['pausenanteil']:.1f} | {_gem['pausenanteil']:.1f} |\n"
        f"| Sprechrate (Silben/s) | {_wahr['sprechrate']:.2f} | {_gem['sprechrate']:.2f} |\n"
        f"| Artikulationsrate (Silben/s) | {_wahr['artikulationsrate']:.2f} | {_gem['artikulationsrate']:.2f} |\n"
    )
    mo.vstack([_fig, mo.md(_tab), mo.audio(als_wav(_x))])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Probiere aus:**

    - **Mindestdauer 0,25 s:** Die eingebauten Pausen werden gefunden, die Verschlusslücken (orange) nicht.
    - **Mindestdauer auf 0,05 s:** Plötzlich gibt es viel mehr \"Pausen\", ihre mittlere Dauer sinkt stark, die
      Artikulationsrate steigt. Die Person hat sich nicht verändert, nur die Schwelle.
    - **Eingebaute Pausen 0, Mindestdauer 0,05 s:** Ein Satz ganz ohne Pausen hat trotzdem \"Pausen\": die
      Verschlusslücken.
    - **Mindestdauer 0,8 s, Pausendauer 0,5 s:** Echte Pausen verschwinden, die Artikulationsrate wird zu
      niedrig, weil Pausenzeit als Sprechzeit zählt.
    - Die **Sprechrate** ändert sich mit der Schwelle praktisch nicht (Silben durch Gesamtzeit). Die
      Schwelle verschiebt nur, wie die Zeit zwischen \"Artikulation\" und \"Pause\" aufgeteilt wird.

    ### Demo C: Pausenverteilungen zweier Gruppen und die Macht der Schwelle

    Wir simulieren die Pausen von zwei Gruppen (je 2000 Pausen) als Mischung aus **kurzen** und **langen**
    log-normalen Pausen, wie sie Campione und Véronis (2002) beschreiben. Gruppe B hat **mehr lange
    Pausen**, aber auch mehr kurze. Die Achse ist logarithmisch.
    """)
    return


@app.cell
def _(mo):
    schwelle_c = mo.ui.slider(0.05, 1.0, value=0.25, step=0.05, label="Pausenschwelle (s)", show_value=True)
    lang_c = mo.ui.slider(0.1, 0.7, value=0.45, step=0.05, label="Anteil langer Pausen in Gruppe B",
                          show_value=True)
    mo.hstack([schwelle_c, lang_c])
    return lang_c, schwelle_c


@app.cell
def _(lang_c, mo, np, plt, schwelle_c):
    _rng = np.random.default_rng(7)

    def _gruppe(n, anteil_lang, kurz_median, lang_median):
        _lang = _rng.random(n) < anteil_lang
        return np.where(_lang, _rng.lognormal(np.log(lang_median), 0.55, n),
                        _rng.lognormal(np.log(kurz_median), 0.45, n))

    _A = _gruppe(2000, 0.25, 0.12, 0.55)
    _B = _gruppe(2600, lang_c.value, 0.10, 0.75)
    _s = schwelle_c.value
    _bins = np.logspace(np.log10(0.03), np.log10(5), 50)

    _fig, _ax = plt.subplots(1, 1, figsize=(11, 3.6))
    _ax.hist(_A, bins=_bins, alpha=0.5, label="Gruppe A", color="tab:blue")
    _ax.hist(_B, bins=_bins, alpha=0.5, label="Gruppe B", color="tab:orange")
    _ax.axvline(_s, color="tab:red", ls="--", label="Schwelle")
    _ax.axvspan(0.03, _s, color="gray", alpha=0.15)
    _ax.set_xscale("log")
    _ax.set_xlabel("Pausendauer (s), logarithmische Achse")
    _ax.set_ylabel("Anzahl")
    _ax.legend(fontsize=8)
    _ax.set_title("Alles links der Schwelle (grau) wird nicht als Pause gezählt")
    plt.tight_layout()

    def _masse(p):
        _q = p[p >= _s]
        return len(_q), np.mean(_q) * 1000, np.median(_q) * 1000

    _na, _ma, _mda = _masse(_A)
    _nb, _mb, _mdb = _masse(_B)
    mo.vstack([
        _fig,
        mo.md(
            "| | Gruppe A | Gruppe B | Verhältnis B/A |\n|---|---|---|---|\n"
            f"| gezählte Pausen | {_na} | {_nb} | {_nb / max(_na, 1):.2f} |\n"
            f"| mittlere Dauer (ms) | {_ma:.0f} | {_mb:.0f} | {_mb / _ma:.2f} |\n"
            f"| mediane Dauer (ms) | {_mda:.0f} | {_mdb:.0f} | {_mdb / _mda:.2f} |\n"
        ),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Was du sehen solltest:** Die Verteilungen haben zwei Buckel (kurz und lang). Verschiebst du die Schwelle
    von 0,05 auf 0,5 s, ändert sich nicht nur, **wie viele** Pausen gezählt werden, sondern auch das
    **Verhältnis** zwischen den Gruppen. Bei niedriger Schwelle dominieren die vielen kurzen Pausen und die
    mittlere Dauer liegt bei beiden Gruppen niedrig; bei hoher Schwelle vergleicht man fast nur noch die langen
    Pausen. Mit den Standardwerten: Bei 0,1 s hat Gruppe B etwa **1,25-mal so viele** Pausen wie A, die aber
    im Mittel **fast doppelt so lang** sind. Bei 0,5 s hat B **mehr als dreimal so viele** Pausen, die im
    Mittel aber nur noch **etwa 1,2-mal so lang** sind. Dieselben Daten, zwei ganz verschiedene Geschichten
    (\"B pausiert länger\" gegen \"B pausiert öfter\"). Zwei Studien mit unterschiedlicher Schwelle können an denselben Menschen unterschiedliche
    Effektstärken finden. Eine neuere Alzheimer-Studie hat deshalb die Schwelle **aus den Daten** bestimmt
    (Schnittpunkt der zwei log-normalen Buckel, bei ihr etwa 180 ms), statt sie festzulegen (He et al., 2025).

    ## 5. Intonation: die F0-Kontur als Melodie

    In Lektion 13 hast du F0 pro Rahmen gemessen und gelernt, Hertz in **Halbtöne** umzurechnen:

    $$\text{ST} = 12 \cdot \log_2\!\left(\frac{F_0}{F_{\text{ref}}}\right)$$

    **In Worten:** Wie viele Klaviertasten liegt dieser Ton über (oder unter) dem Bezugston? 12 Halbtöne sind
    eine Oktave, also eine Verdopplung der Frequenz.

    In Lektion 15 war die langsame Bewegung der F0 ein Störfaktor für Jitter. Hier ist sie das **Signal**:

    - **Deklination:** Über eine Äusserung sinkt F0 meist langsam ab, weil der Luftdruck aus der Lunge
      nachlässt ('t Hart, Collier & Cohen, 1990).
    - **Akzente:** Betonte Silben bekommen oft einen Tonhöhengipfel.
    - **Phrasenende:** fallend bei Aussagen, oft steigend bei Ja/Nein-Fragen.
    - **Tonhöhenumfang (Range):** Wie weit bewegt sich die Melodie insgesamt? Eine lebendige Stimme bewegt
      sich über mehrere Halbtöne, eine **monotone** über wenige.

    **Warum Halbtöne und nicht Hertz?** Eine Frauenstimme um 220 Hz, die dieselbe Melodie singt wie eine
    Männerstimme um 110 Hz, schwankt in Hertz doppelt so stark, in Halbtönen aber gleich (Demo D). Wer in
    Hertz vergleicht, findet scheinbar \"monotone Männer\". Darum wird Monotonie als **Standardabweichung der
    F0 in Halbtönen** oder als **Umfang zwischen dem 10. und 90. Perzentil** angegeben. Das Perzentil-Mass ist
    robuster gegen einzelne Oktavfehler (Lektion 13) als Minimum und Maximum.

    **Stimmlose Rahmen:** F0 existiert nur, wo die Stimmlippen schwingen. Stimmlose Laute, Pausen und
    Flüstern ergeben **NaN** (Lektion 13), und alle Masse werden nur über die stimmhaften Rahmen berechnet.
    Beim Flüstern gibt es gar keine F0-Kontur. Die Intonation ist dann für die Messung unsichtbar, obwohl
    Zuhörer Fragen und Aussagen beim Flüstern teilweise noch unterscheiden können, weil sich Formanten und
    Lautstärke mitbewegen.

    ### Demo D: Melodie, Monotonie und Halbtöne
    """)
    return


@app.cell
def _(mo):
    umfang_d = mo.ui.slider(0.0, 10.0, value=4.0, step=0.5, label="Akzent-Umfang (Halbtöne)", show_value=True)
    dekl_d = mo.ui.slider(-8.0, 2.0, value=-3.0, step=0.5, label="Deklination über den Satz (Halbtöne)",
                          show_value=True)
    stimme_d = mo.ui.radio({"Männerstimme (110 Hz)": 110.0, "Frauenstimme (220 Hz)": 220.0},
                           value="Männerstimme (110 Hz)", label="Stimme", inline=True)
    mo.vstack([mo.hstack([umfang_d, dekl_d]), stimme_d])
    return dekl_d, stimme_d, umfang_d


@app.cell
def _(
    als_wav,
    dekl_d,
    f0_kontur,
    in_halbtoenen,
    mo,
    np,
    plt,
    satz,
    stimme_d,
    umfang_d,
):
    _ergebnisse = {}
    for _name, _f0s in [("Mann", 110.0), ("Frau", 220.0)]:
        _x, _ = satz(silbenrate=5.0, n_pausen=2, f0_start=_f0s, umfang_st=umfang_d.value,
                     deklination_st=dekl_d.value, seed=11)
        _t, _f0 = f0_kontur(_x)
        _ergebnisse[_name] = (_x, _t, _f0)
    _wahl = "Mann" if stimme_d.value == 110.0 else "Frau"
    _x, _t, _f0 = _ergebnisse[_wahl]
    _st = in_halbtoenen(_f0, ref=100.0)

    _fig, _ax = plt.subplots(1, 2, figsize=(12, 3.6))
    _ax[0].plot(_t, _f0, ".", ms=2.5, color="tab:blue")
    _ax[0].set_ylabel("F0 (Hz)")
    _ax[0].set_xlabel("Zeit (s)")
    _ax[0].set_title(f"F0-Kontur ({_wahl}) in Hertz, Lücken = stimmlos (NaN)")
    _ok = ~np.isnan(_st)
    _ax[1].plot(_t, _st, ".", ms=2.5, color="tab:purple")
    if _ok.sum() > 2:
        _m, _c = np.polyfit(_t[_ok], _st[_ok], 1)
        _ax[1].plot(_t, _m * _t + _c, color="black", lw=1, ls="--",
                    label=f"Trendlinie: {_m:.2f} Halbtöne pro s")
        _ax[1].legend(fontsize=8)
    _ax[1].set_ylabel("Halbtöne über 100 Hz")
    _ax[1].set_xlabel("Zeit (s)")
    _ax[1].set_title("Dieselbe Kontur in Halbtönen")
    plt.tight_layout()

    def _mass(f0):
        _v = f0[~np.isnan(f0)]
        _s = in_halbtoenen(_v)
        return np.std(_v), np.std(_s), np.percentile(_s, 90) - np.percentile(_s, 10)

    _zm = _mass(_ergebnisse["Mann"][2])
    _zf = _mass(_ergebnisse["Frau"][2])
    mo.vstack([
        _fig,
        mo.md(
            "| | Männerstimme | Frauenstimme |\n|---|---|---|\n"
            f"| F0-Standardabweichung (Hz) | {_zm[0]:.1f} | {_zf[0]:.1f} |\n"
            f"| F0-Standardabweichung (Halbtöne) | {_zm[1]:.2f} | {_zf[1]:.2f} |\n"
            f"| Umfang 10. bis 90. Perzentil (Halbtöne) | {_zm[2]:.2f} | {_zf[2]:.2f} |\n"
        ),
        mo.audio(als_wav(_x)),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Probiere aus:**

    - **Akzent-Umfang 0, Deklination 0:** Die Melodie ist fast flach, die Standardabweichung in Halbtönen geht
      gegen null. So klingt **Monotonie**: roboterhaft, emotionslos.
    - **Akzent-Umfang 8:** Lebhafte, fast übertriebene Melodie.
    - **Vergleiche die Tabelle:** In Hertz schwankt die Frauenstimme etwa **doppelt so stark** wie die
      Männerstimme, in Halbtönen fast **gleich**. Die Melodie ist identisch, nur eine Oktave höher.
    - **Deklination auf minus 8:** Die Trendlinie zeigt den Abfall über den Satz. Sie beeinflusst die
      Standardabweichung mit: Ein Teil der \"Variabilität\" ist einfach der langsame Abfall, nicht Lebendigkeit.

    ## 6. Fehlerquellen und Grenzen

    - **Aufgabe bestimmt alles.** Vorlesen, Bildbeschreibung und freies Erzählen ergeben andere Sprechraten,
      Pausenmuster und Melodien. Vergleiche nur gleiche Aufgaben (wie bei Rusz et al., 2013, für den
      Vokalraum in Lektion 14).
    - **Stilleschwelle hängt an der Aufnahme.** Raumrauschen hebt den Boden der Energie-Kontur an (Lektion 6
      und 15). Leise Pausen verschwinden dann im Rauschen, oder leise Sprecher werden zu \"Pause\". Die
      Schwelle relativ zum lautesten Wert (minus 25 dB) hilft, löst das Problem aber nicht ganz. Robustere
      Sprach-Stille-Trennung lernst du in **Lektion 17 (VAD)**.
    - **Pausenschwelle ist willkürlich** (Demo B, C). Immer berichten, welche verwendet wurde, und bei
      Gruppenvergleichen dieselbe nehmen; besser log-Dauern oder Verteilungen vergleichen.
    - **Gefüllte Pausen** (\"äh\") sind für die Energie-Kontur Sprache. Sie erhöhen scheinbar die
      Artikulationsrate und senken die Pausenzählung.
    - **Gesprächspartner im Signal.** In Interviews müssen die Sprechanteile getrennt werden (Diarisierung,
      Lektion 25), sonst wird die Pause der einen Person zur Rede der anderen.
    - **F0-Fehler übertragen sich.** Ein Oktavfehler (Lektion 13) erzeugt einen Sprung von 12 Halbtönen und
      bläst die F0-Variabilität auf. Perzentil-Umfang und plausible pitch floor und ceiling helfen.
    - **Sprache, Dialekt, Alter, Persönlichkeit:** Manche Menschen sprechen einfach langsam oder monoton.
      Darum sind **Verläufe bei derselben Person** (vor und nach Therapie) oft aussagekräftiger als ein
      einzelner Vergleich mit Normwerten.

    ## 7. Klinische Anwendung: Sprache als Biomarker

    Prosodie ist eines der vielversprechendsten Gebiete für Sprach-Biomarker, weil sie **motorische**,
    **kognitive** und **emotionale** Vorgänge zugleich widerspiegelt und in alltäglicher Sprache gemessen
    werden kann.

    **Depression.** Die Übersicht von Cummins et al. (2015) beschreibt ein wiederkehrendes Muster:
    **langsamere Sprache, mehr und längere Pausen, weniger Melodie** (monoton). Das passt zur
    **psychomotorischen Verlangsamung**, einem Kernsymptom. Cannizzaro et al. (2004) fanden in einer kleinen
    Pilotstudie (7 Personen) eine starke negative Korrelation zwischen Sprechrate und Schweregrad auf der
    Hamilton-Skala. Mundt et al. (2012) haben bei 105 Erwachsenen mit Depression über ein **automatisches
    Telefonsystem** gezeigt, dass sich Sprachmuster (unter anderem Pausen und Sprechrate) bei Personen, denen
    die Behandlung half, deutlich veränderten, bei Nicht-Respondern kaum oder in die andere Richtung. Das
    Telefon reicht hier, weil Zeitmasse kaum unter 8 kHz Abtastung leiden, anders als Jitter (Lektion 15).

    **Parkinson.** Man erwartet vielleicht einfach \"langsamer\". Die Daten sind überraschender: Skodda und
    Schlegel (2008) liessen 121 Personen mit Parkinson und 70 Gesunde einen Text vorlesen. Die
    **Artikulationsrate** unterschied sich insgesamt **nicht**, aber die Patientinnen und Patienten
    **beschleunigten** im Lauf des Textes stärker und machten **weniger Pausen** (eine Rhythmusstörung, die an
    das Trippeln beim Gehen erinnert). Die Analogie mit dem Auto zeigt, warum man Artikulationsrate und Pausen
    trennen muss: Die Gesamtzeit allein hätte diesen Befund verdeckt. Rusz et al. (2011) fanden bei früher,
    unbehandelter Parkinson-Krankheit die **Monotonie** (geringe F0-Variabilität in fliessender Sprache,
    Lektion 13) als stärkstes Merkmal. Hlavnička et al. (2017) haben Zeit- und Pausenmasse aus fliessender
    Sprache **vollautomatisch** gemessen und schon bei Menschen mit REM-Schlaf-Verhaltensstörung, einem
    Frühzeichen, das oft Jahre vor Parkinson auftritt, Auffälligkeiten gefunden.

    **Alzheimer und leichte kognitive Störung.** Hier sind Pausen ein Fenster ins **Planen und Wortfinden**.
    Pistono et al. (2016) fanden bei 15 Personen mit leichter kognitiver Störung durch Alzheimer insgesamt
    nicht mehr Pausen als bei Gesunden, aber **mehr Pausen zwischen Äusserungen**, die mit dem episodischen
    Gedächtnis zusammenhingen. Pastoriza-Domínguez et al. (2021) beschrieben die Pausendauern mit einer
    **log-normalen Verteilung**, deren Parameter sich von Gesunden über leichte kognitive Störung bis Alzheimer
    in Richtung längerer und variablerer Pausen verschoben. He et al. (2025) fanden in 4473 Pausen zwei
    Gruppen (kurz und lang, Grenze etwa 180 ms), und beide hingen mit Tau und Amyloid zusammen.

    **Vorsicht bei der Deutung:** Langsames, pausenreiches, monotones Sprechen ist **nicht spezifisch**. Es
    passt zu Depression, Parkinson, Müdigkeit, Medikamenten, Nervosität, einer Fremdsprache oder einfach
    einem ruhigen Temperament. Ein Prosodie-Mass allein ist keine Diagnose; es ist ein Baustein, der mit
    anderen Merkmalen und vor allem im **Verlauf bei derselben Person** Bedeutung bekommt.

    ## 8. Wichtige Zahlen und Faustregeln

    | Grösse | Wert |
    |---|---|
    | Sprechrate | Silben durch Gesamtzeit inklusive Pausen |
    | Artikulationsrate | Silben durch Sprechzeit ohne Pausen |
    | Zusammenhang | Sprechrate = Artikulationsrate mal (1 minus Pausenanteil) |
    | Silbenrate beim Vorlesen | Deutsch knapp 6 Silben/s, Japanisch und Spanisch fast 8 (Pellegrino et al., 2011) |
    | Spontane Sprechrate | grob 3 bis 5 Silben/s, stark aufgaben- und personenabhängig |
    | Silbenkern-Erkennung | Stille minus 25 dB, Mindest-Dip 2 dB, nur stimmhafte Gipfel (de Jong & Wempe, 2009) |
    | Pausenschwelle | Konvention 250 ms (Goldman-Eisler, 1968); auch 100 bis 300 ms üblich |
    | Verschlusslücke p, t, k | etwa 50 bis 150 ms Stille, keine Pause |
    | Pausenkategorien | kurz unter 200 ms, mittel 200 bis 1000 ms, lang über 1 s (Campione & Véronis, 2002) |
    | Verteilung | log-normal: Median oder Mittel der log-Dauern statt einfachem Mittelwert |
    | Monotonie | F0-Standardabweichung oder Umfang 10. bis 90. Perzentil in Halbtönen |
    | Fenster für Energie-Kontur | etwa 50 ms für Silben, etwa 20 ms für Pausen, Schritt 10 ms |

    ## 9. Typische Fehler und Missverständnisse

    - **Sprechrate und Artikulationsrate verwechseln.** \"Spricht langsamer\" kann heissen: langsamer Motor
      oder mehr Ampeln. Klinisch sind das verschiedene Dinge.
    - **Die Pausenschwelle nicht berichten** oder zwischen Gruppen unterschiedliche Schwellen verwenden.
    - **Mittelwerte von Pausendauern** mit Tests vergleichen, die Normalverteilung voraussetzen.
    - **Verschlusslücken als Pausen zählen** (Schwelle zu niedrig).
    - **F0-Variabilität in Hertz** zwischen Männern und Frauen vergleichen.
    - **Stimmlose Rahmen als F0 = 0** in die Standardabweichung aufnehmen: riesige Scheinvariabilität.
    - **Beim Flüstern** eine Sprechrate von fast null oder \"keine Melodie\" berichten, obwohl das Werkzeug
      schlicht nur stimmhafte Silben erkennt.
    - **Prosodie aus einem ausgehaltenen Vokal** messen wollen.
    - **Einen langsamen, monotonen Befund als Diagnose** lesen; er ist unspezifisch.

    ## 10. Bezug zu anderen Lektionen

    - **Lektion 2 und 5:** Rauschquelle beim Flüstern und bei s; der Vokal als lautester Teil der Silbe.
    - **Lektion 6:** RMS und dB als Energie-Kontur, Stille, Mikrofonabstand.
    - **Lektion 8:** Fensterlänge der Energie-Kontur (50 ms glättet die Perioden weg, lässt die Silben stehen).
    - **Lektion 9:** Verschlusslücke im Spektrogramm.
    - **Lektion 10:** Glättung als Tiefpass auf der Energie-Kontur.
    - **Lektion 13:** F0, Halbtöne, NaN, Oktavfehler, Monotonie bei Parkinson und Depression.
    - **Lektion 15:** Die langsamen F0-Änderungen, die RAP und PPQ5 herausrechnen, sind hier das Signal.
    - **Ausblick:** Lektion 17 (VAD: Sprache von Stille und Lärm trennen), Lektion 18 (Zeit- und
      F0-Merkmale in eGeMAPS; Eyben et al., 2016), Lektion 25 (Diarisierung), Lektion 27 (Biomarker).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 11. Übung: Hat die Therapie das Tempo verändert, oder die Pausen?

    Eine Person mit Depression beschreibt vor und nach acht Wochen Behandlung jeweils 60 Sekunden lang ein
    Bild. Ein Programm hat gemessen, wie viele Silben gesprochen wurden, und die Dauer **jeder stillen
    Lücke** (in Sekunden) aufgelistet. Die Daten stehen in `therapie["vorher"]` und `therapie["nachher"]`.

    Schreibe drei Funktionen:

    1. `meine_sprechrate(silben, dauer)`: Silben durch Gesamtdauer.
    2. `meine_artikulationsrate(silben, dauer, luecken, min_pause)`: Nur Lücken, die mindestens `min_pause`
       dauern, zählen als Pause. Silben durch (Gesamtdauer minus Pausenzeit).
    3. `mein_pausenanteil(dauer, luecken, min_pause)`: Pausenzeit durch Gesamtdauer, in Prozent.

    Die Zelle darunter rechnet mit einer Schwelle von 250 ms und von 150 ms.

    **Fragen dazu:** (a) Ist die Sprechrate gestiegen? (b) Kommt das eher von schnellerer Artikulation oder von
    weniger Pausen? (c) Wie verändern sich deine Schlussfolgerungen, wenn du die Schwelle von 250 auf 150 ms
    senkst?
    """)
    return


@app.cell
def _():
    therapie = {
        "vorher": dict(
            dauer=60.0, silben=210,
            luecken=[0.12, 0.18, 0.95, 1.40, 0.22, 0.65, 2.10, 0.30, 0.14, 1.80, 0.75, 0.26,
                     1.20, 0.16, 0.90, 2.40, 0.45, 0.11, 1.60, 0.85, 0.33, 1.05, 0.19, 0.70],
        ),
        "nachher": dict(
            dauer=60.0, silben=265,
            luecken=[0.13, 0.40, 0.15, 0.62, 0.28, 0.17, 0.90, 0.12, 0.35, 0.55, 0.21, 0.80,
                     0.14, 0.48, 0.19, 0.70, 0.31, 0.16],
        ),
    }
    return (therapie,)


@app.cell
def _(mo, therapie):
    # DEINE LÖSUNG
    def meine_sprechrate(silben, dauer):
        return None  # hier ausfüllen

    def meine_artikulationsrate(silben, dauer, luecken, min_pause):
        return None  # hier ausfüllen

    def mein_pausenanteil(dauer, luecken, min_pause):
        return None  # hier ausfüllen

    _zeilen = []
    for _schwelle in (0.25, 0.15):
        for _name, _d in therapie.items():
            _w = [meine_sprechrate(_d["silben"], _d["dauer"]),
                  meine_artikulationsrate(_d["silben"], _d["dauer"], _d["luecken"], _schwelle),
                  mein_pausenanteil(_d["dauer"], _d["luecken"], _schwelle)]
            if any(v is None for v in _w):
                _zeilen = None
                break
            _zeilen.append(f"| {int(_schwelle * 1000)} ms | {_name} | {_w[0]:.2f} | {_w[1]:.2f} | {_w[2]:.1f} |")
        if _zeilen is None:
            break
    if _zeilen is None:
        _out = mo.md("*Noch nicht ausgefüllt.*")
    else:
        _out = mo.md("| Schwelle | Aufnahme | Sprechrate | Artikulationsrate | Pausenanteil % |\n"
                     "|---|---|---|---|---|\n" + "\n".join(_zeilen))
    _out
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion({
        "Lösung anzeigen": mo.md(r"""
```python
def meine_sprechrate(silben, dauer):
    return silben / dauer

def meine_artikulationsrate(silben, dauer, luecken, min_pause):
    pausenzeit = sum(l for l in luecken if l >= min_pause)
    return silben / (dauer - pausenzeit)

def mein_pausenanteil(dauer, luecken, min_pause):
    pausenzeit = sum(l for l in luecken if l >= min_pause)
    return pausenzeit / dauer * 100
```

Ergebnisse (gerundet):

| Schwelle | Aufnahme | Sprechrate | Artikulationsrate | Pausenanteil % |
|---|---|---|---|---|
| 250 ms | vorher | 3,50 | 4,96 | 29,5 |
| 250 ms | nachher | 4,42 | 4,85 | 9,0 |
| 150 ms | vorher | 3,50 | 5,05 | 30,7 |
| 150 ms | nachher | 4,42 | 4,93 | 10,5 |

**(a)** Ja, die Sprechrate ist von 3,5 auf etwa 4,4 Silben pro Sekunde gestiegen, also um rund
25 Prozent.

**(b)** Die Artikulationsrate hat sich kaum verändert (etwa 5,0 vorher, 4,9 nachher). Der \"Motor\" läuft
fast gleich schnell, sogar minimal langsamer. Der Gewinn kommt fast ganz aus den **Pausen**: Der Pausenanteil fiel von etwa 30 auf etwa
9 Prozent, vor allem, weil die langen Pausen über 1 s verschwunden sind. Mit der Formel:
4,96 mal (1 minus 0,295) ergibt 3,50.

**(c)** Mit 150 ms zählen ein paar kurze Lücken zusätzlich als Pause. Pausenanteil und Artikulationsrate
steigen ein wenig, die **Sprechrate bleibt exakt gleich** (sie braucht keine Schwelle). Die Hauptaussage
(weniger Pausen, gleiches Tempo) bleibt hier stabil, weil der Unterschied in den langen Pausen steckt. Bei
Gruppen, die sich vor allem in kurzen Pausen unterscheiden, könnte die Schwelle die Aussage aber kippen
(Demo C). Darum: Schwelle immer angeben und nur gleich gemessene Werte vergleichen.
""")
    })
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 12. Verständnisfragen

    Beantworte jede Frage **in eigenen Worten** und kopiere die Antworten danach in den Chat.

    **Frage 1.** Erkläre einem Kollegen ohne Technikhintergrund mit einer **eigenen** Analogie (nicht die
    Autofahrt), was der Unterschied zwischen **Sprechrate** und **Artikulationsrate** ist. Warum kann man an der
    Sprechrate allein nicht erkennen, ob jemand \"langsamer denkt\" oder \"langsamer spricht\"?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_1 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_1, mo.accordion({"Hinweis": mo.md(
        "Denk an etwas, das abwechselnd arbeitet und stillsteht: ein Fliessband mit Unterbrüchen, ein Läufer, "
        "der an Kreuzungen wartet, eine Kassiererin zwischen zwei Kunden. Was entspricht der Arbeitsgeschwindigkeit, "
        "was den Unterbrüchen? Und welche der beiden Grössen hätte eher mit Planen und Wortfinden zu tun, "
        "welche eher mit der Motorik von Zunge und Lippen?"
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Frage 2.** Zwei Forschungsgruppen untersuchen Pausen bei Alzheimer an **denselben** Aufnahmen. Gruppe 1
    zählt Pausen ab 100 ms, Gruppe 2 ab 500 ms. Gruppe 1 findet kaum einen Unterschied zu Gesunden, Gruppe 2
    einen deutlichen. Was würde passieren, wenn beide Gruppen dieselbe Schwelle nähmen, und warum können die
    Ergebnisse so verschieden sein? Erkläre, was die Form der Pausenverteilung damit zu tun hat und was du
    statt einer festen Schwelle vorschlagen würdest.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_2 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_2, mo.accordion({"Hinweis": mo.md(
        "Spiele Demo C mit Schwelle 0,1 und 0,5 s. Welche Pausen dominieren bei der niedrigen Schwelle "
        "zahlenmässig, welche bleiben bei der hohen übrig? In welchem Teil der Verteilung steckt der "
        "Unterschied zwischen den Gruppen? Denk auch an Campione und Véronis und an die datengetriebene "
        "Schwelle von He et al."
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Frage 3.** Eine Person **flüstert** einen Text. Das Programm aus Demo A meldet eine Sprechrate von fast
    null Silben pro Sekunde und \"keine Satzmelodie\". Warum ist beides falsch, obwohl man die Person gut
    versteht? Erkläre mit dem Quelle-Filter-Modell, welche Quelle beim Flüstern arbeitet, was der Filter
    damit macht und welcher Schritt des Silbenzählers deshalb scheitert. Was würdest du stattdessen berichten?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_3 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_3, mo.accordion({"Hinweis": mo.md(
        "Wie viele Quellen gibt es (Lektion 2 und 5)? Welche fehlt beim Flüstern, welche bleibt? Sind die "
        "Hügel in der Energie-Kontur beim Flüstern noch da (Demo A, geflüstert, Stimmhaftigkeit aus)? Welcher "
        "der drei Schritte von de Jong und Wempe braucht eine F0? Und: Ist 'nicht messbar' dasselbe wie 'null'?"
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Literatur

    - Campione, E., & Véronis, J. (2002). A large-scale multilingual study of silent pause duration. In *Proceedings of Speech Prosody 2002* (S. 199 bis 202). Aix-en-Provence. doi:10.21437/SpeechProsody.2002-35
    - Cannizzaro, M., Harel, B., Reilly, N., Chappell, P., & Snyder, P. J. (2004). Voice acoustical measurement of the severity of major depression. *Brain and Cognition, 56*(1), 30 bis 35. doi:10.1016/j.bandc.2004.05.003
    - Cummins, N., Scherer, S., Krajewski, J., Schnieder, S., Epps, J., & Quatieri, T. F. (2015). A review of depression and suicide risk assessment using speech analysis. *Speech Communication, 71*, 10 bis 49. doi:10.1016/j.specom.2015.03.004
    - de Jong, N. H., & Wempe, T. (2009). Praat script to detect syllable nuclei and measure speech rate automatically. *Behavior Research Methods, 41*(2), 385 bis 390. doi:10.3758/BRM.41.2.385
    - Eyben, F., Scherer, K. R., Schuller, B. W., et al. (2016). The Geneva Minimalistic Acoustic Parameter Set (GeMAPS) for voice research and affective computing. *IEEE Transactions on Affective Computing, 7*(2), 190 bis 202.
    - Goldman-Eisler, F. (1968). *Psycholinguistics: Experiments in Spontaneous Speech.* London: Academic Press.
    - He, D., Xu, L., et al. (2025). Automated bimodal pause analysis for acoustic markers of cognitive decline and Alzheimer's disease in connected speech. *Alzheimer's & Dementia*. doi:10.1002/alz.70635
    - Hlavnička, J., Čmejla, R., Tykalová, T., Šonka, K., Růžička, E., & Rusz, J. (2017). Automated analysis of connected speech reveals early biomarkers of Parkinson's disease in patients with rapid eye movement sleep behaviour disorder. *Scientific Reports, 7*, 12. doi:10.1038/s41598-017-00047-5
    - Mundt, J. C., Vogel, A. P., Feltner, D. E., & Lenderking, W. R. (2012). Vocal acoustic biomarkers of depression severity and treatment response. *Biological Psychiatry, 72*(7), 580 bis 587. doi:10.1016/j.biopsych.2012.03.015
    - Pastoriza-Domínguez, P., Torre, I. G., Diéguez-Vide, F., et al. (2021). Speech pause distribution as an early marker for Alzheimer's disease. *Speech Communication, 136*, 107 bis 117. doi:10.1016/j.specom.2021.11.009
    - Pellegrino, F., Coupé, C., & Marsico, E. (2011). A cross-language perspective on speech information rate. *Language, 87*(3), 539 bis 558.
    - Peterson, G. E., & Barney, H. L. (1952). Control methods used in a study of the vowels. *Journal of the Acoustical Society of America, 24*(2), 175 bis 184.
    - Pistono, A., Jucla, M., Barbeau, E. J., et al. (2016). Pauses during autobiographical discourse reflect episodic memory processes in early Alzheimer's disease. *Journal of Alzheimer's Disease, 50*(3), 687 bis 698. doi:10.3233/JAD-150408
    - Rusz, J., Cmejla, R., Ruzickova, H., & Ruzicka, E. (2011). Quantitative acoustic measurements for characterization of speech and voice disorders in early untreated Parkinson's disease. *Journal of the Acoustical Society of America, 129*(1), 350 bis 367. doi:10.1121/1.3514381
    - Rusz, J., Cmejla, R., Tykalova, T., et al. (2013). Imprecise vowel articulation as a potential early marker of Parkinson's disease: Effect of speaking task. *Journal of the Acoustical Society of America, 134*(3), 2171 bis 2181.
    - Skodda, S., & Schlegel, U. (2008). Speech rate and rhythm in Parkinson's disease. *Movement Disorders, 23*(7), 985 bis 992. doi:10.1002/mds.21996
    - 't Hart, J., Collier, R., & Cohen, A. (1990). *A Perceptual Study of Intonation: An Experimental-Phonetic Approach to Speech Melody.* Cambridge: Cambridge University Press.
    """)
    return


if __name__ == "__main__":
    app.run()
