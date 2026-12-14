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
    from scipy.signal import butter, lfilter, sosfilt

    # Chrome kennt den WAV-Namen von Python 3.14 nicht. Ohne diese Zeile bleiben die Töne stumm.
    mimetypes.add_type("audio/wav", ".wav")

    return butter, io, lfilter, mo, np, plt, sosfilt, wavfile


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lektion 06: Merkmale im Zeitbereich (Energie, RMS, Nulldurchgangsrate)

    *Modul 2: Signalverarbeitung*

    **Rückblick:** In Lektion 5 haben wir Laute nach Quelle unterschieden: stimmhaft (Stimmton,
    Energie tief) und stimmlos (Rauschen, Energie hoch). Heute machen wir diesen Unterschied
    zum ersten Mal **messbar**, mit zwei sehr einfachen Zahlen direkt aus der Wellenform.

    ## Lernziele

    Nach dieser Lektion kannst du

    1. erklären, warum man Sprache in kurze, überlappende **Rahmen** zerlegt, bevor man Merkmale berechnet,
    2. **Energie** und **RMS** berechnen und begründen, warum man quadriert, statt einfach zu mitteln,
    3. RMS in **dBFS** umrechnen (Lektion 4),
    4. die **Nulldurchgangsrate (ZCR)** berechnen und sagen, warum sie mit der Frequenzlage zusammenhängt,
    5. mit RMS und ZCR zusammen **Stille, stimmhafte und stimmlose** Abschnitte unterscheiden,
    6. typische Fallstricke nennen (DC-Offset, Rahmenlänge, feste Schwellen, Mikrofonabstand),
    7. begründen, wie der RMS-Verlauf als Biomarker für die leise Stimme bei Parkinson (Hypophonie) dient und wo seine Grenzen liegen.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Zeitbereich und Rahmen

    **Zeitbereich** heisst: Wir betrachten das Signal direkt als Folge von Abtastwerten über die
    Zeit (die Wellenform), ohne es in Frequenzen zu zerlegen. Der Gegensatz ist der
    **Frequenzbereich** (ab Lektion 7).

    Sprache ändert sich ständig: Ein Laut dauert grob 50 bis 200 ms, Silben folgen etwa 4 bis 6
    Mal pro Sekunde. Eine einzige Zahl für eine ganze Aufnahme ("mittlere Lautstärke") verwischt
    alles. Darum zerschneidet man das Signal in kurze **Rahmen** (Frames) und berechnet für jeden
    eine Zahl. So entsteht eine **Kurve über die Zeit** (Rabiner & Schafer, 2010).

    - **Rahmenlänge:** typischerweise 20 bis 30 ms (oft 25 ms). Innerhalb eines Rahmens gilt das
      Signal als ungefähr gleichbleibend (**quasi-stationär**).
    - **Schrittweite (Hop):** Abstand zwischen zwei Rahmenanfängen, typischerweise 10 ms, also
      100 Rahmen pro Sekunde. Weil der Hop kleiner ist als der Rahmen, **überlappen** sich die Rahmen.

    **Wie lang?** Kurz genug, dass nur ein Laut darin steckt; lang genug, dass er mehrere
    Stimmperioden enthält. Bei 120 Hz dauert eine Periode etwa 8,3 ms, in 25 ms passen gut drei.
    Ist der Rahmen kürzer als eine Periode, schwankt die RMS-Kurve im Takt der Stimmlippenpulse.
    (Fensterfunktionen und Rahmenlänge genauer in Lektion 8.)

    ## 2. Energie und RMS

    Ein Schallsignal schwingt um null: positive Werte (Überdruck) und negative (Unterdruck). Der
    einfache **Mittelwert ist darum fast immer nahe null**, egal wie laut. Lösung in drei Schritten:

    1. **quadrieren** (alle Werte werden positiv, grosse Ausschläge zählen stärker),
    2. **mitteln**,
    3. **Wurzel ziehen** (damit die Einheit wieder zum Signal passt).

    $$\text{RMS} = \sqrt{\frac{1}{L}\sum_{n=0}^{L-1} x[n]^2} \qquad\qquad E = \sum_{n=0}^{L-1} x[n]^2$$

    In Worten: Der **RMS** (Root Mean Square, Effektivwert) ist die Wurzel aus dem Durchschnitt
    der quadrierten Werte im Rahmen. Die **Kurzzeit-Energie** $E$ ist die Summe der quadrierten
    Werte, ohne Mitteln und Wurzel; sie hängt also von der Rahmenlänge $L$ ab, der RMS nicht.

    In Dezibel: $L_\text{dBFS} = 20 \cdot \log_{10}(\text{RMS})$. Doppelter RMS = +6 dB.
    Ein Sinus mit Spitze 1,0 hat RMS 0,707, also etwa -3 dBFS. **Spitze und RMS sind verschieden:**
    Clipping hängt an der Spitze, die empfundene Lautheit eher am RMS.

    > **Analogie:** Ein Boot auf einem See. Der mittlere Wasserspiegel bleibt gleich, ob Flaute
    > oder Sturm. Der RMS misst, wie stark das Boot **schaukelt**.

    ### Demo A: Mittelwert gegen RMS
    """)
    return


@app.cell
def _(mo):
    amp_slider = mo.ui.slider(0.0, 1.0, value=0.5, step=0.05, label="Amplitude des Sinus", show_value=True)
    amp_slider
    return (amp_slider,)


@app.cell
def _(amp_slider, mo, np, plt):
    _sr = 16000
    _t = np.arange(int(0.025 * _sr)) / _sr
    _x = amp_slider.value * np.sin(2 * np.pi * 120 * _t)
    _mittel = np.mean(_x)
    _rms = np.sqrt(np.mean(_x**2))

    _fig, _ax = plt.subplots(figsize=(8, 2.6))
    _ax.plot(_t * 1000, _x, label="Signal")
    _ax.plot(_t * 1000, _x**2, alpha=0.6, label="quadriert")
    _ax.axhline(_mittel, color="k", ls=":", label=f"Mittelwert {_mittel:.3f}")
    _ax.axhline(_rms, color="tab:red", ls="--", label=f"RMS {_rms:.3f}")
    _ax.set_ylim(-1.05, 1.05)
    _ax.set_xlabel("Zeit (ms)")
    _ax.legend(fontsize=7, ncol=4, loc="lower right")
    _ax.grid(alpha=0.3)
    plt.tight_layout()
    _pegel = 20 * np.log10(_rms) if _rms > 0 else float("-inf")
    mo.vstack([mo.md(f"RMS in dBFS: **{_pegel:.1f}**"), _fig])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Nulldurchgangsrate (ZCR)

    Man zählt, wie oft zwei aufeinanderfolgende Abtastwerte **verschiedene Vorzeichen** haben.
    Geteilt durch die Anzahl Paare und mal die Abtastrate ergibt das **Wechsel pro Sekunde**:

    $$\text{ZCR} = \frac{f_s}{L-1}\sum_{n=1}^{L-1} \mathbb{1}\big[\operatorname{sign}(x[n]) \neq \operatorname{sign}(x[n-1])\big]$$

    In Worten: Zähle die Vorzeichenwechsel im Rahmen, teile durch die Anzahl Nachbarpaare, rechne
    auf eine Sekunde hoch.

    - Ein reiner Sinus mit $f$ Hz kreuzt die Nulllinie $2f$ Mal pro Sekunde.
    - Bei Mischsignalen gilt grob: **Je mehr Energie bei hohen Frequenzen, desto höher die ZCR.**
      Die ZCR ist also eine sehr billige, grobe Schätzung, wo im Spektrum die Energie liegt.
    - Höchstmögliche ZCR: gleich der Abtastrate (Wechsel bei jedem Sample).

    > **Analogie:** Beim Boot zählt man, wie oft der Bug über und unter die Ruhelinie geht. Lange
    > Dünung: selten. Kabbeliges Wasser: ständig.

    - **Vokal:** Energie vor allem tief (F0 und F1 unter etwa 1 kHz), also wenige Wechsel
      (unten: "a" etwa 1400/s, "i" etwa 500/s).
    - **Stimmloser Frikativ:** Rauschen mit Energie hoch oben, sehr viele Wechsel
      ("s" etwa 11 000/s, "sch" etwa 7000/s).
    - **Achtung Stille:** Auch leises Hintergrundrauschen kreuzt die Nulllinie sehr oft. Die ZCR in
      Pausen ist darum hoch und unzuverlässig; dort entscheidet die Energie.
    - **ZCR misst nicht F0:** Bei Sprache dominieren oft die Formanten die Nulldurchgänge.

    ## 4. Zwei Zahlen, drei Klassen

    | Klasse | RMS | ZCR | Grund |
    |---|---|---|---|
    | Stille | sehr tief | beliebig, oft hoch | kein Laut, nur Grundrauschen |
    | stimmhaft (Vokale, m, n, l) | hoch | tief | Stimmton, Energie tief |
    | stimmlos (s, sch, f) | mittel | hoch | Rauschquelle, Energie hoch |

    Diese Kombination war die Basis klassischer Verfahren: Rabiner & Sambur (1975) fanden Anfang
    und Ende von Wörtern mit Energie und ZCR; Atal & Rabiner (1976) klassifizierten Rahmen in
    stimmhaft, stimmlos und Stille. Heutige Systeme sind besser (Lektion 17, VAD), nutzen aber oft
    noch Energie als Baustein.

    **Vorverarbeitung, damit es funktioniert:**

    - **Mittelwert pro Rahmen abziehen** (DC-Offset entfernen). Ein **DC-Offset** (Gleichanteil)
      ist eine konstante Verschiebung des ganzen Signals, z. B. durch eine fehlerhafte Soundkarte.
      Ohne Korrektur schwebt ein leises Signal über der Nulllinie, kreuzt sie kaum noch, und die ZCR
      bricht zusammen. Gleichzeitig wird der RMS in Pausen künstlich hoch (der Offset zählt als
      "Energie"), und Stille sieht aus wie Sprache.
    - **Schwellen anpassen:** Eine feste Schwelle in dBFS passt nicht für jeden Sprecher, jedes
      Mikrofon und jeden Raum. Besser relativ zum **Rauschboden** der Aufnahme, z. B. aus den ersten
      100 ms Stille (Rabiner & Sambur, 1975).

    ### Demo B: Ein künstlicher Satz

    Bausteine: Stille, a, s, i, sch, a, Stille. Darunter RMS und ZCR pro Rahmen und eine einfache
    Regel: leise = Stille; laut und ZCR tief = stimmhaft; laut und ZCR hoch = stimmlos.
    """)
    return


@app.cell
def _(butter, io, lfilter, np, sosfilt, wavfile):
    SR = 16000

    def als_wav(x, sr=SR):
        puffer = io.BytesIO()
        x = x / max(np.max(np.abs(x)), 1e-9) * 0.8
        wavfile.write(puffer, sr, (x * 32767).astype(np.int16))
        return puffer.getvalue()

    def stimmton(n, f0=120):
        q = np.zeros(n)
        q[:: int(SR / f0)] = 1.0
        return lfilter([1.0], [1.0, -0.97], q)

    def formantfilter(x, formanten, bw=90):
        for f in formanten:
            r = np.exp(-np.pi * bw / SR)
            th = 2 * np.pi * f / SR
            x = lfilter([1 - r], [1, -2 * r * np.cos(th), r * r], x)
        return x

    def bandrauschen(n, lo, hi, seed):
        rausch = np.random.default_rng(seed).standard_normal(n)
        sos = butter(4, [lo, hi], btype="band", fs=SR, output="sos")
        return sosfilt(sos, rausch)

    def normiert(x, rms_ziel):
        return x / (np.sqrt(np.mean(x**2)) + 1e-12) * rms_ziel

    # (Name, Dauer in s, Art)
    BAUSTEINE = [
        ("Stille", 0.30, "stille"),
        ("a", 0.30, "stimmhaft"),
        ("s", 0.25, "stimmlos"),
        ("i", 0.30, "stimmhaft"),
        ("sch", 0.25, "stimmlos"),
        ("a", 0.30, "stimmhaft"),
        ("Stille", 0.30, "stille"),
    ]

    def satz_bauen(abfall_db=0.0, dc=0.0, rausch_boden=0.002):
        teile, grenzen, t = [], [], 0.0
        for i, (name, dauer, art) in enumerate(BAUSTEINE):
            n = int(dauer * SR)
            if name == "a":
                x = normiert(formantfilter(stimmton(n), (730, 1090, 2440)), 0.20)
            elif name == "i":
                x = normiert(formantfilter(stimmton(n), (270, 2290, 3010)), 0.15)
            elif name == "s":
                x = normiert(bandrauschen(n, 4000, 7500, i), 0.06)
            elif name == "sch":
                x = normiert(bandrauschen(n, 2000, 5000, i), 0.07)
            else:
                x = np.zeros(n)
            r = int(0.01 * SR)
            fenster = np.ones(n)
            fenster[:r] = np.linspace(0, 1, r)
            fenster[-r:] = np.linspace(1, 0, r)
            teile.append(x * fenster)
            grenzen.append((t, t + dauer, name, art))
            t += dauer
        x = np.concatenate(teile)
        x = x + rausch_boden * np.random.default_rng(99).standard_normal(len(x))
        zeit = np.arange(len(x)) / SR
        x = x * 10 ** (-abfall_db * zeit / zeit[-1] / 20)
        return x + dc, grenzen

    def rahmen_merkmale(x, rahmen_ms=25, schritt_ms=10, dc_entfernen=True):
        L = int(rahmen_ms / 1000 * SR)
        H = int(schritt_ms / 1000 * SR)
        zeiten, rms, zcr = [], [], []
        for start in range(0, len(x) - L, H):
            r = x[start: start + L]
            if dc_entfernen:
                r = r - np.mean(r)
            rms.append(np.sqrt(np.mean(r**2)))
            zcr.append(np.mean(np.abs(np.diff(np.sign(r))) > 0) * SR)
            zeiten.append((start + L / 2) / SR)
        return np.array(zeiten), np.array(rms), np.array(zcr)

    def db(rms):
        return 20 * np.log10(rms + 1e-12)

    return SR, als_wav, db, rahmen_merkmale, satz_bauen


@app.cell
def _(mo):
    rahmen = mo.ui.slider(5, 60, value=25, step=5, label="Rahmenlänge (ms)", show_value=True)
    schwelle_db = mo.ui.slider(-70, -20, value=-45, step=1, label="Stille-Schwelle RMS (dBFS)", show_value=True)
    schwelle_zcr = mo.ui.slider(500, 6000, value=2500, step=100, label="ZCR-Schwelle (Wechsel/s)", show_value=True)
    abfall = mo.ui.slider(0, 15, value=0, step=1, label="Lautstärkeabfall über den Satz (dB)", show_value=True)
    dc = mo.ui.slider(0.0, 0.3, value=0.0, step=0.01, label="DC-Offset (Gleichanteil)", show_value=True)
    dc_weg = mo.ui.checkbox(value=True, label="Mittelwert pro Rahmen abziehen")
    mo.vstack([rahmen, schwelle_db, schwelle_zcr, abfall, dc, dc_weg])
    return abfall, dc, dc_weg, rahmen, schwelle_db, schwelle_zcr


@app.cell
def _(
    SR,
    abfall,
    als_wav,
    db,
    dc,
    dc_weg,
    mo,
    np,
    plt,
    rahmen,
    rahmen_merkmale,
    satz_bauen,
    schwelle_db,
    schwelle_zcr,
):
    _x, _grenzen = satz_bauen(abfall_db=abfall.value, dc=dc.value)
    _t, _rms, _zcr = rahmen_merkmale(_x, rahmen_ms=rahmen.value, dc_entfernen=dc_weg.value)
    _rms_db = db(_rms)

    _klasse = np.where(_rms_db < schwelle_db.value, 0, np.where(_zcr < schwelle_zcr.value, 1, 2))
    _farben = np.array(["lightgray", "tab:blue", "tab:orange"])

    _fig, _axs = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    _axs[0].plot(np.arange(len(_x)) / SR, _x, lw=0.5, color="k")
    _axs[0].set_title("Wellenform")
    _axs[1].plot(_t, _rms_db, color="tab:green")
    _axs[1].axhline(schwelle_db.value, ls="--", color="gray")
    _axs[1].set_ylabel("RMS (dBFS)")
    _axs[1].set_title("Energie pro Rahmen")
    _axs[2].plot(_t, _zcr, color="tab:purple")
    _axs[2].axhline(schwelle_zcr.value, ls="--", color="gray")
    _axs[2].set_ylabel("Wechsel pro s")
    _axs[2].set_title("Nulldurchgangsrate pro Rahmen")
    _axs[2].set_xlabel("Zeit (s)")
    for _a in _axs:
        for (_s, _e, _name, _art) in _grenzen:
            _a.axvline(_s, color="gray", lw=0.4)
        _a.grid(alpha=0.3)
    for (_s, _e, _name, _art) in _grenzen:
        _axs[0].text((_s + _e) / 2, _axs[0].get_ylim()[1] * 0.8, _name, ha="center")
    _axs[0].scatter(_t, np.full_like(_t, _axs[0].get_ylim()[0] * 0.9), c=_farben[_klasse], s=12)
    plt.tight_layout()

    _soll = np.zeros_like(_klasse)
    for (_s, _e, _name, _art) in _grenzen:
        _m = (_t >= _s) & (_t < _e)
        _soll[_m] = {"stille": 0, "stimmhaft": 1, "stimmlos": 2}[_art]
    _treffer = np.mean(_klasse == _soll) * 100

    mo.vstack([
        mo.md(
            f"Punkte unter der Wellenform: grau = Stille, blau = stimmhaft, orange = stimmlos.  \n"
            f"Die einfache Regel trifft **{_treffer:.0f} %** der Rahmen richtig."
        ),
        _fig,
        mo.audio(als_wav(_x - np.mean(_x))),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Beobachtungsaufgaben zu Demo B**

    1. Vergleiche RMS und ZCR von **a** und **s**. Welches Merkmal allein würde sie schon trennen?
    2. Rahmenlänge auf **5 ms**: Warum wird die RMS-Kurve beim "a" zittrig?
    3. **Lautstärkeabfall** auf 12 dB: Ab wann landet das letzte "a" in der Stille-Klasse? Was heisst das für eine feste Schwelle bei leisen Sprechern?
    4. **DC-Offset** 0,1 und Haken bei "Mittelwert abziehen" entfernen: Was passiert mit der ZCR beim "s" und "sch", und warum?

    ## 5. Wichtige Zahlen und Faustregeln

    | Grösse | Wert |
    |---|---|
    | Rahmenlänge / Schrittweite | 20 bis 30 ms (oft 25) / 10 ms |
    | Periode bei F0 = 120 Hz | etwa 8,3 ms |
    | Sinus, Spitze 1,0 | RMS 0,707, etwa -3 dBFS |
    | RMS verdoppeln | +6 dB |
    | Abstand dritteln (30 auf 10 cm), Freifeld | Pegel etwa +9,5 dB (Abstandsgesetz, Lektion 1) |
    | ZCR eines Sinus | $2f$ pro Sekunde |
    | ZCR Vokal / s (16 kHz) | einige hundert bis ca. 1500 / ca. 5000 bis über 10 000 pro s |

    Faustregel: **laut und ruhig = stimmhaft; mittel und zappelig = stimmlos; leise = Stille.**
    In librosa: `librosa.feature.rms(y=y, frame_length=400, hop_length=160)` und
    `librosa.feature.zero_crossing_rate(y, frame_length=400, hop_length=160)` (bei 16 kHz = 25 ms / 10 ms).

    ## 6. Typische Fehler und Missverständnisse

    - **"Der Mittelwert sagt, wie laut es ist."** Falsch, er ist nahezu null. Man braucht RMS oder Energie.
    - **"RMS und Spitzenwert sind dasselbe."** Nein. Ein Klick hat eine hohe Spitze, aber winzigen RMS.
    - **"Hohe ZCR heisst Sprache."** Nein. Auch Stille mit Rauschen hat eine hohe ZCR. Nur zusammen mit der Energie interpretieren.
    - **"ZCR misst F0."** Nur beim reinen Sinus. Für F0 braucht man eigene Verfahren (Lektion 13).
    - **"Der dBFS-Wert ist die Lautstärke des Sprechers."** Er hängt auch von Abstand, Gain und Gerät ab. Ohne Kalibrierung sind nur Vergleiche innerhalb derselben Aufnahme sicher.
    - **"Kürzere Rahmen sind immer genauer."** Kürzer als eine Periode zeigt den Stimmlippentakt statt der Lautstärke.
    - **DC-Offset vergessen:** ZCR fällt fast auf null, Pausen wirken laut.

    ## 7. Bezug zu anderen Lektionen und zur Klinik

    - **Lektion 1 / 4:** RMS ist die praktische Messung der Amplitude, in dBFS angegeben.
    - **Lektion 5:** Die ZCR macht stimmhaft gegen stimmlos messbar.
    - **Lektion 7 und 8:** ZCR ist eine Abkürzung für "wo liegt die Energie im Spektrum"; die Rahmenidee wird zur STFT.
    - **Lektion 13 (F0), 16 (Prosodie), 17 (VAD):** Energie und ZCR als Vorfilter, Pausenerkennung und Urform der Sprachaktivitätserkennung.

    **Parkinson, Hypophonie (zu leise Stimme):** Ho, Iansek & Bradshaw (1999) zeigten, dass
    Patienten bei allen Abständen zum Gesprächspartner leiser sprechen, die Lautstärke aber im
    gleichen Muster an die Distanz anpassen wie Gesunde: Die Regelung ist erhalten, die
    "Verstärkung" reduziert, ähnlich wie kleinere Schritte beim Gehen. Ho et al. (1999,
    *Neuropsychologia*) fanden, dass Patienten bei Lärm zu wenig lauter werden, aber normal laut
    sprechen können, wenn man sie ausdrücklich auffordert. Ho et al. (2002) beobachteten unter einer
    Ablenkaufgabe einen stärkeren Lautstärkeabfall im Verlauf des Sprechens und längere Pausen. All
    das misst man mit dem **RMS-Verlauf**. Wichtig: Absolute Pegel aus Handyaufnahmen sind ohne
    festen Abstand und Kalibrierung kaum vergleichbar; robuster sind **relative Masse innerhalb einer
    Aufnahme** (Abfall vom Satzanfang zum Satzende, Pegel relativ zu einem Referenz- oder Kalibrierton).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8. Übung: Eigene Merkmale und eine adaptive Schwelle

    **Teil a)** Schreibe `mein_rms(rahmen)` und `meine_zcr(rahmen, sr)` selbst (ohne die
    Hilfsfunktion zu benutzen). Die Zelle prüft sie an einem 25-ms-Sinus mit 500 Hz und
    Amplitude 0.5 (erwartet: RMS ca. 0.354, ZCR ca. 1000/s).

    **Teil b)** Statt einer festen Stille-Schwelle: Schätze den **Rauschboden** aus den ersten
    100 ms des Satzes (RMS in dBFS) und lege die Schwelle 15 dB darüber. Speichere den Wert in
    `adaptive_schwelle`. Vergleiche ihn mit der festen Schwelle -45 dBFS.
    """)
    return


@app.cell
def _(SR, db, mo, np, satz_bauen):
    # DEINE LÖSUNG, Teil a
    def mein_rms(rahmen):
        return None

    def meine_zcr(rahmen, sr):
        return None

    # DEINE LÖSUNG, Teil b
    _satz, _ = satz_bauen()
    rauschboden_db = None      # RMS der ersten 100 ms in dBFS
    adaptive_schwelle = None   # rauschboden_db + 15

    _t = np.arange(int(0.025 * SR)) / SR
    _test = 0.5 * np.sin(2 * np.pi * 500 * _t + 0.3)
    _r, _z = mein_rms(_test), meine_zcr(_test, SR)
    _zeilen = [
        "Teil a: " + ("noch offen" if _r is None or _z is None
                      else f"RMS {_r:.3f}, ZCR {_z:.0f}/s"),
        "Teil b: " + ("noch offen" if adaptive_schwelle is None
                      else f"Rauschboden {rauschboden_db:.1f} dBFS, adaptive Schwelle {adaptive_schwelle:.1f} dBFS"),
    ]
    _ = (db, _satz)
    mo.md("  \n".join(_zeilen))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion({
        "Lösung anzeigen": mo.md(r"""
```python
def mein_rms(rahmen):
    r = rahmen - np.mean(rahmen)
    return np.sqrt(np.mean(r**2))

def meine_zcr(rahmen, sr):
    r = rahmen - np.mean(rahmen)
    wechsel = np.sign(r[1:]) != np.sign(r[:-1])
    return np.mean(wechsel) * sr

n100 = int(0.1 * SR)
rauschboden_db = db(mein_rms(_satz[:n100]))     # ca. -54 dBFS (Grundrauschen 0.002)
adaptive_schwelle = rauschboden_db + 15         # ca. -39 dBFS
```

Die adaptive Schwelle liegt hier etwas höher als -45 dBFS, weil der Rauschboden bekannt ist.
Bei einer lauteren Umgebung würde sie automatisch mitwandern, die feste Schwelle nicht. Achtung:
Das funktioniert nur, wenn die Aufnahme wirklich mit Stille beginnt.
""")
    })
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9. Verständnisfragen

    Beantworte jede Frage **in eigenen Worten** und kopiere die Antworten danach in den Chat.

    **Frage 1.** Erkläre einem Kollegen ohne Technikhintergrund mit einem eigenen Vergleich aus
    dem Alltag (nicht dem Boot), warum man das Signal vor dem Mitteln quadriert. Was würde ein
    einfacher Mittelwert über ein lautes "a" ergeben, und warum?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_1 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_1, mo.accordion({"Hinweis": mo.md(
        "Denk an etwas, das gleich viel nach oben wie nach unten ausschlägt, wo man aber wissen "
        "will, wie **heftig** es ist, nicht wo es im Mittel steht. Was passiert mit Plus und Minus "
        "beim Addieren, was nach dem Quadrieren? (Demo A)"
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Frage 2.** Was würde passieren, wenn dein Mikrofon einen Gleichanteil hat (das ganze
    Signal ist um 0,1 nach oben verschoben) und du den Mittelwert nicht abziehst? Beschreibe, was
    mit der ZCR beim leisen "s" und mit dem RMS in den Pausen passiert, und warum deine Regel
    Stille / stimmhaft / stimmlos dann scheitert.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_2 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_2, mo.accordion({"Hinweis": mo.md(
        "Probiere es in Demo B aus. Wie gross ist das s im Vergleich zu 0,1? Kreuzt es dann noch "
        "die Nulllinie? Und welchen RMS hat ein Rahmen, der nur aus dem Wert 0,1 besteht, in dBFS?"
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Frage 3.** Eine Patientin mit Parkinson nimmt sich vor der Therapie mit dem Handy in 30 cm
    Abstand auf, nach der Therapie in 10 cm. Der RMS steigt um etwa 10 dB, und jemand schliesst:
    "Die Therapie wirkt." Warum ist dieser Schluss nicht haltbar, und wie könnte man die
    Lautstärke fairer vergleichen?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_3 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_3, mo.accordion({"Hinweis": mo.md(
        "Rechne mit dem Abstandsgesetz aus Lektion 1 (Faktor 3 im Abstand): Wie viele dB macht "
        "allein der Abstand aus? Was bleibt dann für die Therapie übrig? Was könnte man fixieren, "
        "kalibrieren oder relativ messen?"
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Literatur

    - Atal, B. S., & Rabiner, L. R. (1976). A pattern recognition approach to voiced-unvoiced-silence classification with applications to speech recognition. *IEEE Transactions on Acoustics, Speech, and Signal Processing, 24*(3), 201 bis 212.
    - Ho, A. K., Bradshaw, J. L., Iansek, R., & Alfredson, R. (1999). Speech volume regulation in Parkinson's disease: effects of implicit cues and explicit instructions. *Neuropsychologia, 37*(13), 1453 bis 1460. doi:10.1016/s0028-3932(99)00067-6
    - Ho, A. K., Iansek, R., & Bradshaw, J. L. (1999). Regulation of parkinsonian speech volume: the effect of interlocuter distance. *Journal of Neurology, Neurosurgery, and Psychiatry, 67*(2), 199 bis 202. doi:10.1136/jnnp.67.2.199
    - Ho, A. K., Iansek, R., & Bradshaw, J. L. (2002). The effect of a concurrent task on Parkinsonian speech. *Journal of Clinical and Experimental Neuropsychology, 24*(1), 36 bis 47. doi:10.1076/jcen.24.1.36.972
    - Rabiner, L. R., & Sambur, M. R. (1975). An algorithm for determining the endpoints of isolated utterances. *Bell System Technical Journal, 54*(2), 297 bis 315.
    - Rabiner, L. R., & Schafer, R. W. (2010). *Theory and Applications of Digital Speech Processing.* Pearson.
    """)
    return


if __name__ == "__main__":
    app.run()
