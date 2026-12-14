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
    # Lektion 02: Wie entsteht Sprache? Das Quelle-Filter-Modell

    *Modul 1: Grundlagen Schall und Sprache*

    **Rückblick:** In Lektion 1 war Schall eine wandernde Druckwelle mit Frequenz und
    Amplitude. Heute sehen wir, dass Sprache aus vielen Frequenzen gleichzeitig besteht
    und wie der Körper diese Mischung erzeugt.

    ## Lernziele

    Nach dieser Lektion kannst du

    1. erklären, aus welchen zwei Teilen das Quelle-Filter-Modell besteht und welcher Körperteil welche Rolle spielt,
    2. begründen, warum Tonhöhe (F0) und Vokal (Formanten) zwei voneinander unabhängige Informationen sind,
    3. erklären, warum man Flüstern versteht, obwohl es keine Grundfrequenz hat,
    4. abschätzen, wo die Formanten eines neutralen Vokals liegen (Faustregel 500, 1500, 2500 Hz),
    5. benennen, welche Messgrössen eher die Quelle und welche eher den Filter beschreiben, und warum das klinisch nützlich ist.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Die Grundidee (Fant, 1960)

    Sprache entsteht in **zwei Schritten**, die man getrennt betrachten darf:

    1. **Quelle:** Ein Rohgeräusch wird erzeugt.
    2. **Filter:** Dieses Rohgeräusch wird geformt.

    Die **Lunge** ist dabei nur der Blasebalg: Sie liefert den Luftstrom, aber noch keinen Klang.

    > **Analogie:** eine Trompete. Die summenden Lippen des Spielers im Mundstück sind
    > die Quelle (ein schnarrendes Geräusch). Das Rohr der Trompete ist der Filter, es
    > macht daraus den typischen Trompetenklang. Gleiche Lippen an einem Posaunenrohr
    > klingen nach Posaune.

    ## 2. Die Quelle

    **Stimmhafte Quelle (Summen).** Die **Stimmlippen** (Stimmbänder) sind zwei kleine
    Muskelfalten im Kehlkopf. Sie öffnen und schliessen sich periodisch, jede Öffnung lässt
    einen kleinen Luftstoss durch. Eine Folge von Stössen ergibt ein Summen.

    - Wie oft das pro Sekunde passiert, ist die **Grundfrequenz F0**, gehört als Tonhöhe.
      Typisch beim Sprechen: Männer etwa 100 bis 120 Hz, Frauen etwa 200 bis 220 Hz,
      Kinder 250 Hz und mehr.
    - Die Stösse sind keine glatten Sinuswellen. Darum enthält das Summen nicht nur F0,
      sondern auch $2 \cdot F0$, $3 \cdot F0$ usw., die **Harmonischen** (Obertöne).
      Nach oben werden sie leiser. Im Spektrum: viele feine, gleichmässig verteilte Zacken.

    **Rauschquelle (Zischen).** Wenn die Stimmlippen nicht schwingen und Luft turbulent
    durch eine Engstelle strömt (Stimmritze beim Flüstern und beim h, Zunge an den Zähnen
    beim s), entsteht **Rauschen ohne F0** (Diehl, 2007).

    - **Stimmhaft:** Stimmlippen schwingen (a, m, l, z).
    - **Stimmlos:** Sie schwingen nicht, die Quelle ist Rauschen (s, f, h, Flüstern).
    - Beide Quellen lassen sich kombinieren: Das stimmhafte z ist Summen plus Zischen.

    Die Code-Zelle unten baut genau diese Bausteine: eine Pulsfolge als Summen, Rauschen als
    Flüstern und Resonatoren als Filter.
    """)
    return


@app.cell(hide_code=True)
def _(io, lfilter, np, wavfile):
    sr = 16000
    dauer = 1.0

    # Formanten (F1, F2, F3) in Hz, gerundet nach Peterson & Barney (1952), Männerstimmen
    VOKALE = {
        "a (wie in 'Vater')": (730, 1090, 2440),
        "i (wie in 'Biene')": (270, 2290, 3010),
        "u (wie in 'gut')": (300, 870, 2240),
    }

    def quelle_summen(f0):
        """Pulsfolge: ein kurzer Luftstoss pro Stimmlippenschwingung."""
        n = int(sr * dauer)
        x = np.zeros(n)
        x[:: int(sr / f0)] = 1.0
        # Glottispulse sind weich, nicht spitz: leichtes Tiefpass-Glätten
        return lfilter([1.0], [1.0, -0.97], x)

    def quelle_fluestern():
        """Rauschen: Luft strömt turbulent, Stimmlippen schwingen nicht."""
        rng = np.random.default_rng(0)
        return rng.standard_normal(int(sr * dauer)) * 0.1

    def resonator(x, f, bandbreite=90):
        """Ein Formant = ein Resonanzfilter zweiter Ordnung bei Frequenz f."""
        r = np.exp(-np.pi * bandbreite / sr)
        theta = 2 * np.pi * f / sr
        a = [1, -2 * r * np.cos(theta), r * r]
        return lfilter([1 - r], a, x)

    def vokaltrakt(x, formanten):
        for f in formanten:
            x = resonator(x, f)
        return x

    def normieren(x):
        return 0.8 * x / (np.max(np.abs(x)) + 1e-12)

    def als_wav(x):
        puffer = io.BytesIO()
        wavfile.write(puffer, sr, (np.clip(x, -1, 1) * 32767).astype(np.int16))
        return puffer.getvalue()

    def spektrum(y, n=2048, start=4000):
        seg = y[start:start + n] * np.hanning(n)
        s = 20 * np.log10(np.abs(np.fft.rfft(seg)) + 1e-9)
        return np.fft.rfftfreq(n, 1 / sr), s - s.max()

    return (
        VOKALE,
        als_wav,
        normieren,
        quelle_fluestern,
        quelle_summen,
        spektrum,
        sr,
        vokaltrakt,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Der Filter

    Der **Vokaltrakt** ist der Luftraum von den Stimmlippen bis zu den Lippen (Rachen, Mund,
    eventuell Nase). Bei einem erwachsenen Mann ist er etwa 17 bis 17,5 cm lang. Wie jede
    Röhre hat er **Resonanzen**: Frequenzen, bei denen er besonders gern mitschwingt (wie eine
    angeblasene Flasche).

    - Diese Resonanzen heissen **Formanten** (F1, F2, F3 ...). Im Spektrum: breite Hügel.
    - Sie **verstärken** die Harmonischen in ihrer Nähe und **dämpfen** die anderen.
    - Durch Bewegen von Zunge, Kiefer und Lippen (**Artikulation**) ändert sich die Form der
      Röhre, die Formanten wandern, und so entstehen verschiedene Vokale.

    Grobe Regeln:

    - **F1 hängt mit der Mundöffnung zusammen.** Offener Mund, Kiefer unten: F1 hoch (a).
    - **F2 hängt mit der Zungenposition vorne/hinten zusammen.** Zunge vorne: F2 hoch (i).
      Zunge hinten und Lippen gerundet: F2 tief (u).
    - Zum Erkennen eines Vokals reichen meist **F1 und F2**.

    **Wo liegen die Formanten?** Der Vokaltrakt ist grob eine Röhre, unten (Stimmlippen)
    geschlossen, oben (Lippen) offen. So eine Röhre schwingt bei

    $$F_n = \frac{(2n - 1)\, c}{4 L}, \quad n = 1, 2, 3, \dots$$

    In Worten: Die Resonanzen liegen bei ungeraden Vielfachen (1, 3, 5 ...) der
    Schallgeschwindigkeit $c$ geteilt durch viermal die Länge $L$. Mit $c = 350$ m/s und
    $L = 0{,}175$ m ergibt das **500, 1500, 2500 Hz**. Das sind die Formanten des neutralen
    Murmelvokals Schwa (wie das e in "bitte"). **Kürzere Röhre bedeutet höhere Formanten**,
    darum liegen sie bei Frauen (14 bis 15 cm) und Kindern höher.

    Probier es mit dem Regler aus:
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    laenge_slider = mo.ui.slider(8, 20, value=17.5, step=0.5, label="Vokaltraktlänge L (cm)", show_value=True)
    laenge_slider
    return (laenge_slider,)


@app.cell(hide_code=True)
def _(als_wav, laenge_slider, mo, normieren, quelle_summen, vokaltrakt):
    _L = laenge_slider.value / 100
    _c = 350
    _formanten = tuple((2 * _n - 1) * _c / (4 * _L) for _n in (1, 2, 3))
    _y = normieren(vokaltrakt(quelle_summen(120), _formanten))
    mo.vstack([
        mo.md(
            f"L = {laenge_slider.value} cm: F1 = **{_formanten[0]:.0f} Hz**, "
            f"F2 = **{_formanten[1]:.0f} Hz**, F3 = **{_formanten[2]:.0f} Hz** (Schwa)"
        ),
        mo.audio(als_wav(_y)),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Das Zusammenspiel

    In Worten: Das Spektrum am Mikrofon ist das **Spektrum der Quelle, gewichtet mit der
    Filterkurve** des Vokaltrakts. Dazu kommt ein kleiner Effekt der Abstrahlung an den
    Lippen, der hohe Frequenzen etwas anhebt. Als Formel (im Frequenzbereich):

    $$S(f) = Q(f) \cdot H(f) \cdot R(f)$$

    $Q$ = Quelle, $H$ = Filter (Vokaltrakt), $R$ = Abstrahlung. Multiplizieren heisst hier:
    Wo der Filter stark ist, kommt viel von der Quelle durch, wo er schwach ist, wenig.

    Darum sieht man im Spektrum eines Vokals **zwei Ebenen gleichzeitig**:

    - **feine Zacken** = Harmonische = Quelle (rücken bei höherer F0 auseinander),
    - **grosse Hügel** = Formanten = Filter (bleiben stehen, egal welche F0).

    Weil Quelle und Filter weitgehend **unabhängig** sind, kann man die Tonhöhe ändern, ohne
    den Vokal zu ändern, und umgekehrt. Das verdoppelt die Information, die Sprache
    gleichzeitig transportieren kann: **was** gesagt wird (Filter) und **wie** es gesagt wird,
    z. B. Frage oder Aussage, Emotion (Quelle) (Diehl, 2007).

    **Flüstern:** Die Quelle wechselt von Summen zu Rauschen, F0 fehlt. Der Filter (die
    Mundform) bleibt gleich, die Formanten sind also noch da. Deshalb versteht man Flüstern,
    hört aber keine Melodie. Merksatz: *Flüstern = andere Quelle, gleicher Filter.*

    ### Demo A: Gleiche Quelle, drei Filter

    Alle drei Vokale haben **dieselbe** Quelle (Summen bei 120 Hz). Nur der Filter ist anders.
    """)
    return


@app.cell(hide_code=True)
def _(VOKALE, als_wav, mo, normieren, quelle_summen, vokaltrakt):
    _q = quelle_summen(120)
    _zeilen = [mo.hstack([mo.md("**nur Quelle** (Summen ohne Mundraum)"), mo.audio(als_wav(normieren(_q)))])]
    for _name, _fs in VOKALE.items():
        _zeilen.append(
            mo.hstack([mo.md(f"**{_name}**: F1={_fs[0]}, F2={_fs[1]}, F3={_fs[2]} Hz"),
                       mo.audio(als_wav(normieren(vokaltrakt(_q, _fs))))])
        )
    mo.vstack(_zeilen)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Demo B: Quelle und Filter getrennt verstellen

    Wähle Vokal, Quelle und Tonhöhe und beobachte das Spektrum.
    """)
    return


@app.cell(hide_code=True)
def _(VOKALE, mo):
    vokal_wahl = mo.ui.dropdown(options=list(VOKALE.keys()), value=list(VOKALE.keys())[0], label="Vokal (Filter)")
    quelle_wahl = mo.ui.radio(options=["Summen (stimmhaft)", "Flüstern (Rauschen)"], value="Summen (stimmhaft)", label="Quelle")
    f0_slider = mo.ui.slider(70, 300, value=120, step=5, label="F0 in Hz (nur beim Summen)", show_value=True)
    mo.vstack([vokal_wahl, quelle_wahl, f0_slider])
    return f0_slider, quelle_wahl, vokal_wahl


@app.cell(hide_code=True)
def _(
    VOKALE,
    als_wav,
    f0_slider,
    mo,
    normieren,
    plt,
    quelle_fluestern,
    quelle_summen,
    quelle_wahl,
    spektrum,
    vokal_wahl,
    vokaltrakt,
):
    _fs = VOKALE[vokal_wahl.value]
    if quelle_wahl.value.startswith("Summen"):
        _q = quelle_summen(f0_slider.value)
        _titel = f"Summen, F0 = {f0_slider.value} Hz"
    else:
        _q = quelle_fluestern()
        _titel = "Flüstern, keine F0"
    _y = normieren(vokaltrakt(_q, _fs))
    _freq, _spek = spektrum(_y)

    _fig, _ax = plt.subplots(figsize=(8, 3))
    _ax.plot(_freq, _spek, lw=0.8)
    for _f in _fs:
        _ax.axvline(_f, color="tab:red", ls="--", alpha=0.6)
    _ax.set_xlim(0, 4000)
    _ax.set_ylim(-80, 5)
    _ax.set_xlabel("Frequenz (Hz)")
    _ax.set_ylabel("Pegel (dB)")
    _ax.set_title(f"{vokal_wahl.value}, {_titel}  (rote Linien = Formanten)")
    _ax.grid(alpha=0.3)
    plt.tight_layout()

    mo.vstack([mo.audio(als_wav(_y)), _fig])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Beobachtungsaufgaben zur Demo**

    1. Stelle "a" ein und schiebe F0 von 100 auf 250 Hz. Was passiert mit den Zacken, was mit den Hügeln?
    2. Wechsle bei gleicher F0 zwischen a, i und u. Was ändert sich im Bild?
    3. Schalte auf Flüstern. Erkennst du den Vokal noch? Woran im Spektrum?

    ## 5. Grenzen des Modells

    Die Unabhängigkeit von Quelle und Filter ist eine **Vereinfachung**. Unter bestimmten
    Bedingungen beeinflusst der Vokaltrakt die Schwingung der Stimmlippen zurück
    (**Quelle-Filter-Interaktion**), z. B. bei Sopranistinnen, die einen Formanten genau auf
    ihre F0 legen (Tokuda, 2021; Story et al., 2025). Für fast alle Analysen in diesem Kurs
    ist das einfache, lineare Modell aber gut genug.

    ## 6. Wichtige Zahlen und Faustregeln

    | Grösse | Wert |
    |---|---|
    | F0 Sprechstimme | Männer ca. 100 bis 120 Hz, Frauen ca. 200 bis 220 Hz |
    | Vokaltraktlänge | Mann ca. 17,5 cm, Frau ca. 14 bis 15 cm |
    | Schwa-Formanten (17,5 cm) | 500, 1500, 2500 Hz |
    | a (Männer) | F1 ca. 730, F2 ca. 1090 Hz |
    | i (Männer) | F1 ca. 270, F2 ca. 2290 Hz |
    | u (Männer) | F1 ca. 300, F2 ca. 870 Hz |

    (Vokalwerte gerundet nach Peterson & Barney, 1952.)

    ## 7. Typische Fehler und Missverständnisse

    - **"Die Stimmlippen erzeugen den Vokal."** Nein, sie erzeugen nur das Summen. Ob daraus a oder i wird, entscheidet der Mundraum.
    - **"Formanten sind Obertöne."** Nein. Harmonische gehören zur Quelle und hängen von F0 ab. Formanten gehören zum Filter und bleiben stehen, wenn F0 sich ändert. Ein Formant ist ein Hügel, auf dem die Harmonischen liegen.
    - **"F1 ist dasselbe wie F0."** Nein. F0 ist die Schwingungsrate der Stimmlippen (Quelle), F1 die tiefste Resonanz des Vokaltrakts (Filter).
    - **"Ohne F0 keine Sprache."** Flüstern hat keine F0 und ist trotzdem verständlich.
    - **"Der Filter erzeugt Energie."** Ein Filter kann nur verstärken oder dämpfen, was die Quelle liefert. Liegt bei einer sehr hohen Stimme keine Harmonische nahe einem Formanten, ist dieser schwer zu sehen. Darum ist Formantmessung bei Kinder- und Sopranstimmen schwieriger.
    - **"Flüstern hat keine Quelle."** Doch: Die Quelle ist Rauschen. Ein Filter allein ist stumm.

    ## 8. Bezug zu anderen Lektionen und zur Klinik

    - **Lektion 5** (Phonetik): stimmhaft und stimmlos sind genau die zwei Quelltypen.
    - **Lektion 7 bis 9** (Fourier, STFT, Spektrogramm): Werkzeuge, um Zacken und Hügel sichtbar zu machen.
    - **Lektion 12** (Cepstrum, MFCC): trennt Quelle und Filter rechnerisch wieder.
    - **Lektion 13** (F0) misst die Quelle, **Lektion 14** (Formanten, LPC) den Filter, **Lektion 15** (Jitter, Shimmer, HNR) wie sauber die Quelle schwingt.

    **Klinik:** Das Modell erlaubt, Störungen einem **Ort** zuzuordnen.

    - *Quelle betroffen:* Stimmlippenlähmung, Knötchen, Heiserkeit. Messbar über F0, Jitter, Shimmer, HNR.
    - *Filter betroffen:* ungenaue Artikulation, z. B. bei Dysarthrie. Messbar über Formanten und die Fläche des Vokalraums (wie weit a, i, u auseinanderliegen).
    - *Parkinson betrifft beide Seiten:* Die Quelle wird leiser und monotoner, der Filter ungenauer (Vokale rücken zusammen). Rusz et al. (2011) fanden schon bei frisch diagnostizierten, unbehandelten Patienten Auffälligkeiten, besonders bei der F0-Variabilität.
    - Auch in der Tierforschung: Aus F0 und Formanten lassen sich Körpergrösse und Erregung eines Tieres ablesen (Taylor & Reby, 2010).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9. Übung: Ein Kinder-"a"

    Ein Kind hat einen kürzeren Vokaltrakt (ca. 12 cm statt 17,5 cm) und eine höhere F0
    (ca. 260 Hz).

    1. Skaliere die Männer-Formanten des "a" mit dem Längenverhältnis: Formanten sind
       umgekehrt proportional zur Länge, also $F_\text{Kind} = F_\text{Mann} \cdot \frac{17{,}5}{12}$.
    2. Erzeuge das Kinder-"a" mit F0 = 260 Hz und vergleiche es mit dem Männer-"a".
    3. Bonus: Erzeuge ein Männer-"a" mit F0 = 260 Hz, aber Männer-Formanten. Klingt das nach Kind?
    """)
    return


@app.cell
def _(VOKALE, als_wav, mo, normieren, quelle_summen, vokaltrakt):
    maenner_a = VOKALE["a (wie in 'Vater')"]

    # DEINE LÖSUNG
    kinder_formanten = None   # Tupel mit drei skalierten Formanten
    kinder_a = None           # vokaltrakt(quelle_summen(...), kinder_formanten)

    if kinder_a is None:
        _aus = mo.md("*Noch nicht ausgefüllt.*")
    else:
        _aus = mo.vstack([
            mo.md(f"Kinder-Formanten: {[round(f) for f in kinder_formanten]} Hz"),
            mo.md("**Kind:**"), mo.audio(als_wav(normieren(kinder_a))),
            mo.md("**Mann:**"), mo.audio(als_wav(normieren(vokaltrakt(quelle_summen(120), maenner_a)))),
        ])
    _aus
    return


@app.cell(hide_code=True)
def _(mo):
    mo.accordion({
        "Lösung anzeigen": mo.md(r"""
```python
faktor = 17.5 / 12                                   # ca. 1.46
kinder_formanten = tuple(f * faktor for f in maenner_a)   # ca. (1065, 1590, 3558)
kinder_a = vokaltrakt(quelle_summen(260), kinder_formanten)

# Bonus: hohe F0, aber Männer-Filter
falsett_a = vokaltrakt(quelle_summen(260), maenner_a)
```

Das Kinder-"a" ist immer noch ein "a", weil das **Verhältnis** von F1 zu F2 ähnlich bleibt
und unser Gehör sich auf die Sprechergrösse einstellt. Der Bonus klingt eher nach einem
Mann im Falsett als nach einem Kind: Die Höhe allein (Quelle) macht noch keine
Kinderstimme, die Formantlage (Filter) gehört dazu. Genau diese Unabhängigkeit ist der Kern
des Modells.
""")
    })
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 10. Verständnisfragen

    Beantworte jede Frage **in eigenen Worten**. Kopiere deine Antworten danach in den Chat,
    um Feedback zu bekommen (die Textfelder werden nicht gespeichert).

    **Frage 1.** Erkläre einem Kollegen ohne Technikhintergrund mit einer eigenen Analogie
    (nicht der Trompete), warum ein Mann und ein Kind beide ein verständliches "a" sagen
    können, obwohl ihre Stimmen ganz unterschiedlich hoch sind.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_1 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_1, mo.accordion({"Hinweis": mo.md(
        "Suche ein Alltagsbeispiel, bei dem dieselbe **Form** oder dasselbe **Muster** "
        "mit ganz unterschiedlichem **Rohmaterial** erkennbar bleibt. Welcher Teil "
        "entspricht der Quelle, welcher dem Filter?"
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Frage 2.** Warum kann man ein geflüstertes "i" von einem geflüsterten "u"
    unterscheiden, aber nicht erkennen, ob das Geflüsterte eine Frage oder eine Aussage war?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_2 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_2, mo.accordion({"Hinweis": mo.md(
        "Ordne die beiden Informationen (Vokal, Frage/Aussage) jeweils Quelle oder Filter zu. "
        "Welcher der beiden Teile ändert sich beim Flüstern, welcher bleibt?"
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Frage 3.** Was würde mit F0 und mit den Formanten passieren, wenn jemand Helium
    einatmet und dann spricht? Begründe mit dem Modell. (Im Helium ist der Schall etwa
    dreimal so schnell wie in Luft.)
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    antwort_3 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    mo.vstack([antwort_3, mo.accordion({"Hinweis": mo.md(
        "Schau in die Röhrenformel: Welche Grösse darin ändert sich durch Helium? "
        "Und hängt die Schwingungsrate der Stimmlippen (Muskelspannung, Masse) von der "
        "Schallgeschwindigkeit des Gases ab?"
    )})])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Literatur

    - Diehl, R. L. (2007). Acoustic and auditory phonetics: the adaptive design of speech sound systems. *Philosophical Transactions of the Royal Society B, 363*(1493), 965 bis 978. https://doi.org/10.1098/rstb.2007.2153
    - Fant, G. (1960). *Acoustic Theory of Speech Production.* Den Haag: Mouton.
    - Peterson, G. E., & Barney, H. L. (1952). Control methods used in a study of the vowels. *Journal of the Acoustical Society of America, 24*(2), 175 bis 184.
    - Rusz, J., Cmejla, R., Ruzickova, H., & Ruzicka, E. (2011). Quantitative acoustic measurements for characterization of speech and voice disorders in early untreated Parkinson's disease. *Journal of the Acoustical Society of America, 129*(1), 350 bis 367.
    - Story, B. H., Maxfield, L., et al. (2025). Detection of synchronization of the voice source and vocal tract in connected speech. *Journal of the Acoustical Society of America.* https://doi.org/10.1121/10.0039348
    - Taylor, A. M., & Reby, D. (2010). The contribution of source-filter theory to mammal vocal communication research. *Journal of Zoology, 280*(3), 221 bis 236. https://doi.org/10.1111/j.1469-7998.2009.00661.x
    - Tokuda, I. T. (2021). The source-filter theory of speech. *Oxford Research Encyclopedia of Linguistics.* https://doi.org/10.1093/acrefore/9780199384655.013.894
    """)
    return


if __name__ == "__main__":
    app.run()
