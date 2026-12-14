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

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    import io
    import mimetypes

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.io import wavfile

    # Chrome kennt den WAV-Namen von Python 3.14 nicht. Ohne diese Zeile bleiben die Töne stumm.
    mimetypes.add_type("audio/wav", ".wav")

    return io, mo, np, plt, wavfile


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lektion 01: Was ist Schall? Was ist Sprach-Audio-Analyse?

    *Modul 1: Grundlagen Schall und Sprache*

    ## Lernziele

    Nach dieser Lektion kannst du

    1. erklären, was Schall physikalisch ist (eine Druckwelle, keine wandernde Luft),
    2. Frequenz und Amplitude unterscheiden und sagen, wie wir sie wahrnehmen (Tonhöhe, Lautstärke),
    3. beschreiben, was Sprach-Audio-Analyse ist und warum man Sprache überhaupt misst,
    4. mit numpy einen einfachen Ton erzeugen und Frequenz und Amplitude verändern.

    **So arbeitest du mit diesem Notebook:** Lies die Theorieabschnitte der Reihe nach,
    spiele direkt danach mit der jeweiligen Demo, löse am Ende die Übung und beantworte
    die drei Verständnisfragen in den Textfeldern in eigenen Worten.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Was ist Schall?

    Eine Schallquelle (eine Lautsprechermembran, deine Stimmlippen) stösst die Luft
    rhythmisch an. Dadurch entstehen abwechselnd Zonen mit leicht **erhöhtem** Luftdruck
    (Verdichtung) und leicht **erniedrigtem** Luftdruck (Verdünnung).

    Entscheidend: **Dieses Druckmuster wandert, die Luft selbst bleibt im Mittel an Ort.**

    > **Analogie:** die "La Ola" im Stadion. Die Welle läuft einmal ums ganze Stadion,
    > aber jede Person bleibt auf ihrem Platz und steht nur kurz auf.

    Ein physikalisch noch genaueres Bild: eine Kette aus Kügelchen, jedes mit einer
    Gummischnur an einem festen Punkt befestigt. Stösst du das erste an, schubst es das
    nächste und federt zurück. Die Verdichtung läuft die Kette entlang, die Kügelchen
    bleiben an Ort. Die Gummischnur steht für den Luftdruck, der jedes Teilchen zurück
    in die Ruhelage zieht.

    Weitere Eigenschaften:

    - Schall ist eine **Longitudinalwelle**: Die Teilchen schwingen in Ausbreitungsrichtung
      vor und zurück, nicht quer dazu (anders als eine Wasserwelle).
    - Schall braucht ein **Medium** (Luft, Wasser, Knochen). Im Vakuum gibt es keinen Schall.
    - Geschwindigkeit in Luft bei 20 °C: **ca. 343 m/s**.

    Die Demo unten zeigt genau das: Teilchen in einer Reihe, die nur ein bisschen hin und
    her wackeln, während die Verdichtungszonen nach rechts wandern.
    """)


@app.cell(hide_code=True)
def _(mo):
    zeit_slider = mo.ui.slider(0, 40, value=0, step=1, label="Zeitpunkt (Schritt)", show_value=True)
    zeit_slider
    return (zeit_slider,)


@app.cell(hide_code=True)
def _(np, plt, zeit_slider):
    # Jedes Teilchen hat eine Ruhelage x0 und wird um eine kleine Auslenkung verschoben.
    _x0 = np.linspace(0, 10, 120)
    _k = 2 * np.pi / 3.0          # Wellenzahl: eine Wellenlänge = 3 Einheiten
    _w = 2 * np.pi / 40           # 40 Schritte pro Periode
    _t = zeit_slider.value
    _auslenkung = 0.25 * np.sin(_k * _x0 - _w * _t)
    _x = _x0 + _auslenkung

    _fig, _ax = plt.subplots(2, 1, figsize=(8, 3.6), sharex=True)
    _ax[0].scatter(_x, np.zeros_like(_x), s=12)
    _ax[0].scatter(_x[60], 0, s=60, color="red", label="ein bestimmtes Teilchen")
    _ax[0].set_yticks([])
    _ax[0].legend(loc="upper right", fontsize=8)
    _ax[0].set_title("Teilchen: wackeln nur leicht, die dichten Zonen wandern")
    # Druck ist dort hoch, wo die Teilchen eng zusammenstehen
    _druck = -np.gradient(_auslenkung, _x0)
    _ax[1].plot(_x0, _druck)
    _ax[1].set_ylabel("Druck")
    _ax[1].set_xlabel("Ort")
    _ax[1].grid(alpha=0.3)
    plt.tight_layout()
    _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Frequenz und Periode

    Die **Periode** $T$ ist die Dauer einer vollständigen Schwingung (in Sekunden).
    Die **Frequenz** $f$ zählt, wie viele Schwingungen pro Sekunde stattfinden (in Hertz, Hz):

    $$f = \frac{1}{T}$$

    In Worten: Wenn eine Schwingung eine Hundertstelsekunde dauert ($T = 0{,}01$ s),
    passen 100 davon in eine Sekunde, also $f = 100$ Hz.

    - Höhere Frequenz wird als **höherer Ton** gehört.
    - Menschliches Hörfeld: ca. **20 Hz bis 20 kHz** (bei jungen Menschen; die obere Grenze sinkt mit dem Alter).
    - Die **Grundfrequenz der Stimme (F0)** liegt typischerweise bei ca. 85 bis 155 Hz bei
      Männern und 165 bis 255 Hz bei Frauen, bei Kindern höher (Titze, 1994; die genauen Werte variieren je nach Studie).

    **Frequenz ist nicht dasselbe wie Tonhöhe.** Frequenz ist Physik (messbar),
    Tonhöhe (Pitch) ist Wahrnehmung (im Kopf). Beide hängen eng, aber nicht 1:1 zusammen.

    ## 3. Amplitude

    Die **Amplitude** beschreibt, wie stark der Druck von der Ruhe abweicht. Grössere
    Amplitude wird als **lauter** gehört (Lautheit ist wiederum die Wahrnehmung, nicht die Physik).
    Weil das Ohr einen riesigen Bereich abdeckt, misst man Lautstärke logarithmisch in
    Dezibel (Lektion 4).

    Faustregel: Im freien Raum halbiert sich die Druckamplitude ungefähr bei jeder
    **Verdopplung des Abstands** zum Mikrofon (etwa minus 6 dB). Darum ist der
    Mikrofonabstand bei klinischen Aufnahmen so wichtig.

    ## 4. Die Sinuswelle als Baustein

    Der einfachste denkbare Ton ist eine Sinuswelle: eine einzige Frequenz, gleichmässige Amplitude.

    $$x(t) = A \cdot \sin(2\pi \cdot f \cdot t)$$

    In Worten: Zu jedem Zeitpunkt $t$ ist der Wert eine Sinuskurve, die $f$ Mal pro
    Sekunde einen vollen Kreis ($2\pi$) durchläuft und maximal $A$ hoch ausschlägt.

    - $f$ = Frequenz in Hz (gehört als Tonhöhe)
    - $A$ = Amplitude (gehört als Lautstärke)

    Echte Sprache ist keine einzelne Sinuswelle, sondern eine Mischung vieler Frequenzen,
    die sich ständig ändert. Wie man diese Mischung zerlegt, kommt in Lektion 7 (Fourier).

    Unten erzeugen wir drei Töne und hören sie direkt im Browser an.
    """)


@app.cell(hide_code=True)
def _(io, np, wavfile):
    sr = 16000                      # Abtastrate: 16000 Messwerte pro Sekunde
    t = np.arange(0, 1.0, 1 / sr)   # Zeitachse: 1 Sekunde


    def ton(f, A):
        return A * np.sin(2 * np.pi * f * t)


    def als_wav(x, rate=16000):
        """Wandelt ein Signal (Werte zwischen -1 und 1) in WAV-Bytes um.

        Statt auf die Festplatte zu schreiben, landet die Datei im Speicher,
        damit der Audio-Player im Browser sie abspielen kann.
        """
        puffer = io.BytesIO()
        wavfile.write(puffer, rate, (np.clip(x, -1, 1) * 32767).astype(np.int16))
        return puffer.getvalue()

    return als_wav, sr, ton


@app.cell(hide_code=True)
def _(als_wav, mo, ton):
    tief = ton(120, 0.5)    # etwa männliche Sprechstimme
    hoch = ton(220, 0.5)    # etwa weibliche Sprechstimme
    leise = ton(220, 0.1)   # gleiche Höhe, kleinere Amplitude

    mo.vstack(
        [
            mo.hstack([mo.md("**tief** (120 Hz, A = 0.5)"), mo.audio(als_wav(tief))]),
            mo.hstack([mo.md("**hoch** (220 Hz, A = 0.5)"), mo.audio(als_wav(hoch))]),
            mo.hstack([mo.md("**leise** (220 Hz, A = 0.1)"), mo.audio(als_wav(leise))]),
        ]
    )


@app.cell(hide_code=True)
def _(mo, sr):
    T = 1 / 120
    mo.md(
        f"Periode bei 120 Hz: **{T:.5f} s** = **{round(sr / 120)} Messwerte** "
        f"(bei {sr} Hz Abtastrate)"
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Selbst ausprobieren

    Verschiebe die Regler. Probiere insbesondere **50 Hz** und **15000 Hz**:
    Was hörst du (oder nicht mehr) über Laptoplautsprecher?
    """)


@app.cell(hide_code=True)
def _(mo):
    f_slider = mo.ui.slider(20, 8000, value=220, step=10, label="Frequenz f (Hz)", show_value=True)
    f_zahl = mo.ui.number(start=20, stop=7999, value=220, label="oder exakt eintippen (Hz)")
    A_slider = mo.ui.slider(0.0, 1.0, value=0.5, step=0.05, label="Amplitude A", show_value=True)
    nutze_zahl = mo.ui.switch(label="Eingetippten Wert verwenden")
    mo.vstack([f_slider, mo.hstack([f_zahl, nutze_zahl], justify="start"), A_slider])
    return A_slider, f_slider, f_zahl, nutze_zahl


@app.cell(hide_code=True)
def _(mo):
    mo.callout(
        mo.md(
            "Hinweis: Bei 16 kHz Abtastrate lassen sich nur Frequenzen **unter 8000 Hz** "
            "korrekt darstellen (Nyquist, Lektion 3). Für den 15000-Hz-Versuch die "
            "Abtastrate unten auf 44100 Hz stellen."
        ),
        kind="info",
    )


@app.cell(hide_code=True)
def _(mo):
    sr_wahl = mo.ui.dropdown(
        options={"16000 Hz": 16000, "44100 Hz": 44100},
        value="16000 Hz",
        label="Abtastrate",
    )
    f_hoch = mo.ui.number(start=20, stop=22000, value=15000, label="Frequenz für 44,1-kHz-Test (Hz)")
    mo.hstack([sr_wahl, f_hoch], justify="start")
    return f_hoch, sr_wahl


@app.cell(hide_code=True)
def _(
    A_slider,
    als_wav,
    f_hoch,
    f_slider,
    f_zahl,
    mo,
    np,
    nutze_zahl,
    plt,
    sr_wahl,
):
    sr_eigen = sr_wahl.value
    if sr_eigen == 16000:
        f = f_zahl.value if nutze_zahl.value else f_slider.value
    else:
        f = f_hoch.value
    A = A_slider.value

    t_eigen = np.arange(0, 1.0, 1 / sr_eigen)
    x = A * np.sin(2 * np.pi * f * t_eigen)

    # Nur die ersten 20 ms zeigen, sonst sieht man die einzelnen Schwingungen nicht
    _n = int(0.02 * sr_eigen)
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(t_eigen[:_n] * 1000, x[:_n])
    ax.set_xlabel("Zeit (ms)")
    ax.set_ylabel("Amplitude")
    ax.set_ylim(-1.05, 1.05)
    ax.set_title(f"f = {f} Hz, A = {A}, Periode T = {1000 / f:.2f} ms")
    ax.grid(alpha=0.3)
    plt.tight_layout()

    mo.vstack(
        [
            mo.md(f"**Aktueller Ton:** {f} Hz, Amplitude {A}, Abtastrate {sr_eigen} Hz"),
            mo.audio(als_wav(x, sr_eigen)),
            fig,
        ]
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Beobachtungsaufgaben zur Demo**

    1. Stell A auf 0.5 und vergleiche 120 Hz und 220 Hz: Wie viele Perioden passen in die 20 ms im Plot?
    2. Lass f fest und ändere nur A: Was ändert sich im Plot, was beim Hören?
    3. Bei welcher tiefsten Frequenz hörst du über deine Laptoplautsprecher noch etwas?
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Was ist Sprach-Audio-Analyse?

    - Ein **Mikrofon** wandelt Druckschwankungen in eine elektrische Spannung um,
      ein Computer speichert sie als **Zahlenfolge** (wie genau, zeigen Lektion 3 und 4).
    - Aus dieser Zahlenfolge berechnet man messbare Eigenschaften, sogenannte **Merkmale**:
      Wie hoch ist die Stimme? Wie lange sind die Pausen? Wie zittrig ist die Stimme?
    - Sprache trägt **drei Schichten** von Information gleichzeitig (Rabiner & Schafer, 2010):
      1. **Was** gesagt wird (Inhalt, Wörter),
      2. **Wer** spricht (Sprecheridentität),
      3. **Wie** gesprochen wird (Emotion, Müdigkeit, Gesundheitszustand).
    - Die Analyse der dritten Schicht ist die Basis für **"Sprache als Biomarker"**
      (Fagherazzi et al., 2021).

    **Wichtig zum Begriff Biomarker:** Nicht "die Sprache" ist der Biomarker, sondern eine
    objektiv messbare Grösse daraus, die einen biologischen Zustand anzeigt, z. B. die
    Variabilität der Grundfrequenz. Die Sprache ist das Messmaterial.

    **Warum gerade Sprache?** Sprechen ist eine der feinsten motorischen Leistungen des
    Körpers: Atmung, Kehlkopf, Zunge, Lippen müssen im Millisekundenbereich koordiniert
    werden, gesteuert vom Nervensystem. Krankheiten, die Nerven, Muskeln oder Antrieb
    betreffen, verändern diese Feinsteuerung, oft bevor man es im Alltag bemerkt.
    Den Inhalt (das "Was") kann man dagegen bewusst kontrollieren.

    **Klinisches Beispiel Parkinson:** Bei Parkinson fehlt Dopamin in den Basalganglien,
    die Bewegungen fein dosieren. Die Sprechstörung (hypokinetische Dysarthrie) zeigt
    sich typischerweise als leise Stimme (Hypophonie), monotone Stimme (wenig
    Tonhöhenbewegung) und ungenaue Konsonanten. Rusz et al. (2011) fanden schon bei frisch
    diagnostizierten, unbehandelten Patienten vor allem eine eingeschränkte
    Tonhöhenvariation. Little et al. (2009) unterschieden Personen mit und ohne Parkinson
    anhand von Stimmmerkmalen mit ca. 91 % Genauigkeit, allerdings an nur 31 Personen;
    kleine Stichproben überschätzen solche Werte leicht.

    Die Demo unten zeigt den Unterschied "lebendig" gegen "monoton": zwei synthetische
    Stimmen mit gleicher mittlerer Tonhöhe, aber unterschiedlich starker Tonhöhenbewegung.
    """)


@app.cell(hide_code=True)
def _(mo):
    variation_slider = mo.ui.slider(0, 40, value=25, step=1, label="Tonhöhenschwankung (± Hz)", show_value=True)
    variation_slider
    return (variation_slider,)


@app.cell(hide_code=True)
def _(als_wav, mo, np, plt, sr, variation_slider):
    _dauer = 2.0
    _tt = np.arange(0, _dauer, 1 / sr)
    # Tonhöhenverlauf: Mittelwert 140 Hz, langsame "Satzmelodie"
    _f0 = 140 + variation_slider.value * np.sin(2 * np.pi * 0.8 * _tt)
    _phase = 2 * np.pi * np.cumsum(_f0) / sr
    # Ein paar Obertöne, damit es stimmähnlicher klingt
    _x = sum(np.sin(k * _phase) / k for k in range(1, 8))
    _x = 0.3 * _x / np.max(np.abs(_x))

    _fig, _ax = plt.subplots(figsize=(8, 2.5))
    _ax.plot(_tt, _f0)
    _ax.set_ylim(90, 190)
    _ax.set_xlabel("Zeit (s)")
    _ax.set_ylabel("F0 (Hz)")
    _ax.set_title(f"Standardabweichung der F0: {np.std(_f0):.1f} Hz")
    _ax.grid(alpha=0.3)
    plt.tight_layout()
    mo.vstack([mo.audio(als_wav(_x)), _fig])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Wichtige Zahlen und Faustregeln

    | Grösse | Wert |
    |---|---|
    | Schallgeschwindigkeit in Luft (20 °C) | ca. 343 m/s |
    | Hörbereich | ca. 20 Hz bis 20 kHz |
    | F0 Männer / Frauen | ca. 85 bis 155 Hz / 165 bis 255 Hz |
    | Periode und Frequenz | $f = 1/T$, z. B. $T = 0{,}01$ s ergibt 100 Hz |
    | Für verständliche Sprache nötig | Frequenzen bis ca. 4 bis 8 kHz (darum 16 kHz Abtastrate, Lektion 3) |
    | Abstand verdoppeln | ca. halbe Druckamplitude, etwa minus 6 dB |

    ## 7. Typische Fehler und Missverständnisse

    - **"Schall ist Luft, die vom Mund zum Ohr fliegt."** Falsch. Es wandert das Druckmuster, nicht die Luft.
    - **"Frequenz und Tonhöhe sind dasselbe."** Frequenz ist Physik, Tonhöhe ist Wahrnehmung.
    - **"Lauter heisst höher."** Physikalisch sind Amplitude und Frequenz unabhängig (ein tiefer
      Bass kann sehr laut sein). Achtung: In der menschlichen Stimme sind sie aber gekoppelt,
      wer lauter spricht, hebt meist auch die Grundfrequenz (Titze, 1994).
    - **"Die Stimme hat eine Frequenz."** Sie hat eine Grundfrequenz plus viele Obertöne. Darum
      klingen zwei Menschen mit gleicher F0 trotzdem verschieden.
    - **Flüstern hat keine F0.** Beim Flüstern schwingen die Stimmlippen nicht; es entsteht nur
      Rauschen an einer Engstelle. Ein F0-Algorithmus findet dort nichts.

    ## 8. Bezug zu anderen Lektionen

    - Lektion 2 erklärt, **wie** der Körper diesen Schall erzeugt (Quelle-Filter-Modell).
    - Lektion 3 und 4 zeigen, wie die Druckwelle zu Zahlen im Computer wird.
    - Lektion 7 zerlegt Mischungen aus vielen Frequenzen (Fourier).
    - Lektion 13 (F0) und 15 (Jitter, Shimmer) messen Frequenz und Amplitude Periode für Periode.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9. Übung: Ein Ton mit Obertönen

    Echte Stimmen bestehen aus einer Grundfrequenz und ihren ganzzahligen Vielfachen
    (Obertönen). Baue einen Ton aus:

    - Grundton 150 Hz mit Amplitude 0.5,
    - 1. Oberton 300 Hz mit Amplitude 0.25,
    - 2. Oberton 450 Hz mit Amplitude 0.125.

    Vervollständige die Code-Zelle unten (ersetze die `None`), höre dir das Ergebnis an
    und vergleiche es mit dem reinen 150-Hz-Ton. Klingt es gleich hoch? Klingt es gleich?
    """)


@app.cell
def _(als_wav, mo, ton):
    # DEINE LÖSUNG: ersetze die None durch passende Aufrufe von ton(f, A)
    grundton = None
    oberton_1 = None
    oberton_2 = None

    if any(v is None for v in (grundton, oberton_1, oberton_2)):
        _ausgabe = mo.md("*Noch nicht ausgefüllt.*")
    else:
        _mix = grundton + oberton_1 + oberton_2
        _ausgabe = mo.vstack([
            mo.md("**Dein Mix:**"), mo.audio(als_wav(_mix / 1.0)),
            mo.md("**Reiner 150-Hz-Ton:**"), mo.audio(als_wav(ton(150, 0.5))),
        ])
    _ausgabe


@app.cell(hide_code=True)
def _(mo):
    mo.accordion({
        "Lösung anzeigen": mo.md(r"""
    ```python
    grundton  = ton(150, 0.5)
    oberton_1 = ton(300, 0.25)
    oberton_2 = ton(450, 0.125)
    mix = grundton + oberton_1 + oberton_2   # maximal 0.875, also kein Übersteuern
    ```

    Der Mix wird als **gleich hoch** wahrgenommen (Tonhöhe folgt der Grundfrequenz 150 Hz),
    klingt aber **voller, heller** als der reine Sinus. Die Obertöne bestimmen die
    **Klangfarbe**. Genau deshalb klingen zwei Menschen mit gleicher F0 unterschiedlich.
    """)
    })


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 10. Verständnisfragen

    Beantworte jede Frage **in eigenen Worten**, als würdest du es jemandem erklären.
    Keine Definitionen abschreiben. Deine Antworten bleiben nur in dieser Sitzung im
    Browser; kopiere sie in den Chat, um Feedback zu bekommen.

    **Frage 1.** Erkläre einem Kollegen ohne Technikhintergrund, warum man sagt
    "Schall ist eine wandernde Druckwelle" und nicht "Schall ist Luft, die vom Mund zum
    Ohr fliegt". Benutze dafür ein eigenes Bild oder Beispiel (nicht die Stadionwelle).
    """)


@app.cell(hide_code=True)
def _(mo):
    antwort_1 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    hinweis_1 = mo.accordion({"Hinweis": mo.md(
        "Denk an etwas, bei dem sich ein **Zustand** weitergibt, während die Beteiligten "
        "an Ort bleiben. Was bewegt sich wirklich, und wie weit? Und was passiert zwischen "
        "zwei Verdichtungen?"
    )})
    mo.vstack([antwort_1, hinweis_1])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Frage 2.** Du nimmst eine Person zweimal auf: einmal flüsternd nah am Mikrofon,
    einmal laut rufend aus zwei Metern. Was ändert sich an Frequenz **und** Amplitude, und
    warum ist das für eine spätere Analyse ein Problem, wenn man z. B. "leise Stimme" als
    Krankheitszeichen messen will?
    """)


@app.cell(hide_code=True)
def _(mo):
    antwort_2 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    hinweis_2 = mo.accordion({"Hinweis": mo.md(
        "Zwei Dinge getrennt betrachten: (1) Was macht der **Abstand** mit der gemessenen "
        "Amplitude? (2) Was machen die Stimmlippen beim **Flüstern** und beim **Rufen**? "
        "Was müsste man also bei einer Studie festlegen?"
    )})
    mo.vstack([antwort_2, hinweis_2])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Frage 3.** Warum könnte die Art, **wie** jemand spricht, mehr über die Gesundheit
    verraten als das, **was** er sagt? Nenne ein konkretes Beispiel.
    """)


@app.cell(hide_code=True)
def _(mo):
    antwort_3 = mo.ui.text_area(placeholder="Deine Antwort in eigenen Worten ...", full_width=True, rows=6)
    hinweis_3 = mo.accordion({"Hinweis": mo.md(
        "Überlege, wie viele Körpersysteme beim Sprechen gleichzeitig fein zusammenarbeiten "
        "müssen, und welches davon man bewusst kontrollieren kann und welches nicht. "
        "Welche messbare Grösse würde sich bei deinem Beispiel verändern?"
    )})
    mo.vstack([antwort_3, hinweis_3])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Literatur

    - Fagherazzi, G., Fischer, A., Ismael, M., & Despotovic, V. (2021). Voice for health: The use of vocal biomarkers from research to clinical practice. *Digital Biomarkers, 5*(1), 78 bis 88. https://doi.org/10.1159/000515346
    - Little, M. A., McSharry, P. E., Hunter, E. J., Spielman, J., & Ramig, L. O. (2009). Suitability of dysphonia measurements for telemonitoring of Parkinson's disease. *IEEE Transactions on Biomedical Engineering, 56*(4), 1015 bis 1022.
    - Rabiner, L. R., & Schafer, R. W. (2010). *Theory and Applications of Digital Speech Processing.* Pearson. Kapitel 1.
    - Rusz, J., Cmejla, R., Ruzickova, H., & Ruzicka, E. (2011). Quantitative acoustic measurements for characterization of speech and voice disorders in early untreated Parkinson's disease. *Journal of the Acoustical Society of America, 129*(1), 350 bis 367.
    - Titze, I. R. (1994). *Principles of Voice Production.* Prentice Hall.
    """)


if __name__ == "__main__":
    app.run()
