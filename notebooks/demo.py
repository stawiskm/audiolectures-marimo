import marimo

__generated_with = "0.12.4"
app = marimo.App(width="medium", app_title="Mathe Demo", css_file="")


@app.cell
def _(mo):
    mo.md(r"""# Demo: Interaktive Plots mit Marimo""")
    return


@app.cell(hide_code=True)
def _(Callable, I_INTERACTIVE, dataclass, mo, np):
    # Interaktives Element 2
    @dataclass
    class Func:
        name: str
        formula: str
        link: str
        function: Callable
        symmetry: bool = False


    funcs = [
        Func(
            "Elliptisches Paraboloid",
            r"f(x,y)=x^2+y^2",
            "https://de.wikipedia.org/wiki/Paraboloid#Elliptisches_Paraboloid",
            lambda x, y: x**2 + y**2,
            True,
        ),
        Func(
            "Hyperbolisches Paraboloid",
            r"f(x,y)=x^2-y^2",
            "https://de.wikipedia.org/wiki/Paraboloid#Hyperbolisches_Paraboloid",
            lambda x, y: x**2 - y**2,
            True,
        ),
        Func(
            "»Affensattel«",
            r"f(x,y)=x^3 - 3x\cdot y^2",
            "https://de.wikipedia.org/wiki/Affensattel",
            lambda x, y: x**3 - 3 * x * y**2,
        ),
        Func(
            "Kegel",
            r"f(x, y) = \sqrt{x^2 + y^2}",
            "https://de.wikipedia.org/wiki/Kegel_(Geometrie)",
            lambda x, y: -np.sqrt(x**2 + y**2),
            True,
        ),
        Func(
            "Ricker Wavelet (»Sombrero«)",
            r"f(x, y) = \left(1 - r^2\right) \cdot e^{-r^2/2}, \quad r^2 = x^2 + y^2",
            "https://en.wikipedia.org/wiki/Ricker_wavelet",
            lambda x, y: (1 - (x**2 + y**2)) * np.exp(-0.5 * (x**2 + y**2)),
            True,
        ),
        Func(
            "Assymetrisches verzerrtes Paraboloid",
            r"f(x,y)=x^2+\frac{1}{3}y^3",
            "",
            lambda x, y: x**2 + (1 / 3) * y**3,
        ),
    ]


    _title = mo.md(
        f"### {I_INTERACTIVE} Probieren Sie aus, wie diese dreidimensionalen Funktionen visualisiert werden!"
    )
    i2_radio = mo.ui.radio(
        options={f.name: i for i, f in enumerate(funcs)},
        value=funcs[0].name,
    )

    mo.callout(
        mo.vstack([_title, mo.hstack([i2_radio], justify="start", gap=4)]),
        kind="info",
    )
    return Func, funcs, i2_radio


@app.cell(hide_code=True)
def _(PLOTLY_COLORSCALE, funcs, go, i2_radio, mo, np):
    i2_f = funcs[i2_radio.value]


    def _plt():
        x = np.linspace(-5, 5, 100)
        y = np.linspace(-5, 5, 100)
        x, y = np.meshgrid(x, y)
        z = i2_f.function(x, y)

        surface = go.Surface(
            x=x,
            y=y,
            z=z,
            colorscale=PLOTLY_COLORSCALE,
            showscale=False,
        )

        layout = go.Layout(
            scene=dict(
                dragmode="turntable",
                xaxis_title="x",
                yaxis_title="y",
                zaxis_title="z",
            ),
            margin=dict(l=0, r=0, b=0, t=0),
        )
        fig = go.Figure(data=[surface], layout=layout)
        return fig


    _md = f"##{i2_f.name}\n\n$${i2_f.formula}$$"
    if i2_f.link:
        _md += f"\n\n[🌐 wikipedia]({i2_f.link})"

    mo.callout(mo.hstack([_plt(), mo.md(_md)], justify="center", align="center"))
    return (i2_f,)


@app.cell(hide_code=True)
def _(i2_f, mo, np, plt):
    def _plt():
        plt.figure()
        x = np.linspace(-5, 5, 100)
        y = np.linspace(-5, 5, 100)
        x, y = np.meshgrid(x, y)
        z = i2_f.function(x, y)
        contour = plt.contour(x, y, z, levels=25)
        plt.gca().set_aspect("equal")
        plt.xlabel("x")
        plt.ylabel("y")
        return plt.gca()


    mo.callout(mo.vstack([mo.md("### Höhenliniendiagramm " + i2_f.name), _plt()]))
    return


@app.cell
def _():
    return


@app.cell(hide_code=True)
def _(i2_ccount, i2_cmax, i2_f, mo, np, plt):
    i2_cvalues = np.round(
        np.linspace(-i2_cmax.value, i2_cmax.value, i2_ccount.value), 2
    )


    def _plt():
        plt.figure()
        x_consts = i2_cvalues
        for x_c in x_consts:
            y_vals = np.linspace(-5, 5, 400)
            z_vals = i2_f.function(x_c, y_vals)
            plt.plot(y_vals, z_vals, label=f"x = {x_c}")
        plt.xlabel("y")
        plt.ylabel("z")
        plt.title("x konstant")
        if i2_ccount.value <= 5:
            plt.legend()
        return plt.gca()


    def _plt2():
        plt.figure()
        y_consts = i2_cvalues
        for y_c in y_consts:
            x_vals = np.linspace(-5, 5, 400)
            z_vals = i2_f.function(x_vals, y_c)
            plt.plot(x_vals, z_vals, label=f"y = {y_c}")
        plt.xlabel("x")
        plt.ylabel("z")
        plt.title("y konstant")
        if i2_ccount.value <= 5:
            plt.legend()
        return plt.gca()


    _md = (
        "### Schnittkurvendiagramme\n\n Hier sehen Sie die Schnitte parallel zur $x,y$-Ebene (links) und zur $x,z$-Ebene (rechts) für die Funktion "
        + i2_f.name
    )
    if i2_f.symmetry:
        _md += "\n\nWie sie am Höhenliniendiagramm erkennen können, ist diese Funktion rotationssymmetrisch um den Ursprung. Deshalb unterscheiden sich die Schnittkurvendiagramme nicht. Probieren Sie doch einmal die «Affensattelfunktion» aus."

    mo.callout(mo.vstack([mo.md(_md), mo.hstack([_plt(), _plt2()])]))
    return (i2_cvalues,)


@app.cell(hide_code=True)
def _(mo):
    i2_cmax = mo.ui.slider(
        1, 8, 1, value=4, show_value=True, label="Maximalwert für c"
    )
    i2_ccount = mo.ui.slider(
        3, 31, 2, value=5, show_value=True, label="Anzahl an Schnittlinien"
    )

    mo.hstack([i2_cmax, i2_ccount], justify="center", gap=4)
    return i2_ccount, i2_cmax


@app.cell(hide_code=True)
def _(mo):
    # Define icons
    I_INTERACTIVE = mo.icon("fluent-color:options-32")
    I_QUIZ = mo.icon("fluent-color:clipboard-text-edit-32")
    I_LINK = mo.icon("fluent-color:link-multiple-24")
    PLOTLY_COLORSCALE = ["Viridis", "Plasma", "Inferno", "Magma", "Cividis"][1]
    return I_INTERACTIVE, I_LINK, I_QUIZ, PLOTLY_COLORSCALE


@app.cell(hide_code=True)
def _():
    # global imports and related variables
    import plotly.graph_objs as go
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt
    from dataclasses import dataclass
    from typing import Callable
    from mpl_toolkits.mplot3d import Axes3D
    return Axes3D, Callable, dataclass, go, mo, np, plt


if __name__ == "__main__":
    app.run()
