# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Build the two results slides of the backcast group work.

Run:  pixi run python workshop/slides/make_slides.py

Writes workshop/slides/backcast_results.pptx and, if LibreOffice is
available, backcast_results.pdf. Uses the figures in workshop/figures/ (run
plot_profiles.py, plot_curtailment.py and report_test_week.py first) and
draws one more: the scores after each calibration step.
"""

import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "workshop/plotstyle"))
import studystyle as st  # noqa: E402

OUT = ROOT / "workshop/slides"
FIG = ROOT / "workshop/figures"
BASE = ROOT / "workshop/backcast-baseline"
GROUP = "Group: [names]"  # fill in before presenting
FONT = "Libre Franklin"
INK, GREY, BLUE = RGBColor(0x22, 0x22, 0x22), RGBColor(0x66, 0x66, 0x66), RGBColor(0x00, 0x72, 0xB2)

# --- scores after each step (training weeks; each measured on the state of that day) --------------
STEPS = [  # label, price MAE Jan, Jun, curtailment MAE Jan, Jun
    ("Baseline", 22.2, 18.7, 20.4, 72.5),
    ("Wind profiles", 25.2, 19.2, 26.6, 51.4),
    ("Fuel prices", 28.1, 18.5, 24.1, 51.9),
    ("Biomass, waste", 29.1, 17.8, 25.8, 60.6),
    ("Trade limits CH, DK", 29.0, 15.6, 26.6, 26.3),
    ("Bids < 0, must-run", 28.2, 14.3, 24.8, 22.0),
    ("Must-run monthly", 27.3, 14.8, 22.8, 16.1),
    ("French nuclear", 25.8, 14.1, 22.0, 15.6),
    ("JAO MaxBex, sign fix", 23.4, 14.3, 23.4, 19.0),
    ("Lignite fuel cost", 21.5, 14.6, 22.5, 19.1),
    ("Pumped storage 40 GWh", 20.8, 14.6, 22.5, 18.5),
    ("Coal caps, gas floor", 14.4, 14.6, 20.9, 18.4),
    ("Gas efficiency classes", 13.6, 14.5, 21.3, 18.1),
    ("Final: coal 7.8 GW, PHS daily", 13.5, 14.6, 20.9, 17.5),
]
st.use()
df = pd.DataFrame(STEPS, columns=["step", "pj", "pu", "cj", "cu"])
fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
x = np.arange(len(df))
for ax, (a, b, title) in zip(axes, [("pj", "pu", "Price, mean absolute error, EUR/MWh"),
                                     ("cj", "cu", "Curtailment, daily mean absolute error, GWh")]):
    st.line(ax, x, df[a], color=st.BLUE)
    st.line(ax, x, df[b], color=st.ORANGE)
    st.legend_squares(ax, [(st.BLUE, "January"), (st.ORANGE, "June")], loc="upper right")
    ax.axhline(df[a][0], color=st.NEUTRAL, lw=0.8, ls="--")
    ax.axhline(df[b][0], color=st.NEUTRAL, lw=0.8, ls="--")
    hi, lo = (a, b) if df[a].iloc[-1] >= df[b].iloc[-1] else (b, a)
    for col, dy in ((hi, 8), (lo, -13)):
        ax.annotate(f"{df[col].iloc[-1]:.1f}", (x[-1], df[col].iloc[-1]), xytext=(-10, dy),
                    textcoords="offset points", ha="center", fontsize=7.5)
    ax.set_xticks(x, df.step, rotation=55, ha="right", fontsize=7.5)
    ax.set_title(title, loc="left")
    ax.set_ylim(0, None)
axes[1].annotate("dashed: baseline", (x[-1], df.cu[0]), xytext=(0, 4), textcoords="offset points",
                 ha="right", fontsize=7.5, color=st.FAINT)
fig.savefig(OUT / "score_progress.png", dpi=250)
plt.close(fig)

# --- slide helpers -------------------------------------------------------------------------------
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
W, H = prs.slide_width, prs.slide_height
BLANK = prs.slide_layouts[6]


def text(slide, x, y, w, h, paras, size=16, color=INK, bold=False):
    """paras: list of str or (str, dict) with keys size, bold, color, bullet, space."""
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    for i, p in enumerate(paras):
        s, o = (p, {}) if isinstance(p, str) else p
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        run = para.add_run()
        run.text = ("•  " if o.get("bullet") else "") + s
        f = run.font
        f.name, f.size = FONT, Pt(o.get("size", size))
        f.bold = o.get("bold", bold)
        f.color.rgb = o.get("color", color)
        para.space_after = Pt(o.get("space", 6))
    return tb


def title(slide, t, sub=None):
    text(slide, Inches(0.6), Inches(0.35), W - Inches(1.2), Inches(0.8), [t], size=28, bold=True)
    if sub:
        text(slide, Inches(0.6), Inches(1.05), W - Inches(1.2), Inches(0.5), [sub], size=15, color=GREY)


def image(slide, path, x, y, w, h):
    """Place an image inside the box (x, y, w, h), keeping its aspect ratio, centred."""
    iw, ih = Image.open(path).size
    scale = min(w / iw, h / ih)
    pw, ph = int(iw * scale), int(ih * scale)
    slide.shapes.add_picture(str(path), x + (w - pw) // 2, y + (h - ph) // 2, pw, ph)


def caption(slide, s, y=Inches(7.0)):
    text(slide, Inches(0.6), y, W - Inches(1.2), Inches(0.4), [s], size=11, color=GREY)


def table(slide, rows, x, y, w, col_w=None, size=13, bold_rows=(0,), hl_rows=()):
    shp = slide.shapes.add_table(len(rows), len(rows[0]), x, y, w, Inches(0.4) * len(rows))
    tbl = shp.table
    for j in range(len(rows[0])):
        if col_w:
            tbl.columns[j].width = Emu(int(w * col_w[j]))
    for i, r in enumerate(rows):
        for j, v in enumerate(r):
            c = tbl.cell(i, j)
            c.fill.background()
            c.text = str(v)
            for p in c.text_frame.paragraphs:
                for run in p.runs:
                    run.font.name, run.font.size = FONT, Pt(size)
                    run.font.bold = i in bold_rows or i in hl_rows
                    run.font.color.rgb = BLUE if i in hl_rows else INK
    return tbl


def slide(t, sub=None):
    s = prs.slides.add_slide(BLANK)
    title(s, t, sub)
    return s


L, T = Inches(0.6), Inches(1.6)  # content area
CW, CH = W - Inches(1.2), H - Inches(2.3)

# ---- slide 1: results and changes ---------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
text(s, Inches(0.45), Inches(0.25), Inches(12.4), Inches(0.6),
     ["Backcasting Germany 2025: price and curtailment, calibrated"], size=26, bold=True)
text(s, Inches(0.45), Inches(0.85), Inches(12.4), Inches(0.4),
     [f"{GROUP}  ·  training weeks 6–12 Jan and 23–29 Jun 2025  ·  test week 15–21 Sep handed in"],
     size=13, color=GREY)
table(s, [["", "Price MAE Jan", "Price MAE Jun", "Curt. MAE Jan", "Curt. MAE Jun"],
          ["Baseline", "22.2", "18.7", "20.4", "72.5"],
          ["Final", "13.5", "14.6", "20.9", "17.5"],
          ["Change", "−39 %", "−22 %", "+2 %", "−76 %"]],
      Inches(0.45), Inches(1.35), Inches(6.9), col_w=[0.2, 0.2, 0.2, 0.2, 0.2], size=12, hl_rows=(2,))
image(s, OUT / "score_progress.png", Inches(0.35), Inches(3.05), Inches(7.1), Inches(3.0))
text(s, Inches(0.45), Inches(6.1), Inches(6.9), Inches(1.2), [
    ("Price in EUR/MWh (hourly), curtailment in GWh/day. Line chart: scores after each step of both group "
     "members. January bias +3.0 → −4.1, correlation 0.83 → 0.92; June 42 negative-price hours (obs. 32).",
     {"size": 10.5, "color": GREY}),
], size=10.5)
text(s, Inches(7.7), Inches(1.35), Inches(5.3), Inches(4.6), [
    ("What we changed — every change holds for any week", {"bold": True, "size": 14, "color": BLUE, "space": 4}),
    ("Wind: offshore into the right sea (Baltic 7.4 → 1.85 GW), capacity factor 0.48 → 0.34; onshore "
     "peaks 0.78 → 0.62", {"bullet": True, "size": 12, "space": 3}),
    ("Prices: gas, coal, oil, CO2 by month (World Bank, ECB, EU ETS); lignite at short-run cost 3.1 EUR/MWh",
     {"bullet": True, "size": 12, "space": 3}),
    ("Plants: must-run by month (2024), hard coal ≤ 7.8 GW (BNetzA), lignite ≤ 13.7 GW, French nuclear "
     "by month, biomass 3.3–5.2 GW, pumped storage 40 GWh in daily cycles, gas efficiency classes", {"bullet": True, "size": 12, "space": 3}),
    ("Trade: JAO flow-based limits per hour (net positions, MaxBex), CH and DK limits — published before "
     "the auction", {"bullet": True, "size": 12, "space": 3}),
    ("Bids: wind and solar at −2 EUR/MWh, small rooftop PV price-independent → negative prices",
     {"bullet": True, "size": 12, "space": 3}),
    ("No observed data of the test week used.", {"size": 11, "color": GREY, "space": 2}),
], size=12)
text(s, Inches(7.7), Inches(4.75), Inches(5.3), Inches(1.6), [
    ("Test week 15–21 September (handed in)", {"bold": True, "size": 14, "color": BLUE, "space": 4}),
    ("Mean price 38.3 EUR/MWh (−2 to 95), 34 negative hours", {"bullet": True, "size": 12, "space": 2}),
    ("Curtailment 457 GWh, peak 10 GW; windy Mon–Tue at 16 EUR/MWh", {"bullet": True, "size": 12, "space": 2}),
    ("Net export 743 GWh, mostly to Czechia and Poland", {"bullet": True, "size": 12, "space": 2}),
], size=12)

# ---- slide 2: fit and conclusions ------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
text(s, Inches(0.45), Inches(0.25), Inches(12.4), Inches(0.6),
     ["How well it fits — and what we conclude"], size=26, bold=True)
text(s, Inches(0.45), Inches(0.85), Inches(6.6), Inches(0.4),
     ["Final model (blue) against observed (black): January above, June below"], size=13, color=GREY)
image(s, FIG / "comparison_2025-01-06.png", Inches(0.3), Inches(1.25), Inches(4.35), Inches(3.05))
image(s, FIG / "comparison_2025-06-23.png", Inches(0.3), Inches(4.3), Inches(4.35), Inches(3.05))
text(s, Inches(4.95), Inches(1.25), Inches(8.0), Inches(6.1), [
    ("What worked", {"bold": True, "size": 15, "color": BLUE, "space": 3}),
    ("Real inputs beat tuning: monthly prices, published trade limits, 2024 must-run, the real fleet",
     {"bullet": True, "size": 13, "space": 3}),
    ("Diagnosing dispatch against reality found the biggest lever: winter gas CHP ran 7.9 GW, the model "
     "2.6 → January price MAE 18.2 → 14.4 in one step", {"bullet": True, "size": 13, "space": 3}),
    ("What remains", {"bold": True, "size": 15, "color": BLUE, "space": 3}),
    ("Price too flat within the day: evening peaks of 140–165 and deep negative prices missed "
     "(linear model, perfect foresight)", {"bullet": True, "size": 13, "space": 3}),
    ("January curtailment half the observed: 100 nodes hide bottlenecks (e.g. Büttel–Wilster); "
     "neighbours GB, Nordics, Italy, Spain missing", {"bullet": True, "size": 13, "space": 3}),
    ("Tested, not adopted", {"bold": True, "size": 15, "color": BLUE, "space": 3}),
    ("Water values, unit commitment, French nuclear offer steps, neighbour wind correction, line limit "
     "0.6, offshore at landing points — no robust gain or only shifting error between the weeks",
     {"bullet": True, "size": 13, "space": 3}),
    ("Lessons and next steps", {"bold": True, "size": 15, "color": BLUE, "space": 3}),
    ("A correct input can worsen a score when it removes an error that hid another one", {"bullet": True,
     "size": 13, "space": 3}),
    ("Next: more German nodes for curtailment; external zones priced from forward prices",
     {"bullet": True, "size": 13, "space": 3}),
    ("Reproduce: workshop/calibration.py, git log (each step with scores and reason)",
     {"size": 10.5, "color": GREY, "space": 0}),
], size=11.5)

pptx = OUT / "backcast_results.pptx"
prs.save(pptx)
print(pptx)

# --- PDF via LibreOffice (fonts registered for the user so the PDF uses Libre Franklin) ------------
soffice = shutil.which("soffice") or shutil.which("libreoffice")
if soffice:
    fontdir = Path.home() / ".fonts"
    fontdir.mkdir(exist_ok=True)
    for f in (ROOT / "workshop/plotstyle/fonts").glob("*.ttf"):
        if not (fontdir / f.name).exists():
            shutil.copy(f, fontdir / f.name)
    subprocess.run(["fc-cache", "-f", str(fontdir)], capture_output=True)
    subprocess.run([soffice, "--headless", "--convert-to", "pdf", "--outdir", str(OUT), str(pptx)],
                   capture_output=True, timeout=300)
    print(OUT / "backcast_results.pdf")
