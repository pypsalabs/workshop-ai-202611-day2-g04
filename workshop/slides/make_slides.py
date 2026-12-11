# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Build the results slides of the backcast group work.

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
    ("Final", 13.6, 14.5, 21.3, 18.1),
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

# 1 title
s = prs.slides.add_slide(BLANK)
text(s, L, Inches(2.2), CW, Inches(1.6),
     ["Backcasting the German power system of 2025",
      ("Calibrating day-ahead price and TSO-ordered curtailment", {"size": 22, "bold": False, "color": GREY})],
     size=40, bold=True)
text(s, L, Inches(4.6), CW, Inches(1.2),
     [GROUP, ("PyPSA x AI workshop 2, PyPSA-Eur backcast  ·  test week 15–21 September 2025 handed in",
              {"size": 16, "color": GREY})], size=20)

# 2 task
s = slide("The task", "Make a 100-node model of Germany (plus 9 neighbours) reproduce two observed quantities")
text(s, L, T, Inches(6.2), CH, [
    ("Day-ahead price DE-LU, hourly — from the market run (Germany as one price zone)", {"bullet": True}),
    ("Wind and solar curtailment ordered by the TSOs, daily — grid run minus market run", {"bullet": True}),
    ("Tuned on two training weeks: 6–12 January and 23–29 June 2025", {"bullet": True}),
    ("Handed in: 15–21 September 2025, scored by the organisers", {"bullet": True}),
], size=17)
text(s, Inches(7.2), T, Inches(5.5), CH, [
    ("Our rule for every change", {"bold": True, "size": 17}),
    ("It must hold for any week of 2025: inputs from earlier years, published limits or physics — "
     "not numbers fitted to the two training weeks.", {"size": 15}),
    ("No observed outcomes of the test week", {"bold": True, "size": 17}),
    ("Only what was known before the auction: fuel and CO2 prices, capacities, JAO trade limits. "
     "September French nuclear interpolated from August and October.", {"size": 15}),
], size=15)

# 3 results at a glance
s = slide("Results at a glance", "Training weeks: three of four scores clearly better than the baseline")
table(s, [["", "Price MAE Jan", "Price MAE Jun", "Curtailment MAE Jan", "Curtailment MAE Jun"],
          ["Baseline", "22.2", "18.7", "20.4", "72.5"],
          ["Final model", "13.6", "14.5", "21.3", "18.1"],
          ["Change", "−39 %", "−22 %", "+4 %", "−75 %"]],
      L, T, Inches(7.4), col_w=[0.2, 0.2, 0.2, 0.2, 0.2], size=14, hl_rows=(2,))
text(s, Inches(8.3), T, Inches(4.5), Inches(2.2), [
    ("EUR/MWh (price, hourly) and GWh/day (curtailment, daily)", {"size": 12, "color": GREY}),
    ("January price bias +3.0 → −0.5 EUR/MWh, correlation 0.83 → 0.93", {"bullet": True, "size": 14}),
    ("June: negative prices now modelled (42 h, observed 32)", {"bullet": True, "size": 14}),
], size=14)
image(s, OUT / "score_progress.png", L, Inches(3.4), CW, Inches(3.6))
caption(s, "Scores after each step, each measured on the model of that day (steps of both group members).")

# 4-5 before/after
for week, name, note in [
    ("2025-01-06", "January",
     "Windy Monday/Tuesday now close (bias +11/+13, was +59/+35 mid-way); from Wednesday too flat; curtailment about half the observed."),
    ("2025-06-23", "June",
     "Midday prices now drop below zero; curtailment from 3.2× to 1.4× the observed total, still too spiky."),
]:
    s = slide(f"{name}: baseline against final model", "Observed in black, model in blue")
    image(s, BASE / week / "comparison.png", L, T, CW / 2 - Inches(0.1), CH - Inches(0.3))
    image(s, FIG / f"comparison_{week}.png", L + CW / 2 + Inches(0.1), T, CW / 2 - Inches(0.1), CH - Inches(0.3))
    text(s, L, Inches(1.45), Inches(3), Inches(0.3), [("Baseline", {"bold": True})], size=13, color=GREY)
    text(s, L + CW / 2 + Inches(0.1), Inches(1.45), Inches(3), Inches(0.3), [("Final model", {"bold": True})],
         size=13, color=BLUE)
    caption(s, note)

# 6 wind
s = slide("What we changed (1/3): wind", "The weather-based profiles overstated offshore and made onshore too peaky")
image(s, FIG / "profiles/wind_correction.png", L, T, Inches(7.2), CH)
text(s, Inches(8.1), T, Inches(4.7), CH, [
    ("Offshore moved to the right sea: Baltic 7.4 → 1.85 GW, North Sea the rest", {"bullet": True}),
    ("Offshore capacity factor 0.48 → 0.34 (measured 0.32 after curtailment)", {"bullet": True}),
    ("Onshore: same annual mean (0.18), peaks 0.78 → 0.62", {"bullet": True}),
    ("Fitted on 2025 without September, from fleet statistics only", {"bullet": True}),
], size=15)

# 7 prices & fleet
s = slide("What we changed (2/3): prices and plants", "Monthly inputs instead of flat cost data; plants as they run")
image(s, FIG / "profiles/fuel_co2_prices.png", L, T, Inches(6.1), Inches(3.5))
image(s, FIG / "profiles/fleet_by_month.png", Inches(6.8), T, Inches(6.1), Inches(3.5))
text(s, L, Inches(5.25), CW, Inches(2), [
    ("Gas, coal, oil, CO2 by month (World Bank, ECB, EU ETS); lignite at its short-run fuel cost 3.1 EUR/MWh",
     {"bullet": True}),
    ("Must-run of lignite, coal and gas by month (10th percentile of 2024); hard coal ≤ 10 GW, lignite ≤ 13.7 GW",
     {"bullet": True}),
    ("French nuclear by month (51–56 GW winter, 40 GW summer); biomass 3.3–5.2 GW; waste 1 GW; "
     "German pumped storage 40 GWh instead of 138; gas plants in efficiency classes", {"bullet": True}),
], size=14)

# 8 trade & bids
s = slide("What we changed (3/3): trade and bids", "Germany could export up to 30 GW at noon — the market allowed about 15")
image(s, FIG / "profiles/trade_limits.png", L, T, Inches(7.6), CH)
text(s, Inches(8.5), T, Inches(4.3), CH, [
    ("JAO flow-based limits per hour: net position of every Core zone and bilateral MaxBex — "
     "published before the auction, so also used for the test week", {"bullet": True}),
    ("Switzerland 3.9 / 1.1 GW (ElCom), Denmark 2.5 GW", {"bullet": True}),
    ("Wind and solar bid −2 EUR/MWh (median negative price 2024); small rooftop PV price-independent",
     {"bullet": True}),
    ("→ negative prices possible; June curtailment 736 → 320 GWh (observed 230)", {"bullet": True, "bold": True}),
], size=15)

# 9 january
s = slide("Why January was hard — and what fixed it", "Dispatch right, price wrong on the windy days")
image(s, FIG / "diagnosis_2025-01-06.png", L, T, Inches(5.6), CH)
text(s, Inches(6.5), T, Inches(6.3), CH, [
    ("The problem (mid-way)", {"bold": True, "size": 17, "color": BLUE}),
    ("On windy 6–7 January the model ran German plants as they really ran, but the price was 35–60 EUR/MWh "
     "too high; the whole west (FR, BE, NL) 30–40 too expensive", {"bullet": True}),
    ("Cause: German gas CHP ran 7.9 GW in reality, 2.6 GW in the model; coal ran instead, and oversized "
     "pumped storage (138 GWh) carried Monday's wind into Thursday's prices", {"bullet": True}),
    ("What fixed it", {"bold": True, "size": 17, "color": BLUE}),
    ("Winter must-run, coal caps, pumped storage 40 GWh, lignite short-run cost, JAO MaxBex", {"bullet": True}),
    ("Monday/Tuesday bias now +11 / +13; Belgium 58 (obs. 59), Netherlands 61 (obs. 69)", {"bullet": True}),
    ("What remains", {"bold": True, "size": 17, "color": BLUE}),
    ("From Wednesday too flat: standard deviation 9 vs 23 EUR/MWh, evening peaks of 140–165 missed; "
     "France on windy days now too cheap (37 vs 55)", {"bullet": True}),
], size=14)

# 10 curtailment
s = slide("Curtailment: where and what", "Model offshore-heavy and concentrated at one North Sea node")
image(s, FIG / "curtailment/curtailment_daily.png", L, T, CW, Inches(2.6))
image(s, FIG / "curtailment/curtailment_map.png", L, Inches(4.3), Inches(6.6), Inches(2.6))
text(s, Inches(7.4), Inches(4.3), Inches(5.4), Inches(2.6), [
    ("Offshore 51–57 % of the model's curtailment; node DE0 36AC 60–75 %", {"bullet": True}),
    ("100 nodes hide bottlenecks inside nodes (e.g. Büttel–Wilster); only a few lines ever bind", {"bullet": True}),
    ("Line limit 0.6 / 0.65 / 0.7 only shifts error between January and June → kept at 0.7", {"bullet": True}),
], size=14)

# 11-12 test week
s = slide("Test week 15–21 September: what we predict", "Model only — observed data stays with the organisers")
image(s, FIG / "test_week/price_curtailment.png", L, T, Inches(8.0), CH)
text(s, Inches(8.9), T, Inches(3.9), CH, [
    ("Mean price 39.3 EUR/MWh (−2 to 95)", {"bullet": True}),
    ("34 negative-price hours", {"bullet": True}),
    ("Curtailment 457 GWh, peak 11 GW", {"bullet": True}),
    ("Windy Monday–Tuesday: 16 EUR/MWh, exports 250 GWh/day", {"bullet": True}),
    ("From Wednesday gas sets evening peaks of 85–95", {"bullet": True}),
], size=15)
s = slide("Test week: supply and trade", "Wind-rich week; Germany a net exporter (754 GWh), mostly to Czechia and Poland")
image(s, FIG / "test_week/generation_mix.png", L, T, Inches(6.6), CH)
image(s, FIG / "test_week/trade.png", Inches(7.2), T, Inches(5.6), Inches(2.6))
text(s, Inches(7.4), Inches(4.5), Inches(5.4), Inches(2.4), [
    ("Supply 9.8 TWh for 8.5 TWh German load: onshore wind 3.6, solar 2.4, offshore 1.0 TWh", {"bullet": True}),
    ("Exports to Czechia 444 and Poland 406 GWh; imports from Denmark 319 GWh", {"bullet": True}),
    ("Price set abroad or by storage in 114 of 168 hours", {"bullet": True}),
], size=14)

# 13 not adopted
s = slide("Tested and not adopted", "Each tried on both training weeks; kept out when the gain was not robust or not founded")
table(s, [["Idea", "Price MAE Jan / Jun", "Why not"],
          ["Water values for reservoirs", "28.8 / 14.6", "worse"],
          ["Unit commitment (start-up costs)", "24.4 / 14.5", "price stays flat"],
          ["French nuclear as offer steps (2024)", "22.3 / 14.7", "January worse"],
          ["German wind correction for neighbours", "27.8 / 14.7", "curve not fitted to their fleets"],
          ["Gas efficiency terciles (own variant)", "21.4 / 14.9", "no robust gain"],
          ["Heat-led gas CHP with heat credit", "14.2 / 14.5", "+0.2 for an extra mechanism"],
          ["Line limit 0.6 instead of 0.7", "curtailment 14.4 / 24.1", "shifts error between weeks"],
          ["Offshore at real landing points", "curtailment 27.8 / 16.6", "needs the grid at Büttel fixed too"]],
      L, T, CW, col_w=[0.42, 0.24, 0.34], size=14)
caption(s, "All of them remain in workshop/experiment.py or as switches in calibration.py.")

# 14 final statements
s = slide("Final statements")
text(s, L, Inches(1.4), Inches(6.1), Inches(5.8), [
    ("What worked", {"bold": True, "size": 19, "color": BLUE}),
    ("Inputs from real data beat parameter tuning: monthly fuel/CO2 prices, published trade limits, "
     "must-run from 2024, the real fleet", {"bullet": True}),
    ("Price errors down 39 % (Jan) and 22 % (Jun); June curtailment down 75 %; negative prices now appear",
     {"bullet": True}),
    ("Diagnose before changing: compare dispatch, flows and price setters with what really ran — "
     "that found the winter must-run, the biggest single gain (January price MAE 18.2 → 14.4 in that step)", {"bullet": True}),
    ("What remains", {"bold": True, "size": 19, "color": BLUE}),
    ("Price too flat within the day: no evening peaks, no deep negative prices (a linear, perfect-foresight model)",
     {"bullet": True}),
    ("Neighbours outside the model (GB, Nordics, Italy, Spain) are missing; France too cheap on windy days", {"bullet": True}),
    ("January curtailment about half the observed: 100 nodes hide the real bottlenecks", {"bullet": True}),
], size=15)
text(s, Inches(7.1), Inches(1.4), Inches(5.7), Inches(5.8), [
    ("Lessons", {"bold": True, "size": 19, "color": BLUE}),
    ("A correct input can make a score worse when it removes an error that hid another one "
     "(neighbour wind, offshore at Büttel)", {"bullet": True}),
    ("Two-week training sets invite overfitting: we kept only changes that hold for any week", {"bullet": True}),
    ("Working in parallel on one file costs time: we solved the must-run problem twice", {"bullet": True}),
    ("Next steps", {"bold": True, "size": 19, "color": BLUE}),
    ("More German nodes (or explicit landing-point bottlenecks) for curtailment", {"bullet": True}),
    ("External zones (GB, NO, SE) priced from forward prices known before the auction", {"bullet": True}),
], size=15)

# 15 reproducibility
s = slide("How to reproduce", "Everything is in the group repository")
text(s, L, T, CW, CH, [
    ("pixi run snakemake backcast_all backcast_test -c4 --configfile config/config.backcast.yaml",
     {"size": 14, "color": BLUE}),
    ("workshop/calibration.py — all model changes, each with its source and reason", {"bullet": True}),
    ("data/custom_extra_functionality.py — JAO and border limits; data/backcast/jao/ — limits per week",
     {"bullet": True}),
    ("workshop/experiment.py — quick market-run tests of every idea tried", {"bullet": True}),
    ("workshop/diagnose_week.py, plot_profiles.py, plot_curtailment.py, report_test_week.py — figures",
     {"bullet": True}),
    ("workshop/submission/2025-09-15.csv — the handed-in predictions", {"bullet": True}),
    ("git log — every step with its scores and the reason it was kept or dropped", {"bullet": True}),
], size=16)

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
