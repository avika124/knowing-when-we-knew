"""Draw the README charts from the results tables.

    python scripts/readme_figures.py

Writes docs/figures/<name>-light.svg and <name>-dark.svg.  Plain SVG text, so
the charts stay sharp and the numbers in them can be checked by the tests.
"""

from __future__ import annotations

import json
import sys
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kwwk.hmm import nb_logpmf  # noqa: E402

TABLES = ROOT / "results" / "tables"
OUT = ROOT / "docs" / "figures"
HMM_LEVEL = "HMM (Baum-Welch, level)"
WIDTH = 760
SWEEP = 5.0  # seconds the animated replay takes

THEMES = {
    "light": {"surface": "#ffffff", "ink": "#191919", "muted": "#5f5f5f", "line": "#e2e2e2",
              "hmm": "#257de0", "after": "#b6d5f8", "other": "#8a8a8a", "tied": "#c6c6c6",
              "later": "#ec4647", "track": "#f1f1f1"},
    "dark": {"surface": "#0d1117", "ink": "#efefef", "muted": "#a6a6a6", "line": "#30363d",
             "hmm": "#338ced", "after": "#1c4675", "other": "#858585", "tied": "#4d535c",
             "later": "#eb6263", "track": "#1a1f27"},
}


# ---------------------------------------------------------------- data

def page_cases():
    return json.loads((ROOT / "results" / "page_cases.json").read_text())


def month_index(day):
    """Position of a date on the month axis, where 2004-01-01 is 0."""
    year, month, dom = (int(x) for x in day.split("-"))
    return (year - 2004) * 12 + month - 1 + (dom - 1) / 30.4


def leads_over_bcpnn(cases):
    """Months by which the HMM alarmed before BCPNN, where both alarmed."""
    both = [c for c in cases if None not in c["first"][:2]]
    rows = [{"brand": c["brand"], "event": c["event"], "gap": c["first"][1] - c["first"][0],
             "before_fda": c["lead"][0] > 0} for c in both]
    return sorted(rows, key=lambda r: (-r["gap"], r["brand"], r["event"]))


def record():
    """Earlier, tied and later counts at 11 false alarms, one entry per test."""
    speed, older, fresh = (pd.read_csv(TABLES / f"{n}_tests.csv") for n in ("speed", "older", "fresh"))

    def counts(table, **where):
        for column, value in {"allowed_false_alarms": 11, **where}.items():
            table = table[table[column] == value]
        assert len(table) == 1
        return tuple(int(x) for x in table.iloc[0][["earlier", "tied", "later"]])

    walk = {"settings": "walk-forward"}
    return [
        ("Against BCPNN, reports up to 2019", [
            ("39 cases in the paper", counts(speed, rival="BCPNN", **walk)),
            ("25 new cases", counts(older, rival="BCPNN", cases="new", **walk))]),
        ("Against BCPNN, reports up to 2026", [
            ("39 cases in the paper", counts(fresh, rival="BCPNN", cases_from="old")),
            ("25 new cases", counts(fresh, rival="BCPNN", cases_from="2010 to 2019")),
            ("11 cases since 2020", counts(fresh, rival="BCPNN", cases_from="fresh"))]),
        ("Against PRR, reports up to 2019", [
            ("39 cases in the paper", counts(speed, rival="PRR", **walk)),
            ("25 new cases", counts(older, rival="PRR", cases="new", **walk))]),
    ]


# ---------------------------------------------------------------- drawing

def text(x, y, words, kind="ink", size=15, anchor="start", weight=400, extra=""):
    return (f'<text x="{x:.1f}" y="{y:.1f}" class="{kind}" font-size="{size}" '
            f'font-weight="{weight}" text-anchor="{anchor}"{extra}>{escape(str(words))}</text>')


def rect(x, y, w, h, kind, r=0, extra=""):
    corner = f' rx="{r}"' if r else ""
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}"{corner} class="{kind}"{extra}/>'


def line(x1, y1, x2, y2, kind="grid"):
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" class="{kind}"/>'


def column(x, y0, y1, w, kind):
    """A bar from the baseline y0 to y1, rounded at the data end only."""
    r = min(4, w / 2, abs(y1 - y0))
    s = 1 if y1 > y0 else -1
    return (f'<path d="M{x:.1f} {y0:.1f}V{y1 - s * r:.1f}Q{x:.1f} {y1:.1f} {x + r:.1f} {y1:.1f}'
            f'H{x + w - r:.1f}Q{x + w:.1f} {y1:.1f} {x + w:.1f} {y1 - s * r:.1f}V{y0:.1f}Z" class="{kind}"/>')


def heading(title, note):
    return [text(24, 36, title, size=19, weight=600), text(24, 60, note, "muted")]


def legend(x, y, items):
    """Swatch and name pairs in a row.  Each item is (class, name, room it needs)."""
    out = []
    for kind, name, room in items:
        out += [rect(x, y - 11, 12, 12, kind, 3), text(x + 18, y, name, "muted", 14)]
        x += room
    return out


def svg(height, title, body, theme, css=""):
    c = THEMES[theme]
    fills = "".join(f".{k}{{fill:{v}}}" for k, v in c.items() if k not in ("line", "surface"))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" width="{WIDTH}" '
            f'height="{height}" role="img" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', '
            f'Helvetica, Arial, sans-serif">\n<title>{escape(title)}</title>\n<style>{fills}'
            f'.grid{{stroke:{c["line"]};stroke-width:1}}.axis{{stroke:{c["other"]};stroke-width:1}}'
            f'.fda{{stroke:{c["muted"]};stroke-width:1.5;stroke-dasharray:6 4}}'
            f'.lead{{stroke:{c["muted"]};stroke-width:1}}'
            f'.act{{fill:{c["ink"]};stroke:{c["surface"]};stroke-width:1}}{css}</style>\n'
            f'<rect width="{WIDTH}" height="{height}" rx="8" fill="{c["surface"]}"/>\n'
            + "\n".join(body) + "\n</svg>\n")


# ---------------------------------------------------------------- charts

def replay(theme):
    """One case, month by month.  Plays once, then stays on the full chart."""
    case = next(c for c in page_cases()["cases"] if c["id"] == "lenalidomide__second_primary_malignancy")
    months, left, right, top, base = len(case["reports"]), 84, 736, 128, 318
    step = (right - left) / months
    X = lambda m: left + m * step
    Y = lambda n: base - n * (base - top) / 40
    when = lambda m: SWEEP * m / months
    first, acted = case["first"][0], month_index(case["acted"])
    on = {m for a, b in case["alarms"][0] for m in range(a, b + 1)}

    body = heading("One drug, replayed month by month",
                   "Revlimid and second cancers. Bars are reports to the FDA, blue while the HMM is in alarm.")
    for n in (10, 20, 30, 40):
        body += [line(left, Y(n), right, Y(n)), text(left - 10, Y(n) + 5, n, "muted", 14, "end")]
    for m, n in enumerate(case["reports"]):
        if n:
            body.append(rect(X(m) + 0.5, Y(n), step - 1, base - Y(n), "hmm" if m in on else "other",
                             extra=f' style="animation:rise .35s {when(m):.2f}s both"'))
    points = " ".join(f"{X(m) + step / 2:.1f},{Y(e):.1f}" for m, e in enumerate(case["expected"]))
    body += [f'<polyline points="{points}" pathLength="1" class="expected"/>', line(left, base, right, base, "axis")]
    body.append(text(right, top - 12, "Line: reports expected at the usual rate", "muted", 14, "end"))

    for row, (name, runs) in enumerate(zip(["HMM", "BCPNN", "PRR", "GPS"], case["alarms"])):
        y = base + 16 + row * 21
        body += [text(left - 10, y + 11, name, "ink", 14, "end", 600 if row == 0 else 400),
                 rect(left, y, right - left, 12, "track", 2)]
        for a, b in runs:
            length = b + 1 - a
            body.append(rect(X(a), y, max(length * step, 2), 12, "other" if row else "hmm", 2,
                             f' style="animation:grow {when(length):.2f}s {when(a):.2f}s linear both"'))
    bottom = base + 16 + 4 * 21
    for year in range(2004, 2020, 3):
        body.append(text(X((year - 2004) * 12), bottom + 16, year, "muted", 14, "start" if year == 2004 else "middle"))

    alarm = f' style="animation:show .4s {when(first):.2f}s both"'
    fda = f' style="animation:show .4s {when(acted):.2f}s both"'
    y = top - 30
    body += [
        f"<g{alarm}>", line(X(first), y - 2, X(first), bottom - 7, "lead"),
        text(X(first) - 6, y + 9, "HMM alarm", "ink", 14, "end", 600),
        text(X(first) - 6, y + 26, "April 2006", "muted", 14, "end"), "</g>",
        f"<g{fda}>", line(X(acted), y - 2, X(acted), bottom - 7, "fda"),
        text(X(acted) + 8, y + 9, "FDA acts", "ink", 14, "start", 600),
        text(X(acted) + 8, y + 26, "April 2011", "muted", 14),
        line(X(first) + 4, y + 16, X(acted) - 4, y + 16, "lead"),
        text((X(first) + X(acted)) / 2, y + 10, f"{case['lead'][0]:.0f} months", "ink", 14, "middle"), "</g>",
        f'<line x1="{left}" y1="{top - 8}" x2="{left}" y2="{bottom - 7}" class="head"/>']
    css = (f".expected{{fill:none;stroke:{THEMES[theme]['ink']};stroke-width:1.5;stroke-linejoin:round;"
           f"stroke-dasharray:1;animation:draw {SWEEP}s linear both}}"
           f".head{{stroke:{THEMES[theme]['ink']};stroke-width:1.5;opacity:0;animation:move {SWEEP}s linear}}"
           "rect{transform-box:fill-box}"
           "@keyframes rise{from{transform:scaleY(0)}}@keyframes grow{from{transform:scaleX(0)}}"
           "@keyframes draw{from{stroke-dashoffset:1}to{stroke-dashoffset:0}}@keyframes show{from{opacity:0}}"
           f"@keyframes move{{from{{opacity:1}}95%{{opacity:1}}to{{opacity:0;transform:translateX({right - left}px)}}}}"
           "[style*=rise]{transform-origin:50% 100%}[style*=grow]{transform-origin:0 50%}"
           "@media (prefers-reduced-motion:reduce){*{animation:none!important}}")
    return svg(bottom + 34, "Revlimid and second cancers, replayed month by month", body, theme, css)


def all_cases(theme):
    """Every case as one row: when the HMM was in alarm, and when the FDA acted."""
    page = page_cases()
    cases = sorted(page["cases"], key=lambda c: (c["acted"], c["id"]))
    left, right, top, pitch = 24, 628, 118, 7.5
    step = (right - left) / len(page["months"])
    X = lambda m: left + m * step
    bottom = top + pitch * len(cases)

    body = heading("All 64 cases at a glance",
                   "One row for each drug and side effect, in order of when the FDA acted.")
    body += legend(24, 90, [("hmm", "HMM in alarm before the FDA acted", 262),
                            ("after", "in alarm after", 128), ("ink", "FDA acted", 0)])
    for year in range(2004, 2021, 4):
        x = X((year - 2004) * 12)
        body += [line(x, top - 6, x, bottom + 4),
                 text(x, bottom + 22, year, "muted", 14, "start" if year == 2004 else "middle")]
    named = {"Vioxx": "acute_mi", "Avandia": "acute_mi", "Revlimid": "second_primary_malignancy",
             "Feraheme": "", "Onfi": "", "Verzenio": ""}
    for row, case in enumerate(cases):
        y, acted = top + row * pitch, month_index(case["acted"])
        body.append(rect(left, y, right - left, pitch - 2, "track"))
        for a, b in case["alarms"][0]:
            for start, end, kind in ((a, min(b + 1, acted), "hmm"), (max(a, acted), b + 1, "after")):
                if end > start:
                    body.append(rect(X(start), y, (end - start) * step, pitch - 2, kind))
        body.append(rect(X(acted) - 2, y - 1, 4, pitch, "act", 1))
        if case["brand"] in named and case["id"].endswith(named[case["brand"]]):
            mid = y + (pitch - 2) / 2
            body += [line(right + 4, mid, right + 16, mid, "lead"), text(right + 21, mid + 5, case["brand"], "muted", 14)]
    return svg(round(bottom + 38), "When the HMM was in alarm and when the FDA acted, 64 cases", body, theme)


def lead(theme):
    """Months gained or lost against BCPNN, one column per case."""
    rows = leads_over_bcpnn(page_cases()["cases"])
    left, top, bottom, pitch, w = 64, 112, 372, 18, 12
    Y = lambda v: top + (60 - v) * (bottom - top) / 110
    X = lambda i: left + 8 + i * pitch
    body = heading("How many months sooner than BCPNN?",
                   f"The {len(rows)} cases where both methods alarmed, at 11 false alarms each.")
    body += legend(24, 90, [("hmm", "HMM first, before the FDA acted", 246),
                            ("after", "HMM first, after the FDA acted", 240), ("later", "BCPNN first", 0)])
    for v in (-40, -20, 20, 40, 60):
        body += [line(left, Y(v), 740, Y(v)), text(left - 10, Y(v) + 5, f"{v:+d}".replace("-", "\u2212"), "muted", 14, "end")]
    for i, r in enumerate(rows):
        kind = "later" if r["gap"] < 0 else "hmm" if r["before_fda"] else "after"
        if r["gap"]:
            body.append(column(X(i), Y(0), Y(r["gap"]), w, kind))
        else:
            body.append(f'<circle cx="{X(i) + w / 2:.1f}" cy="{Y(0):.1f}" r="4" class="other"/>')
    body += [line(left, Y(0), 740, Y(0), "axis"), text(left - 10, Y(0) + 5, 0, "muted", 14, "end")]
    for i in range(4):
        body.append(text(X(i) + w + 6, Y(rows[i]["gap"]) + 11, f"{rows[i]['brand']}, {rows[i]['gap']} months", "ink", 14))
    worst = len(rows) - 1
    body.append(text(X(worst) - 6, Y(rows[worst]["gap"]) - 1,
                     f"{rows[worst]['brand']}, {-rows[worst]['gap']} months later", "ink", 14, "end"))
    first = sum(r["gap"] > 0 for r in rows)
    tied = sum(r["gap"] == 0 for r in rows)
    y = Y(0) + 26
    body += [text((X(0) + X(first - 1) + w) / 2, y, f"HMM first in {first}", "ink", 15, "middle", 600),
             text((X(first) + X(first + tied - 1) + w) / 2, y, f"tied in {tied}", "ink", 15, "middle", 600)]
    return svg(bottom + 22, "Months by which the HMM alarmed before BCPNN", body, theme)


def scoreboard(theme):
    """Every case as a square: earlier, tied or later than the rival."""
    body = heading("Does the lead hold up?",
                   "Each square is one case where both methods alarmed, at 11 false alarms each.")
    body += legend(24, 90, [("hmm", "HMM first", 104), ("tied", "tied", 66), ("later", "HMM later", 0)])
    left, cell, y = 200, 15, 126
    for name, rows in record():
        body.append(text(24, y, name, "ink", 15, weight=600))
        y += 26
        for label, counts in rows:
            body.append(text(24, y, label, "muted", 15))
            i = 0
            for n, kind in zip(counts, ("hmm", "tied", "later")):
                for _ in range(n):
                    body.append(rect(left + i * cell, y - 12, cell - 2, cell - 2, kind, 3))
                    i += 1
            words = ", ".join(f"{n} {k}" for n, k in zip(counts, ("first", "tied", "later")))
            body.append(text(left + i * cell + 8, y, words, "ink", 14))
            y += 25
        y += 14
    return svg(round(y - 8), "Cases where the HMM was first, tied or later, by test", body, theme)


def planted(theme):
    """Share of planted signals found, by how large the planted rise is."""
    table = pd.read_csv(TABLES / "injection.csv")
    left, right, top, bottom = 72, 560, 92, 330
    sizes = sorted(table["effect"].unique())
    X = lambda e: left + 24 + (np.log(e) - np.log(sizes[0])) / np.log(sizes[-1] / sizes[0]) * (right - left - 24)
    Y = lambda share: bottom - share * (bottom - top)
    body = heading("How many planted signals does each method find?",
                   "Extra reports added to 187 harmless pairs, from a random date on.")
    for share in (0.25, 0.5, 0.75, 1):
        body += [line(left, Y(share), right, Y(share)), text(left - 10, Y(share) + 5, f"{share:.0%}", "muted", 14, "end")]
    body += [line(left, bottom, right, bottom, "axis"), text(left - 10, bottom + 5, "0%", "muted", 14, "end")]
    for e in sizes:
        body.append(text(X(e), bottom + 22, f"+{e - 1:.0f}", "muted", 14, "middle"))
    body.append(text((left + right) / 2, bottom + 46, "Rise planted in the reporting ratio", "muted", 14, "middle"))
    curve = {m: table[table["method"] == m].set_index("effect").loc[sizes] for m in table["method"].unique()}
    hmm = curve[HMM_LEVEL]
    band = [f"{X(e):.1f},{Y(hmm.loc[e, 'detected_low']):.1f}" for e in sizes]
    band += [f"{X(e):.1f},{Y(hmm.loc[e, 'detected_high']):.1f}" for e in reversed(sizes)]
    body.append(f'<polygon points="{" ".join(band)}" class="hmm" opacity="0.14"/>')
    for method in ("PRR", "GPS", "BCPNN", HMM_LEVEL):
        kind = "hmm" if method == HMM_LEVEL else "other"
        points = [(X(e), Y(curve[method].loc[e, "detected"])) for e in sizes]
        body.append(f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in points)}" class="{kind}-line"/>')
        body += [f'<circle cx="{a:.1f}" cy="{b:.1f}" r="4.5" class="{kind} dot"/>' for a, b in points]
    for e in (5.0, 10.0):
        a, b = hmm.loc[e, "detected"], curve["BCPNN"].loc[e, "detected"]
        if e == sizes[-1]:
            body += [text(X(e) + 14, Y(a) + 1, f"HMM, {a:.0%}", "ink", 15, weight=600),
                     text(X(e) + 14, Y(b) + 9, f"BCPNN, {b:.0%}", "ink", 15),
                     text(X(e) + 14, Y(b) + 28, "PRR and GPS overlap it", "muted", 14)]
        else:
            body += [text(X(e) - 10, Y(a) - 12, f"{a:.0%}", "ink", 15, "end", 600),
                     text(X(e) + 8, Y(b) - 12, f"{b:.0%}", "ink", 15, "end")]
    c = THEMES[theme]
    css = "".join(f".{k}-line{{fill:none;stroke:{c[k]};stroke-width:2;stroke-linejoin:round}}" for k in ("hmm", "other"))
    css += f".dot{{stroke:{c['surface']};stroke-width:2}}"
    return svg(bottom + 64, "Share of planted signals found, by size", body, theme, css)


def model(theme):
    """The two hidden states and what each one expects to see."""
    learned = pd.read_csv(TABLES / "prospective_settings.csv").iloc[-1]
    expected, top_count = 5, 30
    c = THEMES[theme]
    body = heading("Two hidden states",
                   "The model never sees the state. It only sees how many reports came in each month.")
    centers, panel, y = {"safe": 200, "risky": 560}, 270, 136
    body += [f'<path d="M{centers["safe"] + 52} {y}H{centers["risky"] - 60}" class="arrow" marker-end="url(#tip)"/>',
             text(380, y - 12, f"{learned['p_safe_to_risky']:.1%} chance each month", "ink", 14, "middle"),
             text(380, y + 22, "no way back", "muted", 14, "middle")]
    base, height = 344, 104
    peak = max(np.exp(nb_logpmf(np.arange(top_count + 1), learned[f"rho_{s}"] * expected, learned[f"k_{s}"])).max()
               for s in centers)
    for state, cx in centers.items():
        kind = "hmm" if state == "risky" else "other"
        rate, spread = learned[f"rho_{state}"], learned[f"k_{state}"]
        body += [f'<circle cx="{cx}" cy="{y}" r="44" class="state {kind}-ring"/>',
                 text(cx, y + 6, state.capitalize(), "ink", 17, "middle", 600),
                 text(cx, 212, f"about {rate:.1f} times the expected reports", "ink", 15, "middle")]
        x0, w = cx - panel / 2, panel / (top_count + 1)
        share = np.exp(nb_logpmf(np.arange(top_count + 1), rate * expected, spread))
        for n, p in enumerate(share):
            body.append(rect(x0 + n * w + 1, base - height * p / peak, w - 2, height * p / peak, kind))
        body.append(line(x0, base, x0 + panel, base, "axis"))
        for n in (0, 10, 20, 30):
            body.append(text(x0 + (n + 0.5) * w, base + 18, n, "muted", 14, "middle"))
    body.append(text(380, base + 42, f"Reports in a month when {expected} are expected, and how likely each number is",
                     "muted", 14, "middle"))
    body.append(f'<defs><marker id="tip" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" '
                f'orient="auto"><path d="M0 0L10 5L0 10z" fill="{c["muted"]}"/></marker></defs>')
    css = (f".arrow{{stroke:{c['muted']};stroke-width:2;fill:none}}.state{{stroke-width:2.5;fill:{c['surface']}}}"
           f".hmm-ring{{stroke:{c['hmm']}}}.other-ring{{stroke:{c['other']}}}")
    return svg(base + 60, "The hidden Markov model: safe and risky", body, theme, css)


CHARTS = {"replay": replay, "all-cases": all_cases, "lead": lead,
          "scoreboard": scoreboard, "planted": planted, "model": model}


def build():
    return {f"{name}-{theme}.svg": draw(theme) for name, draw in CHARTS.items() for theme in THEMES}


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, content in build().items():
        (OUT / name).write_text(content)
        print(f"docs/figures/{name}, {len(content) / 1024:.0f} KB")
