"""Generate the README's accessible SVG figure from the saved replay."""
import json
import sys
from datetime import date
from pathlib import Path

html = Path(sys.argv[1]).read_text(encoding="utf-8")
run = json.loads(html.split('id="run" type="application/json">')[1].split("</script>")[0])
meta = run["summary"]
real = meta["source"] == "tehran"
dates = run["dates"]
values = [v[0] / 1e6 for v in run["actual"]]
lo, mid, hi = zip(*[[v / 1e6 for v in row[0]] for row in run["models"]["neural"]])
name = "Tehran   /   Residential ATM" if real else "Synthetic   /   " + meta["sites"][0]
ymax = max(20, (max(max(values), max(hi)) // 20 + 1) * 20)
x = lambda i: round(65 + i * 680 / (len(values) - 1), 2)
y = lambda v: round(318 - 210 * v / ymax, 2)
points = lambda s: [f"{x(i)},{y(v)}" for i,v in enumerate(s)]
svg = [f'''<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="400" viewBox="0 0 1120 400" role="img" aria-labelledby="title desc">
<title id="title">{name} and network error</title>
<desc id="desc">One-day forecasts, observations and calibrated bands for one ATM. The right panel compares weighted absolute error across all sites.</desc>
<rect width="1120" height="400" rx="18" fill="#f6f9f8"/>
<g font-family="Inter, Arial, sans-serif" fill="#122d36">
<path d="M780 36V364" stroke="#cededb"/>
<text x="32" y="38" font-weight="bold" letter-spacing="1.5" font-size="12" fill="#007863">FLOATLINE   /   DAILY WITHDRAWALS</text>
<text x="32" y="73" font-size="23" font-weight="bold">{name}</text>
<g font-size="13"><path d="M389 66h22" stroke="#153442" stroke-width="3"/><text x="420" y="71">Observed</text>
<path d="M505 66h22" stroke="#008d73" stroke-width="3"/><text x="536" y="71">Forecast</text>
<rect x="614" y="59" width="22" height="14" rx="3" fill="#b5e5d7"/><text x="645" y="71">80% target</text></g>''']
for i in range(5):
    v = ymax * i / 4
    svg.append(f'''<path d="M65 {y(v)}H745" stroke="#dbe7e4"/>
<text x="55" y="{y(v)+4}" text-anchor="end" font-size="12" fill="#536b73">{v:g}M</text>''')
svg.append(f'''<polygon points="{' '.join(points(lo) + points(hi)[::-1])}" fill="#c7ebdf"/>''')
for series, color, width in [(mid, "#008d73", 2), (values, "#153442", 1.5)]:
    svg.append(f'''<polyline points="{' '.join(points(series))}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round"/>''')
for i in range(7):
    j = round(i * (len(dates) - 1) / 6)
    day = date.fromisoformat(dates[j]).strftime("%b %d")
    svg.append(f'<text x="{x(j)}" y="344" font-size="13" text-anchor="middle" fill="#536b73">{day}</text>')
svg.append(f'''<text x="32" y="379" font-size="12" fill="#536b73">Millions of source units   /   {dates[0]} to {dates[-1]}</text>
<text x="814" y="65" font-weight="bold" font-size="22">Network error</text>
<text x="814" y="92" fill="#536b73" font-size="14">WAPE across {len(meta["sites"])} ATMs · lower is better</text>''')
best = max(row["adjusted"]["wape"] for row in meta["scores"].values())
winner = min(meta["scores"], key=lambda k: meta["scores"][k]["adjusted"]["wape"])
for i, (key, label) in enumerate([("neural", "Quantile network"), ("gbm", "Gradient boosting"), ("weekday", "8-week median"), ("lag7", "Last week")]):
    value = meta["scores"][key]["adjusted"]["wape"]
    top = 140 + 56*i
    color = "#007863" if key == winner else "#94aeb4"
    svg.append(f'''<text x="814" y="{top}" font-size="15">{label}</text>
<text x="1084" y="{top}" font-weight="bold" text-anchor="end" font-size="16">{value:.2%}</text>
<rect x="814" y="{top+14}" width="270" height="10" rx="4" fill="#e2ecea"/>
<rect x="814" y="{top+14}" width="{270*value/best:.2f}" height="10" rx="4" fill="{color}"/>''')
svg.append(f'''<text x="814" y="365" font-size="14" fill="#536b73">{meta["test_site_days"]:,} held-out ATM-days</text></g></svg>''')
Path(sys.argv[2]).write_text("\n".join(svg) + "\n", encoding="utf-8")
