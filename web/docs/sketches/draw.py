#!/usr/bin/env python3
"""
draw.py - draws the grey screen sketches of the web tool (web/docs/screens.md) as PNG files.

    python3 draw.py            # needs Google Chrome or Chromium; reads sample.json beside this file

The numbers in sample.json are real answers of optimiser/advise.py, used only to make the sketches realistic.
"""
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
S = json.loads((HERE / "sample.json").read_text(encoding="utf-8"))
CSS = """
*{box-sizing:border-box;margin:0}body{font:13px/1.4 Inter,Helvetica,Arial,sans-serif;color:#222;background:#fff;width:1280px}
.top{display:flex;gap:10px;align-items:center;padding:10px 18px;border-bottom:2px solid #444}.top b{font-size:16px;margin-right:auto}
.main{display:flex;align-items:stretch}.form{width:330px;padding:14px 16px;border-right:2px solid #444;background:#f4f4f4;flex:none}
.right{flex:1;padding:0 18px 18px}.tabs{display:flex;gap:4px;border-bottom:2px solid #444;padding-top:12px;margin-bottom:12px}
.tab{padding:7px 16px;border:1px solid #888;border-bottom:0;background:#e6e6e6}.tab.on{background:#fff;font-weight:700;border:2px solid #444;border-bottom:3px solid #fff;margin-bottom:-2px}
h3{font-size:13px;margin:12px 0 5px}h3:first-child{margin-top:0}.f{display:flex;justify-content:space-between;align-items:center;margin:4px 0;gap:8px}
.i{border:1px solid #777;background:#fff;padding:3px 7px;min-width:76px;text-align:right;white-space:nowrap}.i.w{flex:1;text-align:left;overflow:hidden;text-overflow:ellipsis}
.u{color:#555;font-size:11.5px}.btn{border:1.5px solid #444;padding:5px 12px;background:#fff;display:inline-block;white-space:nowrap}.btn.p{background:#444;color:#fff;font-weight:700;text-align:center;padding:9px;display:block;margin-top:14px}
.x{border:1.5px dashed #888;color:#555;background:#fff;padding:4px 10px;display:inline-block}.cards{display:flex;gap:10px}.right,.c{min-width:0}th.r{white-space:normal!important}.c{border:1px solid #888;padding:10px 12px;flex:1}.c.best{border:2.5px solid #333}
.big{font-size:21px;font-weight:700}.row{display:flex;gap:12px;margin-top:12px}table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #bbb;padding:4px 6px;text-align:left;vertical-align:top}th{background:#e9e9e9;font-size:12px}
.r{text-align:right}.msg{border-left:4px solid #666;background:#f1f1f1;padding:7px 10px;margin-top:8px}.seg{display:flex;border:1px solid #777}.seg span{flex:1;text-align:center;padding:4px;background:#fff}.seg .on{background:#555;color:#fff}
td.r,th.r{white-space:nowrap}.ok{border:1px solid #444;padding:1px 7px}"""


def n(x, d=0):
    return f"{x:,.{d}f}"


def page(name, form, tab, right, height):
    tabs = "".join(f'<div class="tab {"on" if t == tab else ""}">{t}</div>' for t in ("Suggestions", "My own design", "Prices and settings"))
    html = (f'<!doctype html><meta charset="utf-8"><style>{CSS}</style><div class="top"><div style="margin-right:auto"><b>CoolByDesign</b><div class="u">Passive design adviser for offices in Sri Lanka</div></div><span class="x">Open project</span>'
            f'<span class="x">Save project</span><span class="x">PDF report</span><span class="btn">Help</span></div>'
            f'<div class="main"><div class="form">{form}</div><div class="right"><div class="tabs">{tabs}</div>{right}</div></div>')
    chrome = shutil.which("google-chrome") or shutil.which("chromium") or "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    with tempfile.TemporaryDirectory() as t:
        src = Path(t) / "p.html"
        src.write_text(html, encoding="utf-8")
        subprocess.run([chrome, "--headless=new", "--no-sandbox", "--hide-scrollbars", "--force-device-scale-factor=1.5", f"--window-size=1280,{height}",
                        f"--screenshot={HERE / (name + '.png')}", src.as_uri()], check=True, capture_output=True)


def field(label, value, unit=""):
    return f'<div class="f"><span>{label} <span class="u">{unit}</span></span><span class="i">{value}</span></div>'


def pick(label, value, lock=""):
    return f'<div class="f"><span style="width:84px">{label}</span><span class="i w">{value} ▾</span>{lock}</div>'


PLAN = ('<svg width="298" height="96"><rect x="72" y="24" width="150" height="48" fill="#fff" stroke="#333" stroke-width="2"/><g font-size="12" text-anchor="middle" fill="#222">'
        '<text x="147" y="18">{0}</text><text x="248" y="52">{1}</text><text x="147" y="89">{2}</text><text x="45" y="52">{3}</text></g></svg>')


def form(mode, site, floors, direction, windows, tail, button="Get suggestions"):
    seg = "".join(f'<span class="{"on" if m == mode else ""}">{m}</span>' for m in ("New building", "Retrofit"))
    return (f'<h3>1. Site</h3><div class="f"><span class="i w">{site} ▾</span><span class="x">Add weather file</span></div>'
            f'<h3>2. Building</h3><div class="seg">{seg}</div>' + field("Floor area", "1,660", "m² per storey, 500–5,000") + field("Length ÷ width", "1.5", "1–4")
            + field("Storeys", floors, "1–5") + field("Storey height", "3.6", "m, 3.0–4.5") + PLAN.format("side A", "side B", "side C", "side D")
            + pick("Side A faces", direction) + '<h3>3. Windows <span class="u">share of each wall, 10–80 %</span></h3><div class="f">'
            + "".join(f'<span>{s} <span class="i" style="min-width:0">{windows}</span></span>' for s in "ABCD") + "</div>" + tail
            + '<div class="u" style="margin-top:8px">▸ More: air leakage, side fins (usual values used)</div>' + f'<div class="btn p">{button}</div>')


def overhangs(d):
    return ", ".join(f'{s} ({d["faces"][k]}) {d["overhang_depth_m"][k]:.2f} m' for s, k in zip("ABCD", "nesw"))


def why(w, total, before, base):
    top = max(abs(v) for v in w.values())
    rows = "".join(f'<tr><td style="width:118px">{k}</td><td><div style="background:#777;height:12px;width:{max(1, 100 * abs(v) / top):.0f}%"></div></td>'
                   f'<td class="r" style="width:54px">{"−" if v < -.05 else ""}{abs(v):.1f}</td></tr>' for k, v in sorted(w.items(), key=lambda z: z[1]))
    return (f'<div class="c"><b>Why it saves electricity</b><div class="u">kWh/m² a year, compared with the {base} ({before:.1f})</div><table>{rows}'
            f'<tr><td><b>Total</b></td><td></td><td class="r"><b>−{abs(total):.1f}</b></td></tr></table></div>')


def chart(a):
    P = [(d["construction_cost"], d["energy"]["electricity_kwh_m2"]) for d in a["trade_offs"]]
    marks = [(a["recommended"], "recommended")] + [(d, "") for d in a["near_equal"]]
    x0, x1, y0, y1 = min(p[0] for p in P), max(p[0] for p in P), min(p[1] for p in P), max(p[1] for p in P)
    X, Y = lambda v: 50 + 390 * (v - x0) / (x1 - x0), lambda v: 168 - 145 * (v - y0) / (y1 - y0)  # noqa: E731
    s = "".join(f'<circle cx="{X(x):.0f}" cy="{Y(y):.0f}" r="3" fill="#bbb"/>' for x, y in P)
    for d, t in marks:
        x, y = X(d["construction_cost"]), Y(d["energy"]["electricity_kwh_m2"])
        s += f'<circle cx="{x:.0f}" cy="{y:.0f}" r="6" fill="{"#222" if t else "#fff"}" stroke="#222" stroke-width="2"/><text x="{x + 9:.0f}" y="{y - 8:.0f}" font-size="12">{t}</text>'
    return ('<div class="c" style="flex:1.25"><b>All good trade-offs</b><div class="u">Each dot is a design. Click one to see it. ○ = equal choices</div>'
            f'<svg width="470" height="205">{s}<path d="M45 10V175H455" stroke="#444" fill="none"/><g font-size="11" fill="#333"><text x="42" y="{Y(y1) + 4:.0f}" text-anchor="end">{y1:.0f}</text>'
            f'<text x="42" y="{Y(y0) + 4:.0f}" text-anchor="end">{y0:.0f}</text><text x="50" y="188">{n(x0)}</text><text x="440" y="188" text-anchor="end">{n(x1)}</text>'
            '<text x="250" y="201" text-anchor="middle">cost to build, Rs/m²</text><text transform="translate(12 95) rotate(-90)" text-anchor="middle">kWh/m² a year</text></g></svg></div>')


def card(d, title, best=False, base="typical office", work="Cost to build*"):
    s, pay = d["savings"], d["savings"]["payback_years"]
    return (f'<div class="c {"best" if best else ""}"><b>{title}</b><div class="u" style="min-height:36px">{d["products"]["glass"]["name"]}</div>'
            f'<div><span class="big">{d["energy"]["electricity_kwh_m2"]:.1f}</span> kWh/m² a year</div>'
            f'<table><tr><td>Saving vs {base}</td><td class="r">about {s["vs_before_pct"]:.0f} %</td></tr><tr><td>{work}</td><td class="r">Rs {n(d["construction_cost"])}/m²</td></tr>'
            f'<tr><td>20-year cost</td><td class="r">Rs {n(d["money"]["life_cycle_cost"])}/m²</td></tr><tr><td>Pays back in</td><td class="r">{pay:.1f} years</td></tr></table>'
            '<div class="f" style="margin-top:7px"><span class="btn">Try changes</span><span class="x">Compare ☐</span></div></div>')


def products(d):
    names = {"wall": "Wall", "wall_paint": "Wall paint", "roof_insulation": "Roof insulation", "roof_finish": "Roof finish", "glass": "Glass"}
    rows = "".join(f'<tr><td style="width:125px">{names[k]}</td><td>{v["name"]}</td></tr>' for k, v in d["products"].items())
    c = d["code_check"]
    return (f'<div class="c"><b>Recommended design in detail</b><table>{rows}<tr><td>Overhangs</td><td>{overhangs(d)}</td></tr>'
            f'<tr><td>Building code</td><td><span class="ok">✓ obeys</span> heat through walls and windows (ETTV) {c["ettv"]:.0f}, limit 60</td></tr></table></div>')


a = S["new"]
r = a["recommended"]
locks = ('<h3>4. Already decided? <span class="u">optional</span></h3>' + pick("Wall", "let the tool choose") + pick("Glass", "let the tool choose")
         + '<div class="u">▸ paint, roof, overhangs</div>')
NEW = form("New building", "Colombo", "3", "let the tool choose", "40 %", locks)
page("1_suggestions", NEW, "Suggestions",
     '<div class="cards">' + card(r, "★ Recommended: lowest 20-year cost", True) + "".join(card(d, f'Equal choice (+{d["extra_life_cycle_pct"]:.1f} % over 20 years)') for d in a["near_equal"])
     + "</div><div class='row'>" + chart(a) + why(a["why"], sum(a["why"].values()), a["comparison"]["before"]["energy"]["electricity_kwh_m2"], "typical office")
     + "</div><div class='row'>" + products(r) + "</div><div class='msg'>Savings are estimates from a fast model. Differences below about 1 kWh/m² a year are ties. ▸ 3 more notes<br>* Per m² of floor; only walls, windows, roof and shading are counted. The 20-year cost adds the AC plant, electricity and repainting.</div>", 985)

o = S["own"]
d = o["recommended"]
p = d["products"]
left = ('<div class="c"><b>My design</b>' + pick("Wall", p["wall"]["name"]) + pick("Wall paint", p["wall_paint"]["name"]) + pick("Roof insul.", p["roof_insulation"]["name"])
        + pick("Roof finish", p["roof_finish"]["name"]) + pick("Glass", p["glass"]["name"]) + pick("Side A faces", "North (0°)")
        + '<div class="f"><span style="width:84px">Overhangs</span>' + "".join(f'<span>{s} <span class="i" style="min-width:0">1.0 m</span></span>' for s in "ABCD")
        + '</div><div class="u" style="margin-top:8px">The answer updates by itself after each change.</div></div>')
c, e, q = d["code_check"], d["energy"], o["pred"]
res = ('<div class="c" style="flex:1.1"><b>Result</b><table><tr><th></th><th class="r">My design</th><th class="r">Likely range</th><th class="r">Typical office</th><th class="r">Code minimum</th></tr>'
       f'<tr><td>Electricity, kWh/m² a year</td><td class="r"><b>{e["electricity_kwh_m2"]:.1f}</b></td><td class="r">± 1.0</td><td class="r">{o["comparison"]["before"]["energy"]["electricity_kwh_m2"]:.1f}</td><td class="r">{o["comparison"]["code_minimum"]["energy"]["electricity_kwh_m2"]:.1f}</td></tr>'
       f'<tr><td>Peak cooling, W/m²</td><td class="r"><b>{e["peak_cooling_w_m2"]:.0f}</b></td><td class="r">{q["peak_cooling_w_m2_lo"]:.0f}–{q["peak_cooling_w_m2_hi"]:.0f}</td><td class="r">{o["comparison"]["before"]["energy"]["peak_cooling_w_m2"]:.0f}</td><td class="r">{o["comparison"]["code_minimum"]["energy"]["peak_cooling_w_m2"]:.0f}</td></tr>'
       f'<tr><td>Cost to build, Rs/m²*</td><td class="r"><b>{n(d["construction_cost"])}</b></td><td></td><td class="r">{n(o["comparison"]["before"]["construction_cost"])}</td><td class="r">–</td></tr>'
       f'<tr><td>20-year cost, Rs/m²</td><td class="r"><b>{n(d["money"]["life_cycle_cost"])}</b></td><td></td><td class="r">{n(o["comparison"]["before"]["life_cycle_cost"])}</td><td class="r">–</td></tr></table>'
       '<div class="u" style="margin-top:6px">Likely range: the full simulation should fall inside it about 9 times out of 10.<br>* Per m² of floor; only walls, windows, roof and shading are counted.</div></div>')
code = ('<div class="c"><b>Building code check</b><table><tr><th>Rule</th><th class="r">Yours</th><th class="r">Limit</th><th></th></tr>'
        f'<tr><td>Heat through walls and windows (ETTV)</td><td class="r">{c["ettv"]:.0f}</td><td class="r">≤ 60</td><td>✓</td></tr><tr><td>Daylight through the glass (VT)</td><td class="r">{c["daylight_transmittance"]:.2f}</td><td class="r">≥ 0.30</td><td>✓</td></tr>'
        f'<tr><td>Roof insulation (U)</td><td class="r">{c["roof_u"]:.2f}</td><td class="r">≤ 1.30</td><td>✓</td></tr><tr><td>Roof colour, aged (absorptance)</td><td class="r">{c["roof_absorptance"]:.2f}</td><td class="r">≤ 0.45</td><td>✓</td></tr></table>'
        '<div class="u" style="margin-top:6px">A guide for early design, not an official approval.</div></div>')
page("2_my_own_design", NEW, "My own design", f'<div class="row" style="margin-top:0">{left}{res}</div><div class="row">{code}'
     + why(o["why"], sum(o["why"].values()), o["comparison"]["before"]["energy"]["electricity_kwh_m2"], "typical office") + "</div>", 760)

D = S["defaults"]
label = {"period_years": "Years counted", "real_discount_rate": "Real discount rate", "cop": "AC efficiency (COP)", "electricity.day_rs_kwh": "Electricity, day rate (Rs/kWh)",
         "electricity.demand_rs_kva_month": "Demand charge (Rs/kVA a month)", "maintenance.wall_repaint_interval_years": "Repaint walls every (years)", "ac_plant.cost_rs_per_kw_cooling": "AC plant (Rs per kW cooling)"}
money = "".join(f'<tr><td>{label[m["key"]]}</td><td class="r"><span class="i">{"5.5 %" if m["key"] == "real_discount_rate" else n(m["value"])}</span></td><td class="u">{m["date"]}</td></tr>' for m in D["money"] if m["key"] in label)
kind = {"locked": "official rate", "built_up": "sum of official rates", "published": "web price", "assumption": "own estimate"}
price = "".join(f'<tr><td>{x["name"]}</td><td class="r"><span class="i">{n(x["value"])}</span></td><td class="u">{kind[x["status"]]}, {x["date"]} ↗</td></tr>' for x in D["prices"] if x["key"].startswith(("walls.", "glass.")))
page("3_prices_and_settings", NEW, "Prices and settings",
     '<div class="f"><span>Your changes count only for you, until you close the page.</span><span class="btn">Back to the original values</span></div>'
     f'<div class="row"><div class="c" style="flex:.8"><b>Money settings</b><table>{money}</table><div class="u" style="margin-top:6px">▸ 4 more</div></div>'
     f'<div class="c" style="flex:1.2"><b>Product prices, Rs per m² of the product</b><table>{price}</table><div class="u" style="margin-top:6px">▸ paint, roof, window frame, overhangs, film</div></div></div>'
     '<div class="msg">Product properties and building code limits are shown but cannot be changed.</div>', 800)

k = S["retro"]
old = ('<h3>4. What is there now?</h3>' + pick("Wall", "200 mm hollow cement block") + pick("Glass", "type my own values")
       + '<div class="f u"><span>U <span class="i" style="min-width:0">5.7</span></span><span>SHGC <span class="i" style="min-width:0">0.70</span></span><span>VT <span class="i" style="min-width:0">0.75</span></span></div>'
       + pick("Roof", "not sure: use typical") + '<div class="u">▸ paint, roof finish, overhangs</div><h3>5. Already decided? <span class="u">optional</span></h3><div class="u">▸ keep or fix an item</div>')
page("4_retrofit", form("Retrofit", "Kandy", "4", "East (90°)", "40 %", old), "Suggestions",
     '<div class="cards">' + card(k["recommended"], "★ Recommended: lowest 20-year cost", True, "existing office", "Cost of the work*") + '<div style="flex:2" class="u">No other glass comes within 1 % of this 20-year cost, so there is no equal choice here.</div>'
     + "</div><div class='row'>" + chart(k) + why({g: v for g, v in k["why"].items() if g != "Wall"}, sum(k["why"].values()), k["comparison"]["before"]["energy"]["electricity_kwh_m2"], "existing office")
     + "</div><div class='row'>" + products(k["recommended"]) + "</div><div class='msg'>Not described, so taken from a typical Sri Lankan office: wall paint, roof insulation, roof finish.<br>* Per m² of floor; only the new or replaced parts are counted. The 20-year cost adds electricity and repainting.</div>", 930)

box = lambda t, b: f'<div class="c" style="flex:none;margin-bottom:12px"><b>{t}</b>{b}</div>'  # noqa: E731
page("5_messages", NEW, "Suggestions",
     box("While searching", '<div style="border:1px solid #777;height:14px;margin:9px 0"><div style="background:repeating-linear-gradient(45deg,#888 0 8px,#bbb 8px 16px);height:12px;width:45%"></div></div>Trying 20,000 designs. This usually takes less than 10 seconds. <span class="btn">Cancel</span>')
     + box("The form was changed after the answer", '<div class="msg">These results are for the old values. <span class="btn">Get new suggestions</span></div><div class="u">The old results stay visible, in pale grey.</div>')
     + box("A value is not allowed", '<div class="f" style="justify-content:flex-start"><span>Storeys</span><span class="i" style="border:2.5px solid #222">7</span><span>⚠ Must be a whole number from 1 to 5.</span></div>')
     + box("No design obeys the building code", f'<div class="msg">{S["none"]["message"]}</div><div style="margin-top:8px"><span class="btn">Unlock the glass and try again</span> <span class="btn">Set windows to 40 % and try again</span></div>')
     + box("The server is busy", '<div class="msg">Other people are searching now. Your inputs are kept. <span class="btn">Try again</span></div>'), 800)
