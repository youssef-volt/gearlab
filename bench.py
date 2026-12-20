"""Every number in the README, from the model in gearlab/, plus the page and the figure."""
import json
import math
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gearlab import train as T

ROOT = pathlib.Path(__file__).resolve().parent
RES = ROOT / "results"
FIG = ROOT / "figures"
DOCS = ROOT / "docs"

MODULE = 0.002


def ratio_rows():
    rows = []
    acc = 1.0
    for k, (z1, z2) in enumerate(T.REFERENCE):
        acc *= T.pair_ratio(z1, z2)
        rows.append({"stage": k + 1, "driver": z1, "driven": z2,
                     "ratio": T.pair_ratio(z1, z2), "cumulative": acc,
                     "centre_mm": 1000.0 * T.centre_distance(MODULE, z1, z2),
                     "contact": T.contact_ratio(MODULE, z1, z2)})
    return rows


def backlash_rows(backlash_rad=0.001):
    rows = []
    for k in range(len(T.REFERENCE)):
        only = [0.0] * len(T.REFERENCE)
        only[k] = backlash_rad
        downstream = 1.0
        for z1, z2 in T.REFERENCE[k + 1:]:
            downstream *= T.pair_ratio(z1, z2)
        rows.append({"stage": k + 1, "downstream": downstream,
                     "at_output_rad": backlash_rad * downstream,
                     "at_output_deg": math.degrees(backlash_rad * downstream),
                     "share_pct": 100.0 * (backlash_rad * downstream)
                     / T.backlash_at_output(T.REFERENCE, [backlash_rad] * len(T.REFERENCE))})
    total = T.backlash_at_output(T.REFERENCE, [backlash_rad] * len(T.REFERENCE))
    return {"rows": rows, "total_rad": total, "total_deg": math.degrees(total),
            "backlash_rad": backlash_rad}


def efficiency_rows(meshes=(0.99, 0.98, 0.95, 0.90)):
    rows = []
    for e in meshes:
        rows.append({"mesh": e, "three_stage": T.efficiency_train([e] * 3),
                     "loss_pct": 100.0 * (1.0 - T.efficiency_train([e] * 3)),
                     "stages_to_half": math.log(0.5) / math.log(e)})
    return rows


def transmission_rows(amplitude_rad=2e-4):
    rows = []
    for k in range(len(T.REFERENCE)):
        amps = [0.0] * len(T.REFERENCE)
        amps[k] = amplitude_rad
        # one full cycle of the *output* needs 1/ratio input revolutions: stage 3 turns once in 30
        # input turns, so a single input revolution would sample a twelfth of its error and read half
        # its amplitude
        peak = max(abs(T.transmission_error(T.REFERENCE, amps, [1] * 3, th))
                   for th in np.linspace(0.0, 2.0 * math.pi * 30.0, 4001))
        downstream = 1.0
        for z1, z2 in T.REFERENCE[k + 1:]:
            downstream *= T.pair_ratio(z1, z2)
        rows.append({"stage": k + 1, "amplitude_rad": amplitude_rad, "downstream": downstream,
                     "peak_at_output_deg": math.degrees(peak),
                     "closed_form_deg": math.degrees(amplitude_rad * downstream)})
    return rows


def md_ratio(rows):
    out = ["| stage | driver teeth | driven teeth | ratio | cumulative | centre distance | contact ratio |",
           "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        out.append("| %d | %d | %d | %.4f | %.5f | %.1f mm | %.3f |" % (
            r["stage"], r["driver"], r["driven"], r["ratio"], r["cumulative"],
            r["centre_mm"], r["contact"]))
    return "\n".join(out)


def md_backlash(rep):
    out = ["| backlash at this mesh | downstream ratio | at the output | share of the total |",
           "| ---: | ---: | ---: | ---: |"]
    for r in rep["rows"]:
        out.append("| stage %d | %.5f | %.4f deg | %.1f%% |" % (
            r["stage"], r["downstream"], r["at_output_deg"], r["share_pct"]))
    return "\n".join(out)


def md_efficiency(rows):
    out = ["| mesh efficiency | three stages | loss | meshes to half the torque |",
           "| ---: | ---: | ---: | ---: |"]
    for r in rows:
        out.append("| %.2f | %.2f%% | %.1f%% | %.1f |" % (
            r["mesh"], 100.0 * r["three_stage"], r["loss_pct"], r["stages_to_half"]))
    return "\n".join(out)


def md_transmission(rows):
    out = ["| error at this mesh | downstream ratio | peak at the output | closed form |",
           "| ---: | ---: | ---: | ---: |"]
    for r in rows:
        out.append("| stage %d | %.5f | %.4f deg | %.4f deg |" % (
            r["stage"], r["downstream"], r["peak_at_output_deg"], r["closed_form_deg"]))
    return "\n".join(out)


def figure():
    """Output error against the *output* shaft angle: the domain the chain makes readable.

    Plotted against the input angle, a first-stage error turns 30 times per output revolution and a
    last-stage one turns once, so the two cannot be compared on one axis. The x axis here is the
    output shaft, which is the shaft a designer cares about and the one every error in the chain
    arrives at.
    """
    FIG.mkdir(exist_ok=True)
    ratio = T.train_ratio(T.REFERENCE)
    phi = np.linspace(0.0, 2.0 * math.pi, 1441)
    theta_in = phi / ratio
    fig, ax = plt.subplots(figsize=(7.0, 3.6), dpi=150)
    amp = 2e-4
    total = np.zeros_like(phi)
    for k in range(len(T.REFERENCE)):
        amps = [0.0] * len(T.REFERENCE)
        amps[k] = amp
        y = np.array([math.degrees(T.transmission_error(T.REFERENCE, amps, [1] * 3, t))
                      for t in theta_in])
        ax.plot(np.degrees(phi), y, lw=1.2, label="error at stage %d" % (k + 1))
        total += y
    ax.plot(np.degrees(phi), total, lw=1.6, color="black", label="all three")
    ax.set_xlabel("output shaft angle, deg")
    ax.set_ylabel("output error, deg")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "transmission.png")
    plt.close(fig)


def page(ratio, back, eff, trans):
    DOCS.mkdir(exist_ok=True)
    css = ("body{font-family:system-ui,sans-serif;max-width:46rem;margin:2rem auto;padding:0 1rem;"
           "line-height:1.5;color:#16181d}h1{font-size:1.6rem}table{border-collapse:collapse;"
           "width:100%;font-size:.9rem;margin:1rem 0}th,td{border-bottom:1px solid #e3e5ea;"
           "padding:.35rem .5rem;text-align:right}th:first-child,td:first-child{text-align:left}"
           "img{max-width:100%}")
    html = ["<!doctype html><meta charset='utf-8'><title>GearLab</title><style>%s</style>" % css,
            "<h1>GearLab</h1>",
            "<p>A three-stage spur train, 30:1 overall, and the three things the ratio does not tell "
            "you: how much it loses, how much it wanders and how much it moves before it moves.</p>",
            "<h2>Ratio</h2>", md_to_html(md_ratio(ratio)),
            "<h2>Backlash</h2>",
            "<p>Lost motion at the output when every mesh has %.4f rad of backlash: <strong>%.4f "
            "deg</strong>.</p>" % (back["backlash_rad"], back["total_deg"]), md_to_html(md_backlash(back)),
            "<h2>Efficiency</h2>", md_to_html(md_efficiency(eff)),
            "<h2>Transmission error</h2>",
            "<img src='transmission.png' alt='output transmission error against input shaft angle'>",
            md_to_html(md_transmission(trans))]
    (DOCS / "index.html").write_text("\n".join(html))
    import shutil
    shutil.copyfile(FIG / "transmission.png", DOCS / "transmission.png")


def md_to_html(md):
    lines = [l for l in md.splitlines() if l.startswith("|")]
    head = [c.strip() for c in lines[0].strip("|").split("|")]
    rows = [[c.strip() for c in l.strip("|").split("|")] for l in lines[2:]]
    out = ["<table><thead><tr>" + "".join("<th>%s</th>" % h for h in head) + "</tr></thead><tbody>"]
    for r in rows:
        out.append("<tr>" + "".join("<td>%s</td>" % c for c in r) + "</tr>")
    out.append("</tbody></table>")
    return "".join(out)


def replace_block(name, text):
    path = ROOT / "README.md"
    if not path.exists():
        return
    src = path.read_text()
    start, end = "<!-- %s:start -->" % name, "<!-- %s:end -->" % name
    if start not in src or end not in src:
        return
    i = src.index(start) + len(start)
    j = src.index(end)
    path.write_text(src[:i] + "\n" + text.strip() + "\n" + src[j:])


def main():
    RES.mkdir(exist_ok=True)
    ratio = ratio_rows()
    back = backlash_rows()
    eff = efficiency_rows()
    trans = transmission_rows()
    figure()
    page(ratio, back, eff, trans)
    data = {"ratio": ratio, "backlash": back, "efficiency": eff, "transmission": trans,
            "module_m": MODULE}
    (RES / "train.json").write_text(json.dumps(data, indent=1))
    replace_block("ratio", md_ratio(ratio))
    replace_block("backlash", md_backlash(back))
    replace_block("efficiency", md_efficiency(eff))
    replace_block("transmission", md_transmission(trans))
    print(md_ratio(ratio)); print(); print(md_backlash(back)); print()
    print(md_efficiency(eff)); print(); print(md_transmission(trans))
    return data


if __name__ == "__main__":
    main()
