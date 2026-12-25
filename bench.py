"""Every number in the README, from the model in gearlab/, plus the page and the figure."""
import json
import math
import pathlib
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gearlab import flank as F
from gearlab import train as T

ROOT = pathlib.Path(__file__).resolve().parent
RES = ROOT / "results"
FIG = ROOT / "figures"
DOCS = ROOT / "docs"

MODULE = 0.002

#: Every README block this generator owns. A name listed here and missing from the README is a section
#: that writes nothing and passes; a block in the README that is not listed here is a table with no code
#: behind it, which is how two of them sat in this file unrefreshed. The checks run this list against
#: the README in both directions, and :func:`replace_block` refuses a name that is not in it.
BLOCKS = ("ratio", "undercut", "profile_shift", "root_bending", "root_stress", "load_share",
          "balanced_shift", "loaded_te", "backlash", "efficiency", "mesh_loss", "parasitic",
          "transmission", "harmonics", "series", "collision", "flank", "flank_material",
          "flank_share", "pv", "pv_speed")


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


def page(ratio, back, eff, trans, shift, mesh):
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
            "<h2>Two pinions are cut</h2>",
            "<p>The standard contact ratio assumes two full involute profiles. The 12-tooth and "
            "15-tooth pinions of this train are below the undercut-free minimum for their own meshes "
            "(15.0 and 15.4 teeth), so the wheel's addendum is capped by the interference limit and "
            "the first stage's contact ratio falls from 1.5564 to 1.4053.</p>",
            md_to_html(md_undercut(undercut_rows())),
            "<h2>A profile shift, which is how a 12-tooth pinion is made to work</h2>",
            "<p>The Limits said nothing here models a profile shift. A shift moves the reference line "
            "out, so the cutter's addendum measured from the pinion is <code>h_a* - x</code> and the "
            "undercut limit falls with it - the 12-tooth pinion needs <strong>x = %.3f</strong> to "
            "clear its root. It is not free: the pair has to be mounted further apart, the operating "
            "pressure angle rises and the contact ratio falls.</p>" % shift["shift_to_clear"],
            md_to_html(md_shift(shift)),
            "<h2>Backlash</h2>",
            "<p>Lost motion at the output when every mesh has %.4f rad of backlash: <strong>%.4f "
            "deg</strong>.</p>" % (back["backlash_rad"], back["total_deg"]), md_to_html(md_backlash(back)),
            "<h2>Efficiency</h2>", md_to_html(md_efficiency(eff)),
            "<h2>Where a mesh's efficiency comes from</h2>", md_to_html(T.mesh_loss_markdown(mesh)),
            "<h2>Transmission error</h2>",
            "<img src='transmission.png' alt='output transmission error against input shaft angle'>",
            md_to_html(md_transmission(trans)),
            "<h2>The error the load makes</h2>",
            "<p>A mesh has one pair of teeth in contact for part of its cycle and two for the rest, so "
            "its stiffness alternates and the load's own deflection does too. That is a transmission "
            "error of <code>F / (2k)</code> per mesh, proportional to the load and zero with the gear "
            "stopped - at 14 N/um per mm the three meshes put <strong>%.4f deg</strong> at the output, "
            "against the 0.0155 the assumed 2e-4 rad per mesh gives.</p>"
            % T.loaded_te_rows()[1]["output_deg"],
            md_to_html(T.loaded_te_markdown(T.loaded_te_rows())),
            "<h2>The absolute root stress</h2>",
            md_to_html(T.root_stress_markdown(T.root_stress_rows())),
            "<h2>The flank, which the root never asked about</h2>",
            "<p>A tooth also fails at the surface. The two flanks are a Hertz line contact, and the "
            "peak pressure is <code>sqrt(F' E* / (pi R'))</code> on the two radii of curvature. The "
            "12-tooth pinion's contact begins at its own base circle, where the radius is zero, so "
            "that station has no finite stress at all - the interference limit, read as a stress. "
            "The worst finite station is the LPSTC at <strong>%.0f MPa</strong>, above the "
            "through-hardened band's top, which is what sends this gear to the case.</p>"
            % F.worst_finite_mpa(F.flank_rows())["stress_mpa"],
            md_to_html(F.flank_markdown(F.flank_rows())),
            "<h2>What contact asks of the steel</h2>",
            md_to_html(F.flank_material_markdown(F.flank_material_rows())),
            "<h2>The share, swept</h2>",
            md_to_html(F.share_sweep_markdown(F.share_sweep_rows())),
            "<h2>The pressure times the sliding speed</h2>",
            "<p>The contact stress peaks at the LPSTC and the sliding speed is zero at the pitch "
            "point and grows towards the ends, so the product of the two is not the stress table "
            "read again: at 1500 rpm the worst finite PV is <strong>%.0f MPa m/s</strong> at %s, "
            "%s, against %.0f at that stage's LPSTC. PV is not a scuffing criterion - the "
            "threshold it would be judged against is what this package does not carry.</p>"
            % (F.pv_speed_rows()[2]["worst_pv"], F.pv_speed_rows()[2]["worst_stage"],
               F.pv_speed_rows()[2]["worst_station"],
               [r for r in F.pv_rows() if r["stage"] == F.pv_speed_rows()[2]["worst_stage"]
                and r["station"] == "LPSTC"][0]["pv_mpa_m_s"]),
            md_to_html(F.pv_markdown(F.pv_rows())),
            md_to_html(F.pv_speed_markdown(F.pv_speed_rows()))]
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


def readme_blocks():
    """The block names the README actually carries, so the list above can be checked both ways."""
    return sorted(set(re.findall(r"<!-- ([a-z_]+):start -->", (ROOT / "README.md").read_text())))


def replace_block(name, text):
    path = ROOT / "README.md"
    if not path.exists():
        return
    if name not in BLOCKS:
        raise KeyError("%r is not a block this generator owns" % name)
    src = path.read_text()
    start, end = "<!-- %s:start -->" % name, "<!-- %s:end -->" % name
    if start not in src or end not in src:
        raise KeyError("the README has no %r block to write" % name)
    i = src.index(start) + len(start)
    j = src.index(end)
    path.write_text(src[:i] + "\n" + text.strip() + "\n" + src[j:])


def undercut_rows():
    """Which pinions in the reference train are cut away, and what that does to the contact ratio.

    The Limits say the contact ratio is the standard spur formula, which assumes two full involute
    profiles. A pinion short enough to undercut has no full profile at its root, and the wheel's tip
    is what has to give: the interference limit caps its addendum, the path of contact shortens, and
    the standard formula becomes an upper bound on the pair.
    """
    rows = []
    for z_p, z_g in T.REFERENCE:
        z_min = T.min_teeth_without_undercut(gear_teeth=z_g, pinion_teeth=z_p)
        # the "addendum" columns are tip radii: the addendum itself is one module, and the number
        # that the interference limit caps is where the wheel's profile ends, which is its tip
        ra_std = T.pitch_radius(MODULE, z_g) + MODULE
        ra_max = T.interference_addendum_radius(MODULE, z_p, z_g)
        std = T.contact_ratio(MODULE, z_p, z_g)
        lim = T.contact_ratio_limited(MODULE, z_p, z_g)
        rows.append({"pinion": z_p, "gear": z_g, "ratio": T.pair_ratio(z_p, z_g),
                     "min_teeth": z_min, "undercut": z_p < z_min,
                     "addendum_mm": 1000.0 * ra_std, "addendum_max_mm": 1000.0 * ra_max,
                     "contact": std, "contact_limited": lim,
                     "loss_pct": 100.0 * (lim - std) / std})
    return rows


def md_undercut(rows):
    import textwrap
    out = ["| pinion | wheel | ratio | fewest teeth without interference | undercut by the rack limit | wheel tip radius | capped tip radius | contact ratio | once capped |",
           "| ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        out.append("| %d | %d | %.2f:1 | %.2f | %s | %.3f mm | %.3f mm | %.4f | %.4f |" % (
            r["pinion"], r["gear"], 1.0 / r["ratio"], r["min_teeth"],
            "yes" if r["undercut"] else "no", r["addendum_mm"], r["addendum_max_mm"],
            r["contact"], r["contact_limited"]))
    out.append("")
    worst = min(rows, key=lambda r: r["loss_pct"])
    out.append(textwrap.fill(
        "Two of the three pinions are below the interference minimum for their own mesh: the "
        "%d-tooth pinion needs %.1f teeth against a %d-tooth wheel and has %d, and the %d-tooth one "
        "needs %.1f against a %d-tooth wheel and has %d. The third is clear. This minimum is the mesh "
        "condition - where the wheel's tip runs past the point on the line of action where the "
        "pinion's involute ends - and it is not the same criterion as the 17.1 teeth that a standard "
        "rack-shaped cutter can generate without undercutting the root; that one does not depend on "
        "the wheel at all, and 17.1 is what it is at 20 degrees. Both say the same thing about these "
        "two pinions and neither is a substitute for the other. What the interference limit costs is "
        "in the last columns: it caps the wheel's tip radius below its standard value in the first two "
        "meshes, and the contact ratio computed on that capped tip falls from "
        "%.4f to %.4f - %.1f%% - in the first stage and from %.4f to %.4f in the second. That capped "
        "ratio is a result for this modelled geometry, not a measured effective contact ratio of a "
        "real undercut pinion: nothing here cuts a tooth or measures one." % (
            rows[0]["pinion"], rows[0]["min_teeth"], rows[0]["gear"], rows[0]["pinion"],
            rows[1]["pinion"], rows[1]["min_teeth"], rows[1]["gear"], rows[1]["pinion"],
            rows[0]["contact"], rows[0]["contact_limited"], abs(rows[0]["loss_pct"]),
            rows[1]["contact"], rows[1]["contact_limited"]), width=92))
    return "\n".join(out)


#: the pinion shift coefficients the profile-shift table walks
SHIFTS = (0.0, 0.1, 0.2, 0.3, 0.4)


def shift_rows(z_pinion=12, z_gear=36, shifts=SHIFTS):
    """What a profile shift does to the pinion it is meant to rescue.

    The Limits say the pinions are cut and nothing here models a profile shift, which is how a
    12-tooth pinion at 20 degrees is made to work. A shift moves the reference line out, so the
    cutter's addendum measured from the pinion is ``h_a* - x`` and the undercut limit falls with it;
    it also moves the pair apart, so the operating pressure angle rises and the contact ratio - which
    is measured on the base pitch and the new centre distance - falls. The table is both halves.
    """
    rows = []
    x_clear = T.shift_to_clear_undercut(z_pinion, z_gear)
    base = T.contact_ratio_shifted(MODULE, z_pinion, z_gear)
    for x in shifts:
        rows.append({
            "shift": x,
            "min_teeth": T.min_teeth_without_undercut(gear_teeth=z_gear, pinion_teeth=z_pinion,
                                                      profile_shift=x),
            "undercut": z_pinion < T.min_teeth_without_undercut(
                gear_teeth=z_gear, pinion_teeth=z_pinion, profile_shift=x),
            "contact": T.contact_ratio_shifted(MODULE, z_pinion, z_gear, x1=x),
            "contact_of_unshifted": base,
            "operating_angle_deg": math.degrees(
                T.operating_pressure_angle(T.PRESSURE_ANGLE, x, 0.0, z_pinion, z_gear)),
            "centre_mm": 1000.0 * T.operating_centre_distance(MODULE, z_pinion, z_gear, x1=x),
            "centre_standard_mm": 1000.0 * T.centre_distance(MODULE, z_pinion, z_gear),
        })
    return {"rows": rows, "pinion": z_pinion, "gear": z_gear, "shift_to_clear": x_clear}


def md_shift(rep):
    import textwrap
    rows = rep["rows"]
    out = ["| pinion shift x | fewest teeth without undercut | undercut | contact ratio | of the unshifted pair | operating pressure angle | centre distance |",
           "| ---: | ---: | :---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        out.append("| %.1f | %.2f | %s | %.4f | %.1f%% | %.2f deg | %.3f mm |" % (
            r["shift"], r["min_teeth"], "yes" if r["undercut"] else "no", r["contact"],
            100.0 * r["contact"] / r["contact_of_unshifted"], r["operating_angle_deg"],
            r["centre_mm"]))
    out.append("")
    out.append(textwrap.fill(
        "A %d-tooth pinion against a %d-tooth wheel needs a shift of %.3f to clear its undercut: that "
        "is where the fewest-teeth column crosses %d, and the table walks past it. The shift is not "
        "free. It takes the contact ratio from %.4f to %.4f at the boundary and to %.4f at x = 0.4, "
        "because the pair has to be mounted %.3f mm further apart, which puts the operating pressure "
        "angle at %.2f degrees instead of 20, and the path of contact is measured against the same "
        "base pitch over a longer line. So the shift trades a root that cannot be cut for a contact "
        "ratio that is smaller and a housing that is wider - which is the actual decision a designer "
        "of a 12-tooth pinion makes, and it is a decision this repository can now put numbers on "
        "rather than a footnote." % (
            rep["pinion"], rep["gear"], rep["shift_to_clear"], rep["pinion"],
            rows[0]["contact"], rows[2]["contact"], rows[-1]["contact"],
            rows[-1]["centre_mm"] - rows[-1]["centre_standard_mm"], rows[-1]["operating_angle_deg"]),
        width=92))
    return "\n".join(out)


def main():
    RES.mkdir(exist_ok=True)
    ratio = ratio_rows()
    back = backlash_rows()
    eff = efficiency_rows()
    trans = transmission_rows()
    figure()
    shift = shift_rows()
    mesh = T.mesh_loss_rows()
    page(ratio, back, eff, trans, shift, mesh)
    data = {"ratio": ratio, "backlash": back, "efficiency": eff, "transmission": trans,
            "module_m": MODULE, "mesh_loss": mesh}
    replace_block("ratio", md_ratio(ratio))
    replace_block("undercut", md_undercut(undercut_rows()))
    data["profile_shift"] = shift
    replace_block("profile_shift", md_shift(shift))
    roots = T.root_bending_rows()
    data["root_bending"] = roots
    replace_block("root_bending", T.root_bending_markdown(roots))
    stress = T.root_stress_rows()
    data["root_stress"] = stress
    replace_block("root_stress", T.root_stress_markdown(stress))
    share = T.load_share_rows()
    data["load_share"] = share
    replace_block("load_share", T.load_share_markdown(share))
    bal = T.balanced_shift_rows()
    replace_block("balanced_shift", T.balanced_shift_markdown(bal))
    replace_block("loaded_te", T.loaded_te_markdown(T.loaded_te_rows()))
    replace_block("backlash", md_backlash(back))
    replace_block("efficiency", md_efficiency(eff))
    replace_block("mesh_loss", T.mesh_loss_markdown(mesh))
    paras = T.parasitic_rows()
    data["parasitic"] = paras
    replace_block("parasitic", T.parasitic_markdown(paras))
    replace_block("transmission", md_transmission(trans))
    harm = harmonic_rows()
    data["harmonics"] = harm
    replace_block("harmonics", md_harmonics(harm))
    replace_block("series", T.series_spectrum_markdown(T.series_spectrum_rows(T.REFERENCE)))
    replace_block("collision", T.collision_phase_markdown(T.collision_phase_rows(T.REFERENCE)))
    flank = F.flank_rows()
    data["flank"] = flank
    replace_block("flank", F.flank_markdown(flank))
    flank_mat = F.flank_material_rows(rows=flank)
    data["flank_material"] = flank_mat
    replace_block("flank_material", F.flank_material_markdown(flank_mat))
    flank_share = F.share_sweep_rows()
    data["flank_share"] = flank_share
    replace_block("flank_share", F.share_sweep_markdown(flank_share))
    pv = F.pv_rows()
    data["pv"] = pv
    replace_block("pv", F.pv_markdown(pv))
    pv_speed = F.pv_speed_rows()
    data["pv_speed"] = pv_speed
    replace_block("pv_speed", F.pv_speed_markdown(pv_speed))
    # written last: every section the README quotes has to be in the file, and the profile-shift
    # table is computed after the block that used to be written here
    (RES / "train.json").write_text(json.dumps(data, indent=1))
    print(md_ratio(ratio)); print(); print(md_backlash(back)); print()
    print(md_efficiency(eff)); print(); print(T.mesh_loss_markdown(mesh)); print()
    print(md_transmission(trans))
    print(); print(md_harmonics(harm))
    return data


HARMONICS = (1, 2, 3)


def harmonic_rows(amplitude_rad=2e-4, harmonics=HARMONICS):
    """Where each mesh's error lands in the output spectrum, order by order.

    The Limits say one sinusoid per mesh is not what a measured gear does: a real error is the tooth
    mesh frequency plus its harmonics. What the chain does to a harmonic is not a matter of taste,
    though - it is the ratios. An error at order ``n`` on a mesh's own shaft is at order
    ``n * before / total`` at the output, where ``before`` is the reduction of the meshes in front of
    it and ``total`` is the train's, and its amplitude is multiplied by the reduction behind it. So
    three meshes put their errors at three different orders and the output is a comb, one tooth per
    mesh per harmonic, and this table is that comb.
    """
    stages = T.REFERENCE
    total = 1.0
    for z1, z2 in stages:
        total *= T.pair_ratio(z1, z2)
    rows = []
    for k in range(len(stages)):
        before = 1.0
        for z1, z2 in stages[:k]:
            before *= T.pair_ratio(z1, z2)
        downstream = 1.0
        for z1, z2 in stages[k + 1:]:
            downstream *= T.pair_ratio(z1, z2)
        for n in harmonics:
            amps = [0.0] * len(stages)
            amps[k] = amplitude_rad
            orders = [1] * len(stages)
            orders[k] = n
            peak = max(abs(T.transmission_error(stages, amps, orders, th))
                       for th in np.linspace(0.0, 2.0 * math.pi / total, 4001))
            rows.append({"stage": k + 1, "harmonic": n,
                         "output_order": n * before / total,
                         "peak_deg": math.degrees(peak),
                         "closed_form_deg": math.degrees(amplitude_rad * downstream)})
    return rows


def md_harmonics(rows):
    out = ["| mesh | harmonic | order at the output | peak at the output | closed form |",
           "| ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        out.append("| stage %d | %d | %.1f | %.4f deg | %.4f deg |" % (
            r["stage"], r["harmonic"], r["output_order"], r["peak_deg"], r["closed_form_deg"]))
    return "\n".join(out)


if __name__ == "__main__":
    main()
