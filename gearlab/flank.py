"""The flank: what the teeth do at the contact, which the root stress never asked.

The root stress is a bending question - a cantilever with the load somewhere on it. A gear tooth also
fails at the surface: the two flanks roll and slide against each other under a line load, and the
contact stress that follows pits the surface out long before the root breaks. This module computes
that stress where the mesh actually puts it.

Two cylinders in line contact carry a peak pressure

    p_max = sqrt( F' E* / (pi R') )

with ``F'`` the load per unit face width, ``1/E* = (1 - nu1^2)/E1 + (1 - nu2^2)/E2`` and
``1/R' = 1/rho1 + 1/rho2``. For an involute pair the two radii of curvature at a contact point a
distance ``s`` from the pitch point along the line of action are ``rho = rb tan(phi_w) +- s``: the
same formula the root section's HPSTC radii come from, read the other way round.
"""
import math

from gearlab import train as T

#: steel, supplied: the contact stress depends on it through E* and not at all on any strength
E_MODULUS_PA = 206.0e9
POISSON = 0.30

#: the allowable contact stress for a gear steel, supplied rather than measured: ISO 6336's
#: sigma_Hlim for a through-hardened and a case-carburised gear, as a band, in the same spirit as the
#: bending band in the root section
CONTACT_BANDS_MPA = (("through-hardened alloy", 600.0, 900.0),
                     ("case-carburised", 1300.0, 1600.0))

#: the share of the load one pair carries while a second pair is also in contact. Equal sharing (0.5)
#: is the textbook assumption and it is an assumption: a real mesh splits by tooth stiffness, which
#: depends on the profile, the load and the running position. Supplied, and swept.
TWO_PAIR_SHARES = (0.5, 0.6, 0.75)


def effective_modulus_pa(e1: float = E_MODULUS_PA, nu1: float = POISSON,
                         e2: float = E_MODULUS_PA, nu2: float = POISSON) -> float:
    """``E*``, the pair's combined stiffness in the Hertz sense."""
    return 1.0 / ((1.0 - nu1 ** 2) / e1 + (1.0 - nu2 ** 2) / e2)


def path_limits(module_m: float, z1: int, z2: int, pressure_angle=T.PRESSURE_ANGLE,
                x1: float = 0.0, x2: float = 0.0) -> tuple:
    """Where the contact runs, as distances from the pinion's base tangent point along the line of
    action: ``(u_start, u_end, u_pitch)``, m.

    ``u`` is the pinion's radius of curvature, so it needs no further arithmetic: the contact point is
    at ``sqrt(rb1^2 + u^2)`` on the pinion and the wheel's radius of curvature there is
    ``a_w sin(phi_w) - u``. The start is capped at zero because a contact cannot run inside the
    pinion's base circle - the interference limit this package already reports, and the reason two of
    the three pinions are below it.
    """
    phi_w = T.operating_pressure_angle(pressure_angle, x1, x2, z1, z2)
    a_w = T.operating_centre_distance(module_m, z1, z2, pressure_angle, x1, x2)
    r1 = T.pitch_radius(module_m, z1)
    r2 = T.pitch_radius(module_m, z2)
    rb1 = r1 * math.cos(pressure_angle)
    rb2 = r2 * math.cos(pressure_angle)
    ra1 = r1 + module_m * (1.0 + x1)
    ra2 = r2 + module_m * (1.0 + x2)
    reach = a_w * math.sin(phi_w)                       # N1 to N2
    u_start = max(0.0, reach - math.sqrt(ra2 ** 2 - rb2 ** 2))
    u_end = min(reach, math.sqrt(ra1 ** 2 - rb1 ** 2))
    u_pitch = rb1 * math.tan(phi_w)
    if not u_start < u_pitch < u_end:
        raise ValueError("the pitch point is not inside the path of contact")
    return u_start, u_end, u_pitch


def curvature_radii_m(module_m: float, z1: int, z2: int, u_m: float,
                      pressure_angle=T.PRESSURE_ANGLE, x1: float = 0.0, x2: float = 0.0) -> tuple:
    """The two radii of curvature at a contact point ``u`` from the pinion's base tangent point.

    At the pitch point they reduce to ``r sin(phi)`` on each member, which is the closed form the
    check compares against.
    """
    phi_w = T.operating_pressure_angle(pressure_angle, x1, x2, z1, z2)
    a_w = T.operating_centre_distance(module_m, z1, z2, pressure_angle, x1, x2)
    reach = a_w * math.sin(phi_w)
    rho1 = u_m
    rho2 = reach - u_m
    if rho1 <= 0.0 or rho2 <= 0.0:
        raise ValueError("the contact point is at or past a base circle")
    return rho1, rho2


def contact_stress_pa(load_n: float, face_m: float, rho1_m: float, rho2_m: float,
                      e_star_pa: float = None) -> float:
    """The peak Hertz pressure of the line contact, Pa."""
    if load_n <= 0.0 or face_m <= 0.0:
        raise ValueError("a positive load over a positive face")
    e_star = effective_modulus_pa() if e_star_pa is None else e_star_pa
    inv_r = 1.0 / rho1_m + 1.0 / rho2_m
    return math.sqrt((load_n / face_m) * e_star * inv_r / math.pi)


def share_at(u_m: float, u_start: float, u_end: float, base_pitch_m: float,
             two_pair_share: float = 0.5) -> float:
    """The share of the tangential load the pair at ``u`` carries: the whole, or split with a neighbour.

    Pairs are one base pitch apart along the line of action. The pair at ``u`` is alone when the one
    ahead has left the path (``u + p_b > u_end``) and the one behind has not arrived
    (``u - p_b < u_start``); otherwise two pairs share.
    """
    alone = (u_m + base_pitch_m > u_end + 1e-12) and (u_m - base_pitch_m < u_start - 1e-12)
    return 1.0 if alone else two_pair_share


def flank_rows(module_m: float = 0.002, face_m: float = 0.010, load_n: float = 500.0,
               pressure_angle=T.PRESSURE_ANGLE, stages=T.REFERENCE,
               two_pair_share: float = 0.5) -> list:
    """The contact stress at five stations along the path, for every stage.

    ``start`` is where the contact begins, on the pinion's root side, and it is the station where the
    pinion's radius of curvature is smallest - zero when the contact begins at the base circle, which
    is what the interference limit means. The stress there is reported as unbounded rather than as a
    number, because a zero radius of curvature has no Hertz solution.
    """
    e_star = effective_modulus_pa()
    rows = []
    for pinion, wheel in stages:
        u_start, u_end, u_pitch = path_limits(module_m, pinion, wheel, pressure_angle)
        base_pitch = math.pi * module_m * math.cos(pressure_angle)
        if u_end - base_pitch >= u_start + base_pitch:
            raise ValueError("no single-pair contact at this geometry")
        #: the two ends are inside the stretches where two pairs share; the three middle stations are
        #: the single-pair stretch, where the pair carries everything. The LPSTC and HPSTC sit exactly
        #: on its boundaries, and by definition they are the points where the pair is alone there.
        stations = [("start, pinion root", u_start, two_pair_share),
                    ("LPSTC", u_end - base_pitch, 1.0),
                    ("pitch point", u_pitch, 1.0),
                    ("HPSTC", u_start + base_pitch, 1.0),
                    ("end, pinion tip", u_end, two_pair_share)]
        for name, u, share in stations:
            try:
                rho1, rho2 = curvature_radii_m(module_m, pinion, wheel, u, pressure_angle)
                sigma = contact_stress_pa(load_n * share, face_m, rho1, rho2, e_star)
                mpa = sigma / 1e6
                note = ""
            except ValueError:
                rho1, rho2, mpa = u, 0.0, float("inf")
                note = "no finite stress: the radius of curvature is zero here"
            rows.append({"stage": "%d:%d" % (pinion, wheel), "station": name,
                         "u_mm": 1000.0 * u, "s_mm": 1000.0 * (u - u_pitch),
                         "rho1_mm": 1000.0 * rho1, "rho2_mm": 1000.0 * rho2,
                         "share": share, "stress_mpa": mpa, "note": note})
    return rows


#: input speeds to put the sliding speed against, rev/min. A gearbox's duty is not in this file, so
#: the PV table is quoted at one speed and swept over four rather than pinned to one.
PV_SPEEDS_RPM = (100.0, 500.0, 1500.0, 3000.0)
PV_SPEED_RPM = 1500.0


def sliding_speed_m_s(z1: int, z2: int, s_m: float, speed_rpm: float) -> float:
    """The speed the two flanks slide at, ``(w1 + w2) |s|``, with ``s`` from the pitch point.

    The contact point rolls at the pitch point and slides everywhere else, and the sliding speed grows
    linearly with the distance from it - the same expression the efficiency section integrates, taken
    at one station instead of averaged over the path.
    """
    w1 = 2.0 * math.pi * speed_rpm / 60.0
    w2 = w1 * z1 / float(z2)
    return (w1 + w2) * abs(s_m)


def pv_rows(module_m: float = 0.002, face_m: float = 0.010, load_n: float = 500.0,
            speed_rpm: float = PV_SPEED_RPM, stages=T.REFERENCE) -> list:
    """The pressure times the sliding speed at the same five stations as the flank table.

    The Limits refuse a scuffing number because a criterion needs a friction coefficient and a
    thermal model this package does not carry, and that refusal stands. What the file can do without
    either is multiply the two quantities it already computes at the same station: the Hertz pressure
    from this module and the sliding speed from the efficiency section. PV is not a scuffing
    criterion - the threshold it would be compared against is exactly what is missing - but it says
    where on the path the surface is doing the most work per unit area, and that is a place, not a
    constant.

    The pitch point is the control: the two surfaces roll there, so the sliding speed is zero and so
    is PV, whatever the load.
    """
    rows = []
    for r in flank_rows(module_m, face_m, load_n, stages=stages):
        z1, z2 = (int(x) for x in r["stage"].split(":"))
        v = sliding_speed_m_s(z1, z2, r["s_mm"] / 1000.0, speed_rpm)
        finite = math.isfinite(r["stress_mpa"])
        rows.append({"stage": r["stage"], "station": r["station"], "s_mm": r["s_mm"],
                     "stress_mpa": r["stress_mpa"], "sliding_m_s": v,
                     "pv_mpa_m_s": r["stress_mpa"] * v if finite else float("inf"),
                     "speed_rpm": speed_rpm})
    return rows


def pv_speed_rows(module_m: float = 0.002, face_m: float = 0.010, load_n: float = 500.0,
                  speeds=PV_SPEEDS_RPM, stages=T.REFERENCE) -> list:
    """The worst finite PV and where it is, at each speed."""
    rows = []
    for speed in speeds:
        pv = pv_rows(module_m, face_m, load_n, speed_rpm=speed, stages=stages)
        finite = [r for r in pv if math.isfinite(r["pv_mpa_m_s"])]
        worst = max(finite, key=lambda r: r["pv_mpa_m_s"])
        pitch = [r for r in pv if r["station"] == "pitch point"][0]
        rows.append({"speed_rpm": speed, "worst_pv": worst["pv_mpa_m_s"],
                     "worst_stage": worst["stage"], "worst_station": worst["station"],
                     "worst_stress_mpa": worst["stress_mpa"],
                     "worst_sliding_m_s": worst["sliding_m_s"],
                     "pitch_pv": pitch["pv_mpa_m_s"]})
    return rows


def pv_markdown(rows, speed_rpm: float = PV_SPEED_RPM) -> str:
    out = ["| stage | station | s, mm | contact stress | sliding speed at %.0f rpm | PV |" % speed_rpm,
           "| --- | --- | ---: | ---: | ---: | ---: |"]
    for r in rows:
        stress = "unbounded" if r["stress_mpa"] == float("inf") else "%.0f MPa" % r["stress_mpa"]
        pv = "unbounded" if r["pv_mpa_m_s"] == float("inf") else "%.0f MPa m/s" % r["pv_mpa_m_s"]
        out.append("| %s | %s | %+.2f | %s | %.3f m/s | %s |" % (
            r["stage"], r["station"], r["s_mm"], stress, r["sliding_m_s"], pv))
    return chr(10).join(out)


def pv_speed_markdown(rows) -> str:
    out = ["| input speed | the worst finite PV | where it is | at the pitch point |",
           "| ---: | ---: | --- | ---: |"]
    for r in rows:
        out.append("| %.0f rpm | %.0f MPa m/s | stage %s, %s | %.0f MPa m/s |" % (
            r["speed_rpm"], r["worst_pv"], r["worst_stage"], r["worst_station"], r["pitch_pv"]))
    return chr(10).join(out)


def flank_markdown(rows) -> str:
    out = ["| stage | station | u, mm | s, mm | pinion radius | wheel radius | load share | contact stress |",
           "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        stress = "unbounded" if r["stress_mpa"] == float("inf") else "%.0f MPa" % r["stress_mpa"]
        out.append("| %s | %s | %.2f | %+.2f | %.2f mm | %.2f mm | %.2f | %s |" % (
            r["stage"], r["station"], r["u_mm"], r["s_mm"], r["rho1_mm"], r["rho2_mm"],
            r["share"], stress))
    return chr(10).join(out)


def worst_finite_mpa(rows, stage=None):
    """The largest finite contact stress in a table, and where it is."""
    best = None
    for r in rows:
        if stage is not None and r["stage"] != stage:
            continue
        if r["stress_mpa"] == float("inf"):
            continue
        if best is None or r["stress_mpa"] > best["stress_mpa"]:
            best = r
    return best


def flank_material_rows(bands=CONTACT_BANDS_MPA, rows=None) -> list:
    """What contact asks of the steel, read the same way the bending section reads it.

    The stress is computed, the allowable is supplied, and the safety factor is their ratio - so the
    table answers "which steel covers this contact" rather than "which steel is used".
    """
    rows = flank_rows() if rows is None else rows
    worst = worst_finite_mpa(rows)
    out = []
    for name, low, high in bands:
        out.append({"band": name, "low_mpa": low, "high_mpa": high,
                    "sf_low": low / worst["stress_mpa"], "sf_high": high / worst["stress_mpa"],
                    "worst_stage": worst["stage"], "worst_station": worst["station"],
                    "worst_mpa": worst["stress_mpa"]})
    return out


def flank_material_markdown(rows) -> str:
    out = ["| steel | allowable contact stress | safety factor at the worst finite stress |",
           "| --- | ---: | ---: |"]
    for r in rows:
        out.append("| %s | %.0f to %.0f MPa | %.2f to %.2f |" % (
            r["band"], r["low_mpa"], r["high_mpa"], r["sf_low"], r["sf_high"]))
    first = rows[0]
    out.append("")
    out.append("The worst finite stress is %.0f MPa at the %s of stage %s; the two stations where the "
               "contact starts at the base circle have no finite Hertz stress at all and are not in "
               "this ratio." % (first["worst_mpa"], first["worst_station"], first["worst_stage"]))
    return chr(10).join(out)


def share_sweep_rows(shares=TWO_PAIR_SHARES, module_m: float = 0.002, face_m: float = 0.010,
                     load_n: float = 500.0, pressure_angle=T.PRESSURE_ANGLE,
                     stage=(12, 36)) -> list:
    """What the two-pair share moves, and what it cannot.

    The single-pair stations carry the whole load whatever the share is, so they must not move: a row
    that did would mean the share had leaked into the wrong station. The two-pair stations scale as
    the square root of the share, which is the Hertz law, not a fit.
    """
    out = []
    for share in shares:
        rows = flank_rows(module_m, face_m, load_n, pressure_angle, (stage,), share)
        by = {r["station"]: r for r in rows}
        out.append({"share": share,
                    "lpstc_mpa": by["LPSTC"]["stress_mpa"],
                    "pitch_mpa": by["pitch point"]["stress_mpa"],
                    "start_mpa": by["start, pinion root"]["stress_mpa"],
                    "end_mpa": by["end, pinion tip"]["stress_mpa"]})
    return out


def share_sweep_markdown(rows) -> str:
    out = ["| two-pair share | start of contact | LPSTC | pitch point | end of contact |",
           "| ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        start = "unbounded" if r["start_mpa"] == float("inf") else "%.0f MPa" % r["start_mpa"]
        out.append("| %.2f | %s | %.0f MPa | %.0f MPa | %.0f MPa |" % (
            r["share"], start, r["lpstc_mpa"], r["pitch_mpa"], r["end_mpa"]))
    return chr(10).join(out)
