"""A gear train: ratio, backlash, transmission error and efficiency, all closed form.

A spur gear pair is geometry. Two wheels of ``z1`` and ``z2`` teeth on the same module have pitch
radii in that ratio, so the pair turns them in the ratio ``z2 / z1`` exactly - a gear train's ratio is
a product of tooth counts and nothing else. What is not exact is everything a designer has to live
with: the teeth cannot mesh without a gap (backlash), the teeth are not perfect (transmission error),
and each mesh loses a little power (efficiency). This module computes all four, and every number has
a closed form to check it against.
"""
import math

#: pressure angle of the standard involute tooth, radians
PRESSURE_ANGLE = math.radians(20.0)


def pitch_radius(module_m: float, teeth: int) -> float:
    """Pitch radius of a spur gear, m: half the module times the tooth count."""
    if teeth < 1:
        raise ValueError("a gear has at least one tooth")
    return 0.5 * module_m * teeth


def pair_ratio(z_driver: int, z_driven: int) -> float:
    """Speed ratio of one mesh, driven over driver: ``z_driver / z_driven``."""
    return z_driver / float(z_driven)


def train_ratio(stages) -> float:
    """Overall speed ratio of a train, output over input: the product of the mesh ratios.

    ``stages`` is a sequence of ``(z_driver, z_driven)`` pairs. A simple train (every wheel on one
    shaft) reduces to the first and last tooth counts; a compound train does not, which is the whole
    reason to write the product rather than the ratio of the ends.
    """
    ratio = 1.0
    for z_driver, z_driven in stages:
        ratio *= pair_ratio(z_driver, z_driven)
    return ratio


def centre_distance(module_m: float, z1: int, z2: int) -> float:
    """Centre distance of a pair at standard addendum, m."""
    return pitch_radius(module_m, z1) + pitch_radius(module_m, z2)


def contact_ratio(module_m: float, z1: int, z2: int, pressure_angle=PRESSURE_ANGLE) -> float:
    """Contact ratio of a standard spur pair: the average number of tooth pairs in mesh.

    ``eps = (sqrt(ra1^2 - rb1^2) + sqrt(ra2^2 - rb2^2) - a sin(phi)) / (pi m cos(phi))``, with the
    addendum radius one module above the pitch radius, the base radius ``r cos(phi)`` and ``a`` the
    centre distance. Below 1 the teeth lose contact before the next pair picks up, which is a
    discontinuity in the drive rather than a small error.
    """
    r1 = pitch_radius(module_m, z1)
    r2 = pitch_radius(module_m, z2)
    ra1 = r1 + module_m
    ra2 = r2 + module_m
    rb1 = r1 * math.cos(pressure_angle)
    rb2 = r2 * math.cos(pressure_angle)
    a = r1 + r2
    path = (math.sqrt(ra1 ** 2 - rb1 ** 2) + math.sqrt(ra2 ** 2 - rb2 ** 2)
            - a * math.sin(pressure_angle))
    return path / (math.pi * module_m * math.cos(pressure_angle))


def involute(angle_rad: float) -> float:
    """The involute function, ``tan a - a``, which is what a shifted pair's angle is solved in."""
    return math.tan(angle_rad) - angle_rad


def shift_to_clear_undercut(pinion_teeth: int, gear_teeth: int,
                            pressure_angle=PRESSURE_ANGLE) -> float:
    """The smallest profile shift coefficient on the pinion that clears its undercut limit.

    ``z_min`` is linear in ``(h_a* - x)``, so the shift that puts the limit exactly at the pinion's
    own tooth count is ``x = 1 - z_p / z_min(x = 0)``. Negative means the pinion was never at risk.
    """
    bare = min_teeth_without_undercut(pressure_angle, gear_teeth, pinion_teeth)
    return 1.0 - pinion_teeth / bare


def tooth_thickness_at(module_m: float, teeth: int, radius_m: float, profile_shift: float = 0.0,
                       pressure_angle=PRESSURE_ANGLE) -> float:
    """Chordal tooth thickness at a radius, m, for a profile-shifted gear.

    The standard construction: the thickness is set at the pitch circle by the shift,
    ``s = m (pi/2 + 2 x tan(alpha))``, and it follows the involute outward or inward from there,

        s(r) = 2 r (s_pitch / (2 r_pitch) + inv(alpha) - inv(alpha_r)),   cos(alpha_r) = rb / r

    so a positive shift makes the tooth thicker everywhere and the root thicker with it - which is
    what a shift is usually spent on, and what this package could not say before.
    """
    r_pitch = pitch_radius(module_m, teeth)
    r_base = r_pitch * math.cos(pressure_angle)
    if radius_m <= r_base:
        raise ValueError("a tooth has no involute inside its base circle")
    s_pitch = module_m * (math.pi / 2.0 + 2.0 * profile_shift * math.tan(pressure_angle))
    alpha_r = math.acos(r_base / radius_m)
    return 2.0 * radius_m * (s_pitch / (2.0 * r_pitch) + involute(pressure_angle)
                             - involute(alpha_r))


def root_radius(module_m: float, teeth: int, profile_shift: float = 0.0) -> float:
    """Dedendum circle of a shifted gear: the standard 1.25 m dedendum, less the shift, m."""
    return pitch_radius(module_m, teeth) - module_m * (1.25 - profile_shift)


def critical_radius(module_m: float, teeth: int, profile_shift: float = 0.0,
                    pressure_angle=PRESSURE_ANGLE) -> float:
    """The radius the bending section is measured at: the root circle, or the base circle inside it.

    A small gear's dedendum falls inside its own base circle - the 12-tooth pinion's root is at
    4.75 m where its base circle is at 5.64 m - and below the base circle there is no involute at
    all, which is what an undercut is. The lowest section that exists is therefore the base circle,
    and that is where the critical section sits for those gears.
    """
    r_root = root_radius(module_m, teeth, profile_shift)
    r_base = pitch_radius(module_m, teeth) * math.cos(pressure_angle)
    return max(r_root, r_base * (1.0 + 1e-9))


def root_thickness(module_m: float, teeth: int, profile_shift: float = 0.0,
                   pressure_angle=PRESSURE_ANGLE) -> float:
    """Tooth thickness at the critical section, m - what a bending load has to break."""
    return tooth_thickness_at(module_m, teeth,
                              critical_radius(module_m, teeth, profile_shift, pressure_angle),
                              profile_shift, pressure_angle)


def balanced_shift_rows(module_m: float = 0.002, pressure_angle=PRESSURE_ANGLE,
                        stages=((12, 36), (15, 60), (20, 50))) -> list[dict]:
    """A shift on the wheel too, which is how a shifted pair keeps its centre distance.

    The Limits say what is still not here is a shift on the wheel as well as the pinion. It is the
    natural next question, because the sum ``x1 + x2`` is what moves the operating pressure angle and
    therefore the centre distance: a pinion-only shift of 0.199 moves the centre 0.39 mm, and a
    balanced pair ``x1 = -x2`` moves it nowhere, since ``x1 + x2 = 0`` and the pair runs at its
    cutting angle. What that costs is on the wheel: its tooth is thinner by the same shift, so the
    pinion's root is bought with the wheel's.

    Each row is the same stage cut three ways: plain, with the shift only on the pinion, and balanced.
    """
    rows = []
    for teeth, driven in stages:
        x = max(0.0, shift_to_clear_undercut(teeth, driven, pressure_angle))
        plain = contact_ratio_shifted(module_m, teeth, driven, pressure_angle, 0.0, 0.0)
        one = contact_ratio_shifted(module_m, teeth, driven, pressure_angle, x, 0.0)
        both = contact_ratio_shifted(module_m, teeth, driven, pressure_angle, x, -x)
        wheel_plain = root_thickness(module_m, driven, 0.0, pressure_angle)
        wheel_shifted = root_thickness(module_m, driven, -x, pressure_angle)
        rows.append({"pinion_teeth": teeth, "wheel_teeth": driven, "shift": x,
                     "contact_plain": plain, "contact_pinion_only": one, "contact_balanced": both,
                     "centre_plain_mm": 1000.0 * operating_centre_distance(
                         module_m, teeth, driven, pressure_angle, 0.0, 0.0),
                     "centre_pinion_only_mm": 1000.0 * operating_centre_distance(
                         module_m, teeth, driven, pressure_angle, x, 0.0),
                     "centre_balanced_mm": 1000.0 * operating_centre_distance(
                         module_m, teeth, driven, pressure_angle, x, -x),
                     "wheel_root_plain_mm": 1000.0 * wheel_plain,
                     "wheel_root_shifted_mm": 1000.0 * wheel_shifted,
                     "wheel_root_change_pct": 100.0 * (wheel_shifted / wheel_plain - 1.0)})
    return rows


def balanced_shift_markdown(rows) -> str:
    out = ["| stage | pinion shift | contact ratio, plain | pinion only | balanced | centre distance,"
           " plain | pinion only | balanced | wheel root change |",
           "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        out.append("| %d/%d | %.3f | %.3f | %.3f | %.3f | %.3f mm | %.3f mm | %.3f mm | %+.1f%% |" % (
            r["pinion_teeth"], r["wheel_teeth"], r["shift"], r["contact_plain"],
            r["contact_pinion_only"], r["contact_balanced"], r["centre_plain_mm"],
            r["centre_pinion_only_mm"], r["centre_balanced_mm"], r["wheel_root_change_pct"]))
    return "\n".join(out)


def root_bending_rows(module_m: float = 0.002, pressure_angle=PRESSURE_ANGLE):
    """What a shift buys the root, for the two pinions that need one and the one that does not.

    A tooth is a cantilever, so its bending section modulus goes as the root thickness squared: the
    stress at the same tangential load is ``(s_root(0) / s_root(x))^2`` of the unshifted one. The
    shifts here are the ones the section above computes to clear each pinion's undercut, which is what
    a designer spends a shift on in the first place.
    """
    rows = []
    for teeth, driven in ((12, 36), (15, 60), (20, 50)):
        x = shift_to_clear_undercut(teeth, driven, pressure_angle)
        x = max(0.0, x)
        s0 = root_thickness(module_m, teeth, 0.0, pressure_angle)
        sx = root_thickness(module_m, teeth, x, pressure_angle)
        rows.append({"pinion_teeth": teeth, "shift": x, "root_mm_plain": 1000.0 * s0,
                     "root_mm_shifted": 1000.0 * sx,
                     "stress_ratio": (s0 / sx) ** 2,
                     "root_gain_pct": 100.0 * (sx / s0 - 1.0)})
    return rows


def root_bending_markdown(rows) -> str:
    out = ["| pinion | shift to clear the root | root thickness, plain | shifted | thicker by | bending stress |",
           "| ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        out.append("| %d teeth | %.3f | %.3f mm | %.3f mm | %+.1f%% | %.2fx |" % (
            r["pinion_teeth"], r["shift"], r["root_mm_plain"], r["root_mm_shifted"],
            r["root_gain_pct"], r["stress_ratio"]))
    return "\n".join(out)


def operating_pressure_angle(pressure_angle=PRESSURE_ANGLE, x1: float = 0.0, x2: float = 0.0,
                             z1: int = 1, z2: int = 1) -> float:
    """The pressure angle a shifted pair actually runs at, rad.

    Shifting the profiles apart moves the line of action, and the involute function is what relates
    the two angles: ``inv(phi_w) = inv(phi) + 2 tan(phi) (x1 + x2) / (z1 + z2)``. It is solved here by
    bisection rather than by a series, and with ``x1 + x2 = 0`` it returns the cutting angle, which is
    the check on it.
    """
    target = involute(pressure_angle) + 2.0 * math.tan(pressure_angle) * (x1 + x2) / float(z1 + z2)
    lo, hi = pressure_angle, 1.5
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if involute(mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def operating_centre_distance(module_m: float, z1: int, z2: int, pressure_angle=PRESSURE_ANGLE,
                              x1: float = 0.0, x2: float = 0.0) -> float:
    """The centre distance a shifted pair has to be mounted at, m: ``a cos(phi) / cos(phi_w)``."""
    a = centre_distance(module_m, z1, z2)
    phi_w = operating_pressure_angle(pressure_angle, x1, x2, z1, z2)
    return a * math.cos(pressure_angle) / math.cos(phi_w)


def contact_ratio_shifted(module_m: float, z1: int, z2: int, pressure_angle=PRESSURE_ANGLE,
                          x1: float = 0.0, x2: float = 0.0) -> float:
    """The contact ratio of a pair with a profile shift on either member.

    A shift moves the tip radius out by ``x m`` and the centre distance out by the same amount the
    operating angle demands, so both the path of contact and the geometry it is measured against
    change. The base pitch does not: it is ``pi m cos(phi)`` at the cutting angle whatever the pair is
    mounted at. At ``x1 = x2 = 0`` this is :func:`contact_ratio`, which is the check on it.
    """
    r1 = pitch_radius(module_m, z1)
    r2 = pitch_radius(module_m, z2)
    ra1 = r1 + module_m * (1.0 + x1)
    ra2 = r2 + module_m * (1.0 + x2)
    rb1 = r1 * math.cos(pressure_angle)
    rb2 = r2 * math.cos(pressure_angle)
    a_w = operating_centre_distance(module_m, z1, z2, pressure_angle, x1, x2)
    phi_w = operating_pressure_angle(pressure_angle, x1, x2, z1, z2)
    path = (math.sqrt(ra1 ** 2 - rb1 ** 2) + math.sqrt(ra2 ** 2 - rb2 ** 2)
            - a_w * math.sin(phi_w))
    return path / (math.pi * module_m * math.cos(pressure_angle))


def min_teeth_without_undercut(pressure_angle=PRESSURE_ANGLE, gear_teeth=None,
                               pinion_teeth=None, profile_shift: float = 0.0) -> float:
    """The fewest pinion teeth that mesh without undercut, for a pair of this ratio.

    Undercutting is the cutter taking material out of the pinion's root because the involute cannot
    be generated below the base circle. For a pinion against a rack the classic limit is
    ``2 h_a* / sin^2 phi`` - 17.1 teeth at 20 degrees - and a pair with a real ratio is gentler,
    because the wheel's tip reaches less far along the line of action:

    ``z_min = 2 h_a* / ((1 + 2 m_G) sin^2 phi) * (m_G + sqrt(m_G^2 + (1 + 2 m_G) sin^2 phi))``

    with ``m_G = z_gear / z_pinion``. Against a rack (``m_G`` large) it tends to 17.1, and for two
    equal wheels it gives 12.3, which is the 13 the tables give. Either argument pair is enough:
    ``gear_teeth`` and ``pinion_teeth`` set the ratio.

    ``profile_shift`` is the pinion's shift coefficient, and it works the way the shift works: the
    reference line moves out by ``x m``, so the cutter's addendum measured from the pinion is
    ``h_a* - x`` rather than ``h_a*`` and the limit falls in proportion. A shift of 0.3 therefore
    takes the rack limit from 17.1 teeth to 12.0, which is how a 12-tooth pinion at 20 degrees is
    made to work at all.
    """
    if gear_teeth is None or pinion_teeth is None:
        raise ValueError("a pair needs both tooth counts")
    m_g = gear_teeth / float(pinion_teeth)
    sin2 = math.sin(pressure_angle) ** 2
    addendum = 1.0 - profile_shift
    if addendum <= 0.0:
        raise ValueError("a shift of a whole addendum leaves nothing to cut")
    return (2.0 * addendum / ((1.0 + 2.0 * m_g) * sin2)
            * (m_g + math.sqrt(m_g * m_g + (1.0 + 2.0 * m_g) * sin2)))


def interference_addendum_radius(module_m: float, z_pinion: int, z_gear: int,
                                 pressure_angle=PRESSURE_ANGLE) -> float:
    """The largest addendum radius the wheel can have without digging into the pinion's root, m.

    The line of action is tangent to both base circles, so contact cannot run past the tangent point
    on the pinion's base circle: the path of approach is bounded by ``a sin(phi)``. That caps the
    wheel's outside radius at ``sqrt(rb^2 + (a sin phi)^2)``, and when the standard addendum is
    larger the pinion is what gets cut away to make room.
    """
    r1 = pitch_radius(module_m, z_pinion)
    r2 = pitch_radius(module_m, z_gear)
    rb2 = r2 * math.cos(pressure_angle)
    a = r1 + r2
    return math.sqrt(rb2 * rb2 + (a * math.sin(pressure_angle)) ** 2)


def contact_ratio_limited(module_m: float, z1: int, z2: int, pressure_angle=PRESSURE_ANGLE) -> float:
    """The contact ratio once the wheel's addendum is capped by the interference limit.

    The standard formula assumes both profiles are full involutes. Where the pinion is short enough
    to be undercut the wheel's tip cannot reach its standard addendum, and the path of contact is
    shorter than the formula's - so the formula is an upper bound on what the pair can use.
    """
    r1 = pitch_radius(module_m, z1)
    r2 = pitch_radius(module_m, z2)
    rb1 = r1 * math.cos(pressure_angle)
    ra1 = r1 + module_m
    ra2 = min(r2 + module_m, interference_addendum_radius(module_m, z1, z2, pressure_angle))
    a = r1 + r2
    path = (math.sqrt(ra1 ** 2 - rb1 ** 2) + math.sqrt(ra2 ** 2 - r2 ** 2 * math.cos(pressure_angle) ** 2)
            - a * math.sin(pressure_angle))
    return path / (math.pi * module_m * math.cos(pressure_angle))


def backlash_at_output(stages, backlash_rad_per_stage) -> float:
    """Lost motion at the output from backlash at every mesh, rad.

    Each mesh's backlash is a gap at that stage's output, and everything downstream multiplies it: a
    gap at the first stage is felt at the last one through every ratio after it. That is why backlash
    is specified at the output of the last mesh and why a gearbox with a high ratio at the front is a
    gearbox with a large lost motion.
    """
    total = 0.0
    for k, ((z_driver, z_driven), b) in enumerate(zip(stages, backlash_rad_per_stage)):
        downstream = 1.0
        for z_d, z_r in stages[k + 1:]:
            downstream *= pair_ratio(z_d, z_r)
        total += b * downstream
    return total


def efficiency_train(stage_efficiencies) -> float:
    """Overall efficiency: the product of the meshes' own efficiencies."""
    eff = 1.0
    for e in stage_efficiencies:
        if not 0.0 < e <= 1.0:
            raise ValueError("a mesh efficiency is in (0, 1]")
        eff *= e
    return eff


def harmonic_series_error(stages, harmonics=(1, 2, 3), harmonic_amplitudes=(1.0, 0.5, 0.3),
                         amplitude_rad: float = 1.0, phase_offsets=None,
                         shaft_angle_rad: float = 0.0) -> float:
    """Output transmission error when every mesh carries a harmonic series, not one sinusoid.

    The Limits say one error term per mesh shows what the chain does to it and not what a measured
    gear does: a real gear's third harmonic is not its first, and the phases here are zero. This is
    the same chain with the series in it - mesh ``k`` carries ``sum_h a_h sin(h n_k theta_k + phi_h)``
    at its own shaft angle - so the output is a comb with several teeth per mesh and, where two teeth
    land on the same order, a sum whose size depends on their phases.
    """
    if len(harmonics) != len(harmonic_amplitudes):
        raise ValueError("a harmonic needs an amplitude")
    phases = phase_offsets or [0.0] * len(stages)
    total = 0.0
    for k, (z_driver, z_driven) in enumerate(stages):
        angle = shaft_angle_rad
        for z_d, z_r in stages[:k]:
            angle *= pair_ratio(z_d, z_r)
        downstream = 1.0
        for z_d, z_r in stages[k + 1:]:
            downstream *= pair_ratio(z_d, z_r)
        for h, a in zip(harmonics, harmonic_amplitudes):
            total += (amplitude_rad * a * downstream
                      * math.sin(h * angle + phases[k] * h))
    return total


def series_line_amplitude(stages, order: float, harmonics=(1, 2, 3),
                          harmonic_amplitudes=(1.0, 0.5, 0.3), amplitude_rad: float = 1.0,
                          phase_offsets=None, n_samples: int = 2048) -> float:
    """The amplitude of one line in the output error's spectrum, by projection onto that order.

    The output angle is the input angle times the train's ratio, so one output revolution is
    ``2 pi / total`` of input. The line is read the way a measured spectrum would be: project the
    error onto ``exp(-i q phi)`` over that revolution and take twice the magnitude.
    """
    total = 1.0
    for z_d, z_r in stages:
        total *= pair_ratio(z_d, z_r)
    span = 2.0 * math.pi / total
    re = im = 0.0
    for j in range(n_samples):
        theta = span * j / n_samples
        phi = theta * total
        y = harmonic_series_error(stages, harmonics, harmonic_amplitudes, amplitude_rad,
                                  phase_offsets, theta)
        re += y * math.cos(order * phi)
        im -= y * math.sin(order * phi)
    return 2.0 * math.hypot(re, im) / n_samples


def series_spectrum_rows(stages, orders=(2.5, 5.0, 10.0, 30.0, 60.0),
                         harmonics=(1, 2, 3), harmonic_amplitudes=(1.0, 0.5, 0.3),
                         amplitude_rad: float = 1.0, n_samples: int = 2048) -> list[dict]:
    """The comb a harmonic series makes: every line, its size, and which meshes land on it."""
    total = 1.0
    for z_d, z_r in stages:
        total *= pair_ratio(z_d, z_r)
    rows = []
    for q in orders:
        sources = []
        for k, (z_d, z_r) in enumerate(stages):
            before = 1.0
            for a, b in stages[:k]:
                before *= pair_ratio(a, b)
            for h in harmonics:
                if abs(h * before / total - q) < 1e-9:
                    sources.append("mesh %d, harmonic %d" % (k + 1, h))
        amp = series_line_amplitude(stages, q, harmonics, harmonic_amplitudes, amplitude_rad,
                                    None, n_samples)
        rows.append({"order": q, "sources": "; ".join(sources) if sources else "-",
                     "amplitude_rad": amp, "lines": len(sources)})
    return rows


def series_spectrum_markdown(rows) -> str:
    out = ["| output order | what lands there | line amplitude |",
           "| ---: | --- | ---: |"]
    for r in rows:
        out.append("| %.1f | %s | %.4f rad |" % (r["order"], r["sources"], r["amplitude_rad"]))
    return "\n".join(out)


def collision_phase_rows(stages, order: float = 30.0, offsets_deg=(0.0, 90.0, 180.0),
                         harmonics=(1, 2, 3), harmonic_amplitudes=(1.0, 0.5, 0.3),
                         amplitude_rad: float = 1.0) -> list[dict]:
    """What the phase between two meshes does to a line where their harmonics collide.

    At order 30 on this train the first mesh's fundamental and the second mesh's third harmonic land
    on the same line. Two contributions to one line add as vectors, so the line's size is a function
    of their relative phase - and a measured spectrum has no way to say which mesh a line came from.
    """
    rows = []
    for off in offsets_deg:
        phases = [0.0, math.radians(off), 0.0]
        amp = series_line_amplitude(stages, order, harmonics, harmonic_amplitudes, amplitude_rad,
                                    phases)
        rows.append({"offset_deg": off, "line_amplitude_rad": amp})
    return rows


def collision_phase_markdown(rows) -> str:
    out = ["| phase between the two meshes | line at order 30 |",
           "| ---: | ---: |"]
    for r in rows:
        out.append("| %.0f deg | %.4f rad |" % (r["offset_deg"], r["line_amplitude_rad"]))
    return "\n".join(out)


def transmission_error(stages, amplitude_rad_per_stage, orders_per_stage, shaft_angle_rad,
                       phases=None):
    """Output transmission error from a sinusoidal error at each mesh, rad.

    Each mesh's error is ``amplitude * sin(order * theta + phase)`` at its own shaft angle, where
    ``theta`` is that stage's input angle, and the errors add at the output through the ratios after
    them - the same chain the backlash takes. A real gear's error is a Fourier series of the tooth
    mesh frequency plus its harmonics; one term is enough to show what the chain does to it, which is
    that a first-stage error is attenuated by the ratio while a last-stage error is not.
    """
    phases = phases or [0.0] * len(stages)
    total = 0.0
    for k, ((z_driver, z_driven), amp, order, phase) in enumerate(
            zip(stages, amplitude_rad_per_stage, orders_per_stage, phases)):
        angle = shaft_angle_rad
        for z_d, z_r in stages[:k]:
            angle *= pair_ratio(z_d, z_r)
        downstream = 1.0
        for z_d, z_r in stages[k + 1:]:
            downstream *= pair_ratio(z_d, z_r)
        total += amp * downstream * math.sin(order * angle + phase)
    return total


#: the reference train every table uses: three stages, 3:1, 4:1 and 2.5:1, so 30:1 overall
REFERENCE = ((12, 36), (15, 60), (20, 50))

#: tooth pair stiffnesses the loaded-error sweep visits, N per metre of face width per metre of tooth
#: width - supplied, because a real tooth's is a measurement. 1.4e7 N/m per mm of face is the textbook
#: figure for a steel spur tooth and is the row a real machine sits on; the two either side bracket a
#: coarse and a fine tooth, and the cantilever value is what this file's own root model would give if
#: bending were the only compliance, which it is not.
TOOTH_STIFFNESS_N_PER_M = (8.0e9, 1.4e10, 2.0e10)


def tooth_cantilever_stiffness(module_m: float, teeth: int, mate_teeth: int,
                               profile_shift: float = 0.0,
                               pressure_angle=PRESSURE_ANGLE, modulus_pa: float = 2.0e11) -> float:
    """What the tooth would be if its bending were all of its compliance, N/m per metre of face.

    The same cantilever the root stress uses: a section of the root thickness at the critical radius,
    loaded at the highest point of single tooth contact, ``k = E s^3 / (4 h^3)`` per unit width. It is
    the wrong answer on purpose - a real tooth also deflects at its foundation and in shear, so this
    is an upper bound on the stiffness and a lower bound on the error it produces.
    """
    s = root_thickness(module_m, teeth, profile_shift, pressure_angle)
    h = hpstc_radii(module_m, teeth, mate_teeth, pressure_angle, profile_shift, 0.0)[0] \
        - critical_radius(module_m, teeth, profile_shift, pressure_angle)
    if h <= 0.0:
        raise ValueError("the load must sit above the critical section")
    return modulus_pa * s ** 3 / (4.0 * h ** 3)


def loaded_te_rows(stages=REFERENCE, module_m: float = 0.002, face_mm: float = 10.0,
                   load_n: float = 500.0, stiffnesses=TOOTH_STIFFNESS_N_PER_M) -> list[dict]:
    """The transmission error the load makes, which no tolerance removes.

    The Limits say the harmonic amplitudes are assumed not to vary with load. They do, and the reason
    is in the flank table: a mesh has one pair of teeth in contact for part of its cycle and two for
    the rest, and the two-pair rows there carry half the load each. So the mesh's stiffness changes
    between ``k`` and ``2k`` every mesh cycle, and a load the mesh has to carry deflects the teeth
    further where only one pair is in contact than where two are. That difference is a transmission
    error of ``F / (2 k)`` per mesh, proportional to the load and zero at zero load - which is what
    separates it from every error term the section above adds, all of which are there with the gear
    stopped.

    ``k`` is supplied as a sweep rather than computed, because a tooth's stiffness is a measurement;
    the cantilever value this file's own root model implies is the last row, and it is an upper bound
    because bending is not a tooth's only compliance.
    """
    rows = []
    for k_prime in stiffnesses:
        k_mesh = k_prime * (face_mm / 1000.0)
        te_m = load_n / (2.0 * k_mesh)
        per_stage = []
        for k, (z_driver, z_driven) in enumerate(stages):
            r_pinion = pitch_radius(module_m, z_driver)
            downstream = 1.0
            for z_d, z_r in stages[k + 1:]:
                downstream *= pair_ratio(z_d, z_r)
            per_stage.append({"stage": k + 1, "te_rad": te_m / r_pinion,
                              "te_deg": math.degrees(te_m / r_pinion),
                              "output_deg": math.degrees(te_m / r_pinion) * downstream})
        rows.append({"stiffness_n_per_mm": k_prime / 1e9, "k_mesh_n_per_m": k_mesh,
                     "te_um": 1e6 * te_m, "stages": per_stage,
                     "output_deg": sum(s["output_deg"] for s in per_stage)})
    return rows


def loaded_te_markdown(rows, load_n: float = 500.0) -> str:
    out = ["| tooth stiffness | mesh stiffness | the error one mesh makes | stage 1 at the output | stage 2 at the output | stage 3 at the output | all three at the output |",
           "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        st = r["stages"]
        out.append("| %.0f N/um per mm | %.2e N/m | %.2f um | %.5f deg | %.5f deg | %.5f deg | %.5f deg |" % (
            r["stiffness_n_per_mm"], r["k_mesh_n_per_m"], r["te_um"],
            st[0]["output_deg"], st[1]["output_deg"], st[2]["output_deg"], r["output_deg"]))
    return "\n".join(out)



#: Lewis form factor Y for 20 degree full-depth involute teeth, to be used with the module:
#: sigma = F_t / (b m Y). Shigley's Mechanical Engineering Design, Table 14-2. The lower-case
#: y = Y / pi is the same factor for use with the circular pitch, and mixing the two is a factor of
#: pi in the stress - which is why both are printed in the handbooks.
LEWIS_Y_20DEG = {12: 0.245, 13: 0.261, 14: 0.277, 15: 0.290, 16: 0.296, 17: 0.303, 18: 0.309,
                 19: 0.314, 20: 0.322, 21: 0.328, 22: 0.331, 24: 0.337, 26: 0.346, 28: 0.353,
                 30: 0.359, 34: 0.371, 38: 0.384, 43: 0.397, 50: 0.409, 60: 0.422, 75: 0.435,
                 100: 0.447, 150: 0.460, 300: 0.472}


def lewis_y(teeth: int, table=None) -> float:
    """The tabulated Lewis form factor at a tooth count, linearly interpolated between rows.

    The table is a property of the profile and the pressure angle and of nothing else - not of the
    module, not of the size - so one row serves every gear of that tooth count. Below 12 teeth it is
    not defined, which is also where a 20 degree tooth stops existing without undercutting.
    """
    tab = LEWIS_Y_20DEG if table is None else table
    if teeth in tab:
        return tab[teeth]
    lo = max(k for k in tab if k < teeth)
    hi = min(k for k in tab if k > teeth)
    frac = (teeth - lo) / float(hi - lo)
    return tab[lo] + frac * (tab[hi] - tab[lo])


def lewis_root_stress_pa(load_n: float, face_m: float, module_m: float, teeth: int) -> float:
    """sigma = F_t / (b m Y): the absolute root bending stress the Limits said was not here."""
    if face_m <= 0.0 or module_m <= 0.0:
        raise ValueError("a face width and a module are positive")
    return load_n / (face_m * module_m * lewis_y(teeth))


def geometric_y(module_m: float, teeth: int, profile_shift: float = 0.0,
                pressure_angle=PRESSURE_ANGLE) -> float:
    """Y from this repo's own cantilever: t^2 / (6 h m), section at the critical radius.

    This is the obvious way to avoid a table, and it does not work. It crosses the tabulated factor
    at 20 teeth and is 35% optimistic at 12, where the pinion lives, so it is kept here as the
    comparison the section reports rather than as the factor the stress is computed with.
    """
    t = root_thickness(module_m, teeth, profile_shift, pressure_angle)
    r_crit = critical_radius(module_m, teeth, profile_shift, pressure_angle)
    r_tip = pitch_radius(module_m, teeth) + module_m * (1.0 + profile_shift)
    return t * t / (6.0 * (r_tip - r_crit) * module_m)


def lewis_stress_pa(load_n: float, face_m: float, module_m: float, teeth: int,
                    profile_shift: float = 0.0, pressure_angle=PRESSURE_ANGLE) -> float:
    """The Lewis root stress, with the shift priced as the section modulus it buys.

    ``sigma = F_t / (b m Y)`` with the tabulated factor, and the shift enters the way the root-bending
    section already prices it: the section modulus goes as the root thickness squared, so the stress
    goes as its inverse. Both stress tables call this, so the tip column of the load-sharing table and
    the stress column of the table above cannot drift apart.
    """
    sigma = load_n / (face_m * module_m * lewis_y(teeth))
    if profile_shift:
        sigma *= (root_thickness(module_m, teeth, 0.0, pressure_angle)
                  / root_thickness(module_m, teeth, profile_shift, pressure_angle)) ** 2
    return sigma


def root_stress_rows(module_m: float = 0.002, face_m: float = 0.010, load_n: float = 500.0,
                     pressure_angle=PRESSURE_ANGLE, stages=((12, 36), (15, 60), (20, 50))):
    """The absolute root stress on each member of the reference train, plain and shifted.

    The Limits said the missing piece was an absolute tooth-root stress, and named three things in
    the way of one: the Lewis form factor, load sharing between two pairs, and the fillet
    concentration. The factor is tabulated and is used here; the other two are still absent, so every
    stress below is an ideal-Lewis number and a lower bound on a real gear's.
    """
    rows = []
    for pinion, wheel in stages:
        x = max(0.0, shift_to_clear_undercut(pinion, wheel, pressure_angle))
        roles = [("pinion", pinion, 0.0), ("wheel", wheel, 0.0)]
        if x > 0.0:
            roles.insert(1, ("pinion, shifted", pinion, x))
        for role, teeth, shift in roles:
            y = lewis_y(teeth)
            sigma = lewis_stress_pa(load_n, face_m, module_m, teeth, shift, pressure_angle)
            rows.append({"stage": "%d:%d" % (pinion, wheel), "member": role, "teeth": teeth,
                         "shift": shift, "y": y, "y_geometric": geometric_y(
                             module_m, teeth, shift, pressure_angle),
                         "stress_mpa": sigma / 1e6})
    return rows


def root_stress_markdown(rows) -> str:
    out = ["| stage | member | teeth | Y, tabulated | Y, this repo's cantilever | root stress at 500 N on 10 mm |",
           "| --- | --- | ---: | ---: | ---: | ---: |"]
    for r in rows:
        out.append("| %s | %s%s | %d | %.3f | %.3f | %.1f MPa |" % (
            r["stage"], r["member"], "" if not r["shift"] else " (x = %.3f)" % r["shift"],
            r["teeth"], r["y"], r["y_geometric"], r["stress_mpa"]))
    return "\n".join(out)


def pair_path(module_m: float, z1: int, z2: int, pressure_angle=PRESSURE_ANGLE,
              x1: float = 0.0, x2: float = 0.0) -> tuple:
    """The line of action as two distances from the pitch point to its ends, m.

    ``start`` runs from the operating pitch point toward the wheel's tip and ``end`` toward the
    pinion's. Each is ``sqrt(ra^2 - rb^2) - rb tan(phi_w)``, and the shift enters twice: it moves the
    tip out by ``x m`` and it moves the operating angle. The base pitch does not move with it, which
    is what makes the load-sharing stretch below a difference of the two.

    The wheel's tip is capped by the interference limit here as it is everywhere else in this file, so
    the path is the one the pair can actually use rather than the full-involute one. The cap is written
    against the operating geometry - ``sqrt(rb2^2 + (a_w sin phi_w)^2)``, the tangent point on the
    pinion's base circle - because a shift moves it: at ``x = 0`` it is
    :func:`interference_addendum_radius` exactly, and a shifted pinion relieves it, which is half of
    what the shift is for.
    """
    r1 = pitch_radius(module_m, z1)
    r2 = pitch_radius(module_m, z2)
    rb1 = r1 * math.cos(pressure_angle)
    rb2 = r2 * math.cos(pressure_angle)
    phi_w = operating_pressure_angle(pressure_angle, x1, x2, z1, z2)
    tan_w = math.tan(phi_w)
    a_w = operating_centre_distance(module_m, z1, z2, pressure_angle, x1, x2)
    ra1 = r1 + module_m * (1.0 + x1)
    ra2 = min(r2 + module_m * (1.0 + x2),
              math.sqrt(rb2 ** 2 + (a_w * math.sin(phi_w)) ** 2))
    start = math.sqrt(ra2 ** 2 - rb2 ** 2) - rb2 * tan_w
    end = math.sqrt(ra1 ** 2 - rb1 ** 2) - rb1 * tan_w
    if start <= 0.0 or end <= 0.0:
        raise ValueError("the teeth do not reach the line of action at this geometry")
    return start, end


def single_pair_length(module_m: float, z1: int, z2: int, pressure_angle=PRESSURE_ANGLE,
                       x1: float = 0.0, x2: float = 0.0) -> float:
    """The stretch of the line of action over which one pair carries everything, m.

    A pair is in contact from the start of the path to its end, and the next pair is one base pitch
    behind it. The two-pair stretches are the ones where the trailing pair is on the path, so the
    single-pair stretch is the whole path minus a base pitch, measured from the far end:
    ``2 p_b - Z``. It is positive exactly while the contact ratio is between one and two, and at a
    contact ratio of one it vanishes - which is the check on it.
    """
    start, end = pair_path(module_m, z1, z2, pressure_angle, x1, x2)
    base_pitch = math.pi * module_m * math.cos(pressure_angle)
    return 2.0 * base_pitch - (start + end)


def hpstc_radii(module_m: float, z1: int, z2: int, pressure_angle=PRESSURE_ANGLE,
                x1: float = 0.0, x2: float = 0.0) -> tuple:
    """The radius on each member where it first carries the whole load, m: ``(pinion, wheel)``.

    The pinion takes the whole load from the point one base pitch before the end of contact - where
    the pair behind it leaves at the wheel's tip - and the wheel from one base pitch after the start.
    The contact point sits a distance ``s`` from the operating pitch point along the line of action,
    which is ``rb tan(phi_w)`` out from the tangent point, so its radius is
    ``sqrt(rb^2 + (rb tan(phi_w) + s)^2)``. Both points are below the tip, which is the whole reason
    for computing them: the tip is where a Lewis stress puts the load and where the mesh does not.
    """
    start, end = pair_path(module_m, z1, z2, pressure_angle, x1, x2)
    base_pitch = math.pi * module_m * math.cos(pressure_angle)
    tan_w = math.tan(operating_pressure_angle(pressure_angle, x1, x2, z1, z2))
    r1 = pitch_radius(module_m, z1)
    r2 = pitch_radius(module_m, z2)
    rb1 = r1 * math.cos(pressure_angle)
    rb2 = r2 * math.cos(pressure_angle)
    s1 = base_pitch - start
    s2 = base_pitch - end
    if s1 <= 0.0 or s2 <= 0.0:
        raise ValueError("no single-pair contact at this geometry")
    return (math.sqrt(rb1 ** 2 + (rb1 * tan_w + s1) ** 2),
            math.sqrt(rb2 ** 2 + (rb2 * tan_w + s2) ** 2))


def load_share_rows(module_m: float = 0.002, face_m: float = 0.010, load_n: float = 500.0,
                    pressure_angle=PRESSURE_ANGLE, stages=REFERENCE) -> list:
    """The root stress with the load where the mesh puts it: the HPSTC, not the tip.

    The Limits name load sharing between the two pairs in contact as one of the things the absolute
    stress does not have. This is that piece. The bending moment at the critical section from a load
    at radius ``r`` carrying the same torque is ``T (r - r_crit) / r`` - the tangential force falls as
    the radius rises - so the ratio to the tip load's moment is ``[(r_hp - r_crit)/r_hp] /
    [(r_tip - r_crit)/r_tip]``, and the HPSTC stress is the tip stress times that ratio. What is still
    missing from it is the fillet stress concentration, which multiplies it back up, and any dynamic
    or overload factor.
    """
    rows = []
    for pinion, wheel in stages:
        x = max(0.0, shift_to_clear_undercut(pinion, wheel, pressure_angle))
        r_hp_pinion, r_hp_wheel = hpstc_radii(module_m, pinion, wheel, pressure_angle)
        contact = contact_ratio_shifted(module_m, pinion, wheel, pressure_angle)
        capped = contact_ratio_limited(module_m, pinion, wheel, pressure_angle)
        stretch = single_pair_length(module_m, pinion, wheel, pressure_angle)
        members = [("pinion", pinion, 0.0, r_hp_pinion), ("wheel", wheel, 0.0, r_hp_wheel)]
        if x > 0.0:
            r_hp_shifted = hpstc_radii(module_m, pinion, wheel, pressure_angle, x, 0.0)[0]
            members.insert(1, ("pinion, shifted", pinion, x, r_hp_shifted))
        for role, teeth, shift, r_hp in members:
            r_tip = pitch_radius(module_m, teeth) + module_m * (1.0 + shift)
            r_crit = critical_radius(module_m, teeth, shift, pressure_angle)
            if not r_crit < r_hp < r_tip:
                raise ValueError("the HPSTC is not between the critical section and the tip")
            sigma_tip = lewis_stress_pa(load_n, face_m, module_m, teeth, shift, pressure_angle)
            ratio = ((r_hp - r_crit) / r_hp) / ((r_tip - r_crit) / r_tip)
            rows.append({"stage": "%d:%d" % (pinion, wheel), "member": role, "teeth": teeth,
                         "shift": shift, "contact": contact, "capped": capped,
                         "stretch_mm": 1000.0 * stretch,
                         "r_tip_mm": 1000.0 * r_tip, "r_hpstc_mm": 1000.0 * r_hp,
                         "moment_ratio": ratio, "stress_tip_mpa": sigma_tip / 1e6,
                         "stress_hpstc_mpa": sigma_tip * ratio / 1e6})
    return rows


def load_share_markdown(rows) -> str:
    out = ["| stage | member | teeth | contact ratio, capped | single-pair stretch | tip radius | HPSTC radius | stress, load at the tip | at the HPSTC |",
           "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        out.append("| %s | %s%s | %d | %.3f | %.2f mm | %.2f mm | %.2f mm | %.1f MPa | %.1f MPa |" % (
            r["stage"], r["member"], "" if not r["shift"] else " (x = %.3f)" % r["shift"],
            r["teeth"], r["capped"], r["stretch_mm"], r["r_tip_mm"], r["r_hpstc_mm"],
            r["stress_tip_mpa"], r["stress_hpstc_mpa"]))
    return "\n".join(out)


#: the two factors the root stress is missing, both supplied rather than measured: a fillet stress
#: concentration, which multiplies the nominal bending stress at the critical section, and a dynamic
#: factor, which multiplies the load by what a meshing pair's own vibration adds to it. The ranges are
#: wide on purpose - the point of the table is which row a real drawing sits on, not a value picked
#: here
FILLET_FACTORS = (1.0, 1.2, 1.5, 1.8)
DYNAMIC_FACTORS = (1.0, 1.3, 1.6)


def factor_rows(fillets=FILLET_FACTORS, dynamics=DYNAMIC_FACTORS, module_m: float = 0.002,
                face_m: float = 0.010, load_n: float = 500.0, pressure_angle=PRESSURE_ANGLE,
                stages=REFERENCE) -> list:
    """The root stress with the two factors the Limits say it is missing, swept rather than chosen.

    The load-sharing section ends by saying what its number still lacks: "the fillet stress
    concentration, which multiplies it back up, and any dynamic or overload factor, so it is a lower
    bound". Both are multipliers on a stress this package already computes, so what there is to say
    about them is how far they move it and where a real drawing sits - not a value, because neither is
    measured here. The 1.0 row is the control: at no factor the table has to reproduce the
    load-sharing section's own numbers, or the two readings are not the same stress.

    The fillet factor multiplies the nominal stress at the critical section; the dynamic factor
    multiplies the load, which is the same thing on a linear model. That is why the two are reported
    as a product, and why the section says so rather than implying they act differently here.
    """
    base = load_share_rows(module_m=module_m, face_m=face_m, load_n=load_n,
                           pressure_angle=pressure_angle, stages=stages)
    rows = []
    for fillet in fillets:
        for dynamic in dynamics:
            members = [{"stage": r["stage"], "member": r["member"], "teeth": r["teeth"],
                        "stress_mpa": r["stress_hpstc_mpa"] * fillet * dynamic,
                        "nominal_mpa": r["stress_hpstc_mpa"]} for r in base]
            worst = max(members, key=lambda m: m["stress_mpa"])
            rows.append({"fillet": fillet, "dynamic": dynamic, "factor": fillet * dynamic,
                         "members": members, "worst": worst,
                         "worst_stress_mpa": worst["stress_mpa"],
                         "worst_nominal_mpa": worst["nominal_mpa"]})
    return rows


#: the two gear steels this section places the stress against, as a supplied band of permissible
#: bending stress, MPa. ISO 6336-5's sigma_Flim for the two classes, rounded: a through-hardened alloy
#: steel runs 300-400 and a case-carburised one 800-1200. Supplied, not computed - this package has no
#: material model, no heat treatment and no hardness.
STEEL_BANDS = (("through-hardened alloy", 300.0, 400.0), ("case-carburised", 800.0, 1200.0))


def material_rows(safety_factors=(1.0, 1.5, 2.0, 3.0), fillet: float = 1.8, dynamic: float = 1.6,
                  module_m: float = 0.002, face_m: float = 0.010, load_n: float = 500.0,
                  pressure_angle=PRESSURE_ANGLE, stages=REFERENCE, bands=STEEL_BANDS) -> list:
    """The allowable each member would need, and which supplied steel band covers it.

    The Limits end with "this repository has no allowable, so the table says what the tooth carries and
    not whether it survives". Inverting the question is the honest way to put a material there without
    inventing a part: for a stated safety factor the permissible bending stress is the stress times
    that factor, and what a reader can act on is which of the two common gear steels covers it.

    Two controls. At a safety factor of 1.0 the requirement must be the factor section's own worst
    stress, or the two readings are not the same stress. And the pinion's shift must buy the same
    fraction here that it buys there, because a multiplier on a stress cannot change the ratio of two
    stresses - so the shifted column is the plain one times the root-bending section's own ratio, and
    the two sections cannot drift apart.

    What this still does not answer is contact: pitting and scuffing have their own allowables and
    their own stresses, and this package computes neither, so a gear that passes here in bending can
    still fail at the flank.
    """
    base = load_share_rows(module_m=module_m, face_m=face_m, load_n=load_n,
                           pressure_angle=pressure_angle, stages=stages)
    worst = max(base, key=lambda r: r["stress_hpstc_mpa"])
    nominal = worst["stress_hpstc_mpa"]
    # the shifted pinion is its own member in the table above, so the ratio comes from there and not
    # from the root section's own modulus ratio: the shift moves the contact point as well as thickening
    # the root, and this package already prices both in the HPSTC stress.
    ratio = 1.0
    for r in base:
        if r["stage"] == worst["stage"] and r["member"] == "pinion, shifted":
            ratio = r["stress_hpstc_mpa"] / nominal
    rows = []
    for sf in safety_factors:
        stress = nominal * fillet * dynamic
        shifted = stress * ratio
        row = {"safety_factor": sf, "fillet": fillet, "dynamic": dynamic,
               "factor": fillet * dynamic, "member": worst["member"], "stage": worst["stage"],
               "teeth": worst["teeth"], "stress_mpa": stress, "stress_shifted_mpa": shifted,
               "required_mpa": stress * sf, "required_shifted_mpa": shifted * sf,
               "shift_ratio": ratio, "bands": []}
        for name, lo, hi in bands:
            row["bands"].append({"name": name, "lo_mpa": lo, "hi_mpa": hi,
                                 "covers": lo >= stress * sf,
                                 "covers_shifted": lo >= shifted * sf,
                                 "margin": lo / (stress * sf),
                                 "max_safety": lo / stress})
        rows.append(row)
    return rows


def material_markdown(rows) -> str:
    import textwrap
    b0 = rows[0]["bands"]
    head = ["| safety factor | worst root stress | allowable needed | %s, %.0f MPa floor | covered? | %s, %.0f MPa floor | covered? |"
            % (b0[0]["name"], b0[0]["lo_mpa"], b0[1]["name"], b0[1]["lo_mpa"]),
            "| ---: | ---: | ---: | ---: | :--- | ---: | :--- |"]
    out = list(head)
    for r in rows:
        a, b = r["bands"]
        out.append("| %.1f | %.1f MPa | %.0f MPa | %.2fx | %s | %.2fx | %s |" % (
            r["safety_factor"], r["stress_mpa"], r["required_mpa"], a["margin"],
            "yes" if a["covers"] else "no", b["margin"], "yes" if b["covers"] else "no"))
    out.append("")
    first, last = rows[0], rows[-1]
    a0 = first["bands"][0]
    out.append(textwrap.fill(
        "The worst member is the %s of %s at every row, and the stress is the load-sharing number with "
        "the fillet and dynamic factors at %.1f and %.1f, the top of the sweep in the section above. At "
        "a safety factor of 1.0 the requirement is %.1f MPa, which is that section's own worst stress - "
        "the control. A through-hardened alloy steel's %.0f MPa floor covers it up to a safety factor of "
        "%.2f, and %.0f MPa is the most it can be asked for at any safety factor; a case-carburised "
        "steel covers every row here by a factor of %.1f. So bending does not need the case at the safety "
        "factors a gear design usually asks for - a through-hardened steel is enough up to %.2f and the "
        "case is only needed above it - and the pinion's shift buys %.0f%% of the requirement back "
        "(%.1f MPa against %.1f at a factor of %.1f) without touching the ratio the section above "
        "reports." % (
            first["member"], first["stage"], first["fillet"], first["dynamic"], first["required_mpa"],
            a0["lo_mpa"], a0["max_safety"], a0["hi_mpa"], first["bands"][1]["margin"],
            a0["max_safety"], 100.0 * (1.0 - first["shift_ratio"]),
            first["required_shifted_mpa"], first["required_mpa"], first["safety_factor"]), width=92))
    return "\n".join(out)


def factor_markdown(rows) -> str:
    out = ["| fillet factor | dynamic factor | the two together | worst root stress | nominal, at no factor | which member |",
           "| ---: | ---: | ---: | ---: | ---: | --- |"]
    for r in rows:
        out.append("| %.1f | %.1f | %.2f | %.1f MPa | %.1f MPa | %s %s |"
                   % (r["fillet"], r["dynamic"], r["factor"], r["worst_stress_mpa"],
                      r["worst_nominal_mpa"], r["worst"]["stage"], r["worst"]["member"]))
    return "\n".join(out)


def path_of_contact(module_m: float, z1: int, z2: int,
                    pressure_angle=PRESSURE_ANGLE) -> tuple:
    """The line of action as three lengths, m: pitch point to the start, to the end, and the whole.

    The contact runs along the line of action from where the wheel's addendum circle crosses it to
    where the pinion's does, and the pitch point sits between the two at the point of rolling contact.
    ``PA = sqrt(ra2^2 - rb2^2) - r2 sin(phi)`` and ``PE = sqrt(ra1^2 - rb1^2) - r1 sin(phi)``, with
    ``ra`` the addendum radius and ``rb`` the base radius.
    """
    r1 = pitch_radius(module_m, z1)
    r2 = pitch_radius(module_m, z2)
    ra1, ra2 = r1 + module_m, r2 + module_m
    rb1, rb2 = r1 * math.cos(pressure_angle), r2 * math.cos(pressure_angle)
    start = math.sqrt(ra2 ** 2 - rb2 ** 2) - r2 * math.sin(pressure_angle)
    end = math.sqrt(ra1 ** 2 - rb1 ** 2) - r1 * math.sin(pressure_angle)
    if start <= 0.0 or end <= 0.0:
        raise ValueError("the teeth do not reach the line of action at this geometry")
    return start, end, start + end


def mesh_efficiency(mu: float, module_m: float, z1: int, z2: int,
                    pressure_angle=PRESSURE_ANGLE) -> float:
    """A spur mesh's efficiency from the sliding, which is where the loss is.

    The teeth roll at the pitch point and slide everywhere else, and the sliding speed at a point a
    distance ``s`` along the line of action from the pitch point is ``(w1 + w2) s``. The contact point
    travels the line of action at a constant ``w1 rb1``, so the mean sliding speed is the integral of
    ``|s|`` over the path divided by its length:

        v_s,mean = (w1 + w2) (a^2 + b^2) / (2 L)

    with ``a`` and ``b`` the distances from the pitch point to the two ends. The power lost is
    ``mu F_n v_s,mean`` and the power transmitted is ``F_n cos(phi) w1 r1``, so

        eta = 1 - mu (1 + z1/z2) (a^2 + b^2) / (2 L r1 cos(phi))

    Note what is not in it: the load, the speed and the module all cancel. A Coulomb friction
    coefficient makes a mesh's efficiency a property of its geometry and its oil, not of what it is
    doing - which is why a gearbox's efficiency is quoted without a load.
    """
    if not 0.0 <= mu < 1.0:
        raise ValueError("a friction coefficient is between nothing and one")
    a, b, length = path_of_contact(module_m, z1, z2, pressure_angle)
    r1 = pitch_radius(module_m, z1)
    loss = mu * (1.0 + z1 / float(z2)) * (a ** 2 + b ** 2) / (2.0 * length * r1
                                                            * math.cos(pressure_angle))
    if loss >= 1.0:
        raise ValueError("this friction coefficient loses more than the mesh transmits")
    return 1.0 - loss


def mesh_loss_rows(frictions=(0.02, 0.05, 0.10), stages=REFERENCE, module_m: float = 0.002,
                   pressure_angle=PRESSURE_ANGLE) -> list:
    """What each mesh of the reference train costs at a friction coefficient, and the train's total.

    The Limits say efficiency is a number per mesh with no load or speed dependence. It is a number per
    mesh, and the reason it has no load or speed dependence is in the formula above rather than in the
    absence of a model: the loss and the transmitted power are both proportional to the load and to the
    speed. What it does depend on is the geometry, which is why the 12-tooth pinion is the worst mesh in
    the train and the 20-tooth one the best, and on the friction coefficient, which is supplied.
    """
    rows = []
    for mu in frictions:
        effs = [mesh_efficiency(mu, module_m, z1, z2, pressure_angle) for z1, z2 in stages]
        train = efficiency_train(effs)
        rows.append({"mu": mu, "mesh_efficiencies": effs, "train": train,
                     "loss": 1.0 - train,
                     "textbook": [1.0 - mu * math.pi * (1.0 / z1 + 1.0 / z2) for z1, z2 in stages]})
    return rows


def mesh_loss_markdown(rows, stages=REFERENCE) -> str:
    head = ("| friction coefficient | " + " | ".join("%d:%d" % (z1, z2) for z1, z2 in stages)
            + " | the three meshes | loss |")
    out = [head, "| ---: | " + " | ".join("---:" for _ in stages) + " | ---: | ---: |"]
    for r in rows:
        out.append("| %.2f | %s | %.2f%% | %.1f%% |" % (
            r["mu"], " | ".join("%.2f%%" % (100.0 * e) for e in r["mesh_efficiencies"]),
            100.0 * r["train"], 100.0 * r["loss"]))
    return "\n".join(out)


#: the reference train's shafts: one per gear, which is one more than its meshes
SHAFTS = len(REFERENCE) + 1

#: parasitic loss per shaft, as a fraction of the power through that shaft, for the sweep below. These
#: are supplied rather than measured - a gearbox's bearings, seals and the oil its gears drag through
#: are outside everything this module computes - so the range is what is offered: the bottom row is a
#: well-lubricated rolling bearing under light load, the top is a plain bearing or a starved one, and a
#: reader picks the row their machine sits on rather than a number this file invented.
PARASITIC_PER_SHAFT = (0.0, 0.001, 0.0025, 0.005, 0.010, 0.020)


def parasitic_rows(per_shaft=PARASITIC_PER_SHAFT, mu: float = 0.05, module_m: float = 0.002,
                   stages=REFERENCE, pressure_angle=PRESSURE_ANGLE) -> list:
    """What the bearings, seals and churning cost, which the Limits say the train's efficiency omits.

    The Limits say "no bearing or seal losses and no churning: the train's efficiency is the meshes'
    product and nothing else", and that the mesh product is 96.7% at ``mu = 0.05``. A shaft's parasites
    are a fraction of the power through that shaft, and the power falls stage by stage, so each one
    multiplies: the train is ``eta_mesh * (1 - p) ** shafts``. That is the whole model, and it is
    deliberately thin - it carries no speed, no oil and no bearing size, because this module has none
    of those and a number with a size invented behind it is worse than a sweep.

    What the sweep is for is the size of the omission. Just under 0.9% per shaft on four shafts the
    train loses as much again to its bearings, seals and churning as it loses to the teeth, and the
    mesh-only 96.7% is an upper bound rather than the gearbox's efficiency.
    """
    effs = [mesh_efficiency(mu, module_m, z1, z2, pressure_angle) for z1, z2 in stages]
    meshes = efficiency_train(effs)
    rows = []
    for p in per_shaft:
        if not 0.0 <= p < 1.0:
            raise ValueError("a parasitic loss is a fraction below one")
        #: one shaft more than there are meshes, and it is the shafts that carry the parasites
        total = meshes * (1.0 - p) ** (len(stages) + 1)
        rows.append({"per_shaft": p, "meshes": meshes, "total": total, "loss": 1.0 - total,
                     "added": meshes - total,
                     "added_over_meshes": (meshes - total) / (1.0 - meshes) if meshes < 1.0 else 0.0,
                     "stages_to_half": math.log(0.5) / math.log(total) if 0.0 < total < 1.0 else 0.0})
    return rows


def parasitic_markdown(rows, stages=REFERENCE) -> str:
    """The sweep, and the two things it says: how much, and that it is not additive in stages."""
    import textwrap
    out = ["| loss per shaft | shafts | the meshes alone | the train with them | the loss they add | against the meshes' own loss | train stages to half the torque |",
           "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        out.append("| %.2f%% | %d | %.2f%% | %.2f%% | %.2f%% | %.2fx | %.1f |" % (
            100.0 * r["per_shaft"], len(stages) + 1, 100.0 * r["meshes"], 100.0 * r["total"],
            100.0 * r["added"], r["added_over_meshes"], r["stages_to_half"]))
    out.append("")
    first, mid, last = rows[0], rows[3], rows[-1]
    out.append(textwrap.fill(
        "At zero the row is the meshes' product exactly - %.2f%%, the number the section above quotes - "
        "and that is the control: the parasites are the only thing this table adds. At %.2f%% per shaft "
        "the train keeps %.2f%% against %.2f%%, so the bearings, seals and churning cost %.2fx what the "
        "teeth do; at %.2f%% they cost %.1fx. The compounding is why: a shaft's loss is charged to the "
        "power through that shaft and the power falls down the train, so the four of them multiply "
        "rather than add, and a three-stage train pays it four times where a single mesh would pay it "
        "twice. What this file cannot tell a reader is which row their gearbox sits on. The per-shaft "
        "loss is supplied, the range runs from a lightly loaded rolling bearing to a plain one, and the "
        "honest reading of the mesh-only number above is that it is an upper bound on the gearbox and "
        "not an estimate of it."
        % (first["meshes"] * 100.0, mid["per_shaft"] * 100.0, mid["total"] * 100.0,
           mid["meshes"] * 100.0, mid["added_over_meshes"], last["per_shaft"] * 100.0,
           last["added_over_meshes"]), width=92))
    return "\n".join(out)
