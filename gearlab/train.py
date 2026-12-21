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


def min_teeth_without_undercut(pressure_angle=PRESSURE_ANGLE, gear_teeth=None,
                               pinion_teeth=None) -> float:
    """The fewest pinion teeth that mesh without undercut, for a pair of this ratio.

    Undercutting is the cutter taking material out of the pinion's root because the involute cannot
    be generated below the base circle. For a pinion against a rack the classic limit is
    ``2 h_a* / sin^2 phi`` - 17.1 teeth at 20 degrees - and a pair with a real ratio is gentler,
    because the wheel's tip reaches less far along the line of action:

    ``z_min = 2 h_a* / ((1 + 2 m_G) sin^2 phi) * (m_G + sqrt(m_G^2 + (1 + 2 m_G) sin^2 phi))``

    with ``m_G = z_gear / z_pinion``. Against a rack (``m_G`` large) it tends to 17.1, and for two
    equal wheels it gives 12.3, which is the 13 the tables give. Either argument pair is enough:
    ``gear_teeth`` and ``pinion_teeth`` set the ratio.
    """
    if gear_teeth is None or pinion_teeth is None:
        raise ValueError("a pair needs both tooth counts")
    m_g = gear_teeth / float(pinion_teeth)
    sin2 = math.sin(pressure_angle) ** 2
    return (2.0 / ((1.0 + 2.0 * m_g) * sin2)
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
