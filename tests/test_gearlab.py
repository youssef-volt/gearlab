"""Every check this repository runs. No pytest: `python3 tests/test_gearlab.py`."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gearlab import flank as F
from gearlab import train as T
import bench

ran = [0]


def _raises(fn, args):
    try:
        fn(*args)
    except ValueError:
        return True
    return False


def check(name, cond, detail=""):
    ran[0] += 1
    if not cond:
        print("FAIL", name, detail)
        raise SystemExit(1)
    print("ok  ", name)


check("a pitch radius is half the module times the tooth count",
      abs(T.pitch_radius(0.002, 20) - 0.020) < 1e-12)
check("a pair's ratio is the tooth counts inverted",
      abs(T.pair_ratio(12, 36) - 1.0 / 3.0) < 1e-12)
check("the reference train is 30:1",
      abs(T.train_ratio(T.REFERENCE) - 1.0 / 30.0) < 1e-12)
check("a simple train is the ratio of its ends, whatever is on the idler",
      abs(T.train_ratio(((12, 24), (24, 36))) - 12.0 / 36.0) < 1e-12)
check("a compound train is not the ratio of its ends",
      abs(T.train_ratio(T.REFERENCE) - 12.0 / 50.0) > 1e-6,
      (T.train_ratio(T.REFERENCE), 12.0 / 50.0))
check("centre distance is the sum of the pitch radii",
      abs(T.centre_distance(0.002, 20, 50) - 0.070) < 1e-12)
check("the reference meshes all have more than one tooth pair in contact",
      all(T.contact_ratio(0.002, a, b) > 1.0 for a, b in T.REFERENCE))
check("contact ratio falls as the teeth get smaller in number",
      T.contact_ratio(0.002, 12, 36) < T.contact_ratio(0.002, 20, 50))

# backlash: the chain is the closed form
_b = 0.001
check("one mesh's backlash arrives at the output multiplied by everything after it",
      abs(T.backlash_at_output(((12, 36), (15, 60), (20, 50)), (0.0, _b, 0.0))
          - _b * T.pair_ratio(20, 50)) < 1e-15)
check("and the stages add",
      abs(T.backlash_at_output(T.REFERENCE, (_b, _b, _b))
          - sum(T.backlash_at_output(T.REFERENCE, tuple(_b if i == k else 0.0 for i in range(3)))
                for k in range(3))) < 1e-15)
_rows = bench.backlash_rows()
check("the last mesh carries two thirds of the lost motion on this train",
      abs(_rows["rows"][2]["share_pct"] - 66.667) < 0.01, _rows["rows"][2]["share_pct"])
check("the first mesh carries a fifteenth of it",
      abs(_rows["rows"][0]["share_pct"] - 6.667) < 0.01, _rows["rows"][0]["share_pct"])

check("efficiency multiplies through the train",
      abs(T.efficiency_train((0.98, 0.98, 0.98)) - 0.98 ** 3) < 1e-15)
check("three 95% meshes lose 14% of the torque",
      abs(100.0 * (1.0 - T.efficiency_train((0.95, 0.95, 0.95))) - 14.26) < 0.01,
      100.0 * (1.0 - T.efficiency_train((0.95, 0.95, 0.95))))
check("a mesh efficiency above one is rejected", _raises(T.efficiency_train, ((1.2,),)))

# transmission error: the peak is the amplitude times the chain after it
_t = bench.transmission_rows()
check("every stage's error arrives at the output at amplitude times its downstream ratio",
      all(abs(r["peak_at_output_deg"] - r["closed_form_deg"]) < 1e-3 for r in _t), _t)
check("the last stage's error is 10x the first stage's, which is the chain",
      abs(_t[2]["peak_at_output_deg"] / _t[0]["peak_at_output_deg"] - 10.0) < 0.01,
      (_t[0]["peak_at_output_deg"], _t[2]["peak_at_output_deg"]))
check("a single input revolution does not show a downstream stage's full error",
      abs(max(abs(T.transmission_error(T.REFERENCE, [0.0, 0.0, 2e-4], [1] * 3, th))
              for th in np.linspace(0.0, 2.0 * math.pi, 721)) - 2e-4) > 1e-5)

# the README quotes what the generator produces
readme = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "README.md")).read()
for _line in bench.md_ratio(bench.ratio_rows()).splitlines():
    if _line.startswith("|"):
        check("the README quotes the ratio table", _line in readme, _line)
for _line in bench.md_backlash(_rows).splitlines():
    if _line.startswith("|"):
        check("the README quotes the backlash table", _line in readme, _line)
for _line in bench.md_efficiency(bench.efficiency_rows()).splitlines():
    if _line.startswith("|"):
        check("the README quotes the efficiency table", _line in readme, _line)
for _line in bench.md_transmission(_t).splitlines():
    if _line.startswith("|"):
        check("the README quotes the transmission table", _line in readme, _line)


# --- undercut: the pinions in the reference train, and what it costs the contact ratio ----------
_uc = bench.undercut_rows()
check("the undercut-free minimum tends to 17.1 teeth against a rack at 20 degrees",
      abs(T.min_teeth_without_undercut(gear_teeth=100000, pinion_teeth=1) - 17.10) < 0.05,
      T.min_teeth_without_undercut(gear_teeth=100000, pinion_teeth=1))
check("and to 12.3 for two equal wheels, which is the 13 the tables give",
      abs(T.min_teeth_without_undercut(gear_teeth=12, pinion_teeth=12) - 12.33) < 0.02,
      T.min_teeth_without_undercut(gear_teeth=12, pinion_teeth=12))
check("the first two pinions of the reference train are below that minimum, the third is not",
      [r["undercut"] for r in _uc] == [True, True, False], _uc)
check("the interference limit caps the wheel's addendum only where the pinion is undercut",
      all((r["addendum_max_mm"] < r["addendum_mm"]) == r["undercut"] for r in _uc), _uc)
check("and capping it costs the first stage 9.7% of its contact ratio, the second 1.4%",
      abs(_uc[0]["loss_pct"] + 9.71) < 0.05 and abs(_uc[1]["loss_pct"] + 1.44) < 0.05
      and abs(_uc[2]["loss_pct"]) < 1e-9, [r["loss_pct"] for r in _uc])
check("the README quotes the undercut table the code produces",
      all(line in readme for line in bench.md_undercut(_uc).splitlines() if line.startswith("|")))
# --- the profile shift, which is how a 12-tooth pinion is cut at all ------------------------------
_sh = bench.shift_rows()
check("a shift of zero is the unshifted formula, on both the limit and the contact ratio",
      abs(T.min_teeth_without_undercut(gear_teeth=36, pinion_teeth=12, profile_shift=0.0)
          - T.min_teeth_without_undercut(gear_teeth=36, pinion_teeth=12)) < 1e-12
      and abs(T.contact_ratio_shifted(0.002, 12, 36) - T.contact_ratio(0.002, 12, 36)) < 1e-12)
check("the shift that clears the undercut puts the limit exactly at the pinion's own tooth count",
      abs(T.min_teeth_without_undercut(gear_teeth=36, pinion_teeth=12,
                                       profile_shift=T.shift_to_clear_undercut(12, 36)) - 12.0) < 1e-9,
      T.shift_to_clear_undercut(12, 36))
check("and that boundary is 0.199 for the 12-tooth pinion and 0.029 for the 15-tooth one",
      abs(T.shift_to_clear_undercut(12, 36) - 0.199) < 0.002
      and abs(T.shift_to_clear_undercut(15, 60) - 0.029) < 0.002,
      (T.shift_to_clear_undercut(12, 36), T.shift_to_clear_undercut(15, 60)))
check("a shift of a whole addendum takes the rack limit to nothing to cut",
      T.min_teeth_without_undercut(gear_teeth=1000, pinion_teeth=1, profile_shift=0.9) < 2.0
      and _raises(T.min_teeth_without_undercut, (T.PRESSURE_ANGLE, 1000, 1, 1.0)))
check("the operating angle is the cutting angle when the shifts cancel, and solves the involute relation",
      abs(T.operating_pressure_angle(T.PRESSURE_ANGLE, 0.3, -0.3, 12, 36) - T.PRESSURE_ANGLE) < 1e-12
      and abs(T.involute(T.operating_pressure_angle(T.PRESSURE_ANGLE, 0.2, 0.0, 12, 36))
              - T.involute(T.PRESSURE_ANGLE)
              - 2.0 * math.tan(T.PRESSURE_ANGLE) * 0.2 / 48.0) < 1e-12)
check("the shifted centre distance keeps a cos(phi) invariant, which is what a shifted pair is",
      abs(T.operating_centre_distance(0.002, 12, 36, x1=0.3) * math.cos(
              T.operating_pressure_angle(T.PRESSURE_ANGLE, 0.3, 0.0, 12, 36))
          - T.centre_distance(0.002, 12, 36) * math.cos(T.PRESSURE_ANGLE)) < 1e-12)
check("the shift costs contact ratio, monotonically, and never gives it back",
      all(b["contact"] < a["contact"] for a, b in zip(_sh["rows"], _sh["rows"][1:]))
      and all(r["contact"] < r["contact_of_unshifted"] for r in _sh["rows"][1:]), _sh["rows"])
check("the README quotes the profile-shift table the code produces",
      all(line in readme for line in bench.md_shift(_sh).splitlines() if line.startswith("|")))

_hm = bench.harmonic_rows()
check("each mesh's harmonic lands at n before / total with the amplitude the ratio behind leaves it",
      all(abs(r["peak_deg"] - r["closed_form_deg"]) < 1e-6 for r in _hm)
      and abs(_hm[0]["output_order"] - 30.0) < 1e-9
      and abs(_hm[3]["output_order"] - 10.0) < 1e-9
      and abs(_hm[6]["output_order"] - 2.5) < 1e-9, _hm)
check("the three meshes make a comb, and two of its teeth collide at order 30",
      sorted({round(r["output_order"], 9) for r in _hm}) == sorted(
          {2.5, 5.0, 7.5, 10.0, 20.0, 30.0, 60.0, 90.0})
      and len([r for r in _hm if abs(r["output_order"] - 30.0) < 1e-9]) == 2
      and _hm[0]["stage"] != _hm[5]["stage"], _hm)
check("a harmonic does not change the amplitude a mesh puts out, only its order",
      all(abs(r["closed_form_deg"] - _hm[3 * (r["stage"] - 1)]["closed_form_deg"]) < 1e-12 for r in _hm))
check("the README quotes the harmonics table the code produces",
      all(line in readme for line in bench.md_harmonics(_hm).splitlines() if line.startswith("|")))

_rb = T.root_bending_rows()
check("a tooth's thickness at its pitch circle is m pi / 2 with no shift, which is the definition",
      abs(T.tooth_thickness_at(0.002, 20, T.pitch_radius(0.002, 20)) - 0.002 * math.pi / 2.0) < 1e-12)
check("the shift that clears the 12-tooth root makes its critical section thicker and the bending less",
      _rb[0]["pinion_teeth"] == 12 and _rb[0]["root_gain_pct"] > 5.0
      and _rb[0]["stress_ratio"] < 0.9, _rb[0])
check("and the control: a pinion that needs no shift gets nothing, and the token shift gets almost nothing",
      abs(_rb[2]["shift"]) < 1e-12 and abs(_rb[2]["root_gain_pct"]) < 1e-9
      and _rb[1]["root_gain_pct"] < 2.0, _rb)
check("the critical section is the base circle for every pinion here, and the root circle for a big gear",
      all(abs(T.critical_radius(0.002, z)
              - T.pitch_radius(0.002, z) * math.cos(T.PRESSURE_ANGLE)) < 1e-9
          for z in (12, 15, 20))
      and abs(T.critical_radius(0.002, 60) - T.root_radius(0.002, 60)) < 1e-12)
check("the README quotes the root-bending table the code produces",
      all(line in readme for line in T.root_bending_markdown(_rb).splitlines()
          if line.startswith("|")))

_spec = T.series_spectrum_rows(T.REFERENCE)
check("a line no mesh shares is exactly the amplitude the closed form gives it",
      abs(_spec[0]["amplitude_rad"] - 1.0) < 0.01, _spec[0])
check("and a line two meshes share moves by more than five times with the phase between them",
      T.series_line_amplitude(T.REFERENCE, 30.0, phase_offsets=[0.0, 0.0, 0.0])
      > 5.0 * T.series_line_amplitude(T.REFERENCE, 30.0, phase_offsets=[0.0, math.pi, 0.0]))
check("the README quotes the series and the collision tables",
      all(line in readme for line in T.series_spectrum_markdown(_spec).splitlines()
          if line.startswith("|"))
      and all(line in readme for line in T.collision_phase_markdown(
          T.collision_phase_rows(T.REFERENCE)).splitlines() if line.startswith("|")))

# --- a shift on the wheel too, which keeps the centre distance -----------------------------
_bal = T.balanced_shift_rows()
check("a balanced shift leaves the standard centre distance where it was",
      all(abs(r["centre_balanced_mm"] - r["centre_plain_mm"]) < 1e-9 for r in _bal),
      [(r["centre_balanced_mm"], r["centre_plain_mm"]) for r in _bal])
check("and the pinion-only shift does not",
      abs(_bal[0]["centre_pinion_only_mm"] - _bal[0]["centre_plain_mm"]) > 0.3, _bal[0])
check("the balanced contact ratio sits between the plain one and the pinion-only one",
      _bal[0]["contact_pinion_only"] < _bal[0]["contact_balanced"] < _bal[0]["contact_plain"],
      _bal[0])
check("the stage that needs no shift is the control and every column is unchanged",
      _bal[2]["shift"] == 0.0 and abs(_bal[2]["wheel_root_change_pct"]) < 1e-9
      and abs(_bal[2]["contact_balanced"] - _bal[2]["contact_plain"]) < 1e-12, _bal[2])
check("the README quotes the balanced-shift table",
      all(line in open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                    "README.md")).read()
          for line in T.balanced_shift_markdown(_bal).splitlines() if line.startswith("|")))

_stress = T.root_stress_rows()
check("the Lewis factor is the table's, and it interpolates between rows",
      abs(T.lewis_y(20) - 0.322) < 1e-12 and abs(T.lewis_y(23) - 0.334) < 1e-12,
      (T.lewis_y(20), T.lewis_y(23)))
check("the root stress is F_t/(b m Y): 500 N on a 10 mm face of a 2 mm module at 12 teeth",
      abs(_stress[0]["stress_mpa"] - 500.0 / (0.010 * 0.002 * 0.245) / 1e6) < 1e-9,
      _stress[0]["stress_mpa"])
check("the 12-tooth pinion is the weak member of its stage, and its shift buys back the 0.85 the "
      "root-bending section computes from the section modulus",
      _stress[0]["stress_mpa"] > _stress[2]["stress_mpa"]
      and abs(_stress[1]["stress_mpa"] / _stress[0]["stress_mpa"] - 0.853) < 0.01,
      (_stress[0]["stress_mpa"], _stress[1]["stress_mpa"], _stress[2]["stress_mpa"]))
check("the repo's own cantilever does not reproduce the table: it matches at 20 teeth and is a third "
      "out at 12, which is why the factor is tabulated",
      abs(_stress[6]["y_geometric"] / _stress[6]["y"] - 1.0) < 0.01
      and _stress[0]["y_geometric"] / _stress[0]["y"] > 1.3,
      (_stress[6]["y_geometric"] / _stress[6]["y"], _stress[0]["y_geometric"] / _stress[0]["y"]))
check("the README quotes the root-stress table",
      all(line in readme for line in T.root_stress_markdown(_stress).splitlines()
          if line.startswith("|")))


# --- where a mesh's efficiency comes from ------------------------------------------------------
_mu = 0.05
check("a frictionless mesh loses nothing, and the loss grows with the friction",
      T.mesh_efficiency(0.0, 0.002, 12, 36) == 1.0
      and all(T.mesh_efficiency(m, 0.002, 12, 36) > T.mesh_efficiency(m + 0.01, 0.002, 12, 36)
              for m in (0.0, 0.02, 0.05)))
_a, _b, _L = T.path_of_contact(0.002, 12, 36)
_n = 20000
_ss = [-_a + (_a + _b) * (i + 0.5) / _n for i in range(_n)]
_mean_slide = sum(abs(s_) for s_ in _ss) * ((_a + _b) / _n) / _L
_w1, _r1 = 100.0, T.pitch_radius(0.002, 12)
check("the closed form is the sliding integral: the mean sliding speed over the pitch speed "
      "reproduces it to six places",
      abs(1.0 - _mu * (_w1 * (1.0 + 12.0 / 36.0) * _mean_slide) / (_w1 * _r1 * math.cos(T.PRESSURE_ANGLE))
          - T.mesh_efficiency(_mu, 0.002, 12, 36)) < 1e-6,
      T.mesh_efficiency(_mu, 0.002, 12, 36))
check("the load, the speed and the module cancel: the same pair at twice the module has the same "
      "efficiency, and there is no speed or load argument to give it",
      abs(T.mesh_efficiency(_mu, 0.002, 12, 36) - T.mesh_efficiency(_mu, 0.004, 12, 36)) < 1e-15)
_mesh = T.mesh_loss_rows()
check("the small pinion is the worst mesh of the three, which is it sliding more over the same path",
      _mesh[1]["mesh_efficiencies"][0] < _mesh[1]["mesh_efficiencies"][1]
      < _mesh[1]["mesh_efficiencies"][2])
check("and the train keeps 96.7% at a friction coefficient of 0.05 - a third of the loss the "
      "supplied 95% row in the table above assumes - while the textbook approximation is the "
      "pessimistic one",
      abs(_mesh[1]["train"] - 0.9668) < 5e-4
      and abs(_mesh[1]["loss"] / (1.0 - 0.95 ** 3) - 0.23) < 0.01
      and all(r["textbook"][0] < r["mesh_efficiencies"][0] for r in _mesh),
      (_mesh[1]["train"], _mesh[1]["loss"]))
# the load is not at the tip: where the mesh actually puts its worst point, and the geometry it is at
_share = T.load_share_rows()
for _z1, _z2 in T.REFERENCE:
    _start, _end = T.pair_path(0.002, _z1, _z2)
    _tan = math.tan(T.operating_pressure_angle(T.PRESSURE_ANGLE, 0.0, 0.0, _z1, _z2))
    _rb = T.pitch_radius(0.002, _z1) * math.cos(T.PRESSURE_ANGLE)
    check("the HPSTC radius formula lands on the tip at the end of contact, %d:%d" % (_z1, _z2),
          abs(math.sqrt(_rb ** 2 + (_rb * _tan + _end) ** 2)
              - (T.pitch_radius(0.002, _z1) + 0.002)) < 1e-12)
check("the single-pair stretch is 2 p_b - Z, so it vanishes at a contact ratio of one",
      all(abs(T.single_pair_length(0.002, z1, z2)
              / (math.pi * 0.002 * math.cos(T.PRESSURE_ANGLE))
              - (2.0 - T.contact_ratio_limited(0.002, z1, z2))) < 1e-12
          for z1, z2 in T.REFERENCE))
check("every stage of the reference train has a stretch where one pair carries the load",
      all(T.single_pair_length(0.002, z1, z2) > 0.0 for z1, z2 in T.REFERENCE))
check("every HPSTC is between the pitch circle and the tip",
      all(T.pitch_radius(0.002, r["teeth"]) < r["r_hpstc_mm"] / 1000.0 < r["r_tip_mm"] / 1000.0
          for r in _share))
check("the load at the HPSTC bends the root less than the load at the tip, in every row",
      all(r["stress_hpstc_mpa"] < r["stress_tip_mpa"] for r in _share),
      [(r["stress_tip_mpa"], r["stress_hpstc_mpa"]) for r in _share])
check("the tip column of the load-sharing table is the stress column of the table above it",
      all(abs(a["stress_tip_mpa"] - b["stress_mpa"]) < 1e-9
          for a, b in zip(_share, T.root_stress_rows())))
check("the root stress scales with the load, at the tip and at the HPSTC alike",
      all(abs(b["stress_hpstc_mpa"] - 2.0 * a["stress_hpstc_mpa"]) < 1e-9
          for a, b in zip(_share, T.load_share_rows(load_n=1000.0))))
check("the README quotes the load-sharing table",
      all(line in readme for line in T.load_share_markdown(_share).splitlines()
          if line.startswith("|")))

check("the README quotes the mesh-loss table",
      all(line in readme for line in T.mesh_loss_markdown(_mesh).splitlines() if line.startswith("|")))

# --- the bearings the efficiency omits -------------------------------------------------------
_paras = T.parasitic_rows()
check("zero parasites is the meshes' product exactly, so the table adds only what it names",
      _paras[0]["total"] == _paras[0]["meshes"] and abs(_paras[0]["total"] - 0.9668) < 5e-4,
      _paras[0])
check("the train's efficiency falls monotonically with the loss each shaft carries",
      all(b["total"] < a["total"] for a, b in zip(_paras, _paras[1:])),
      [round(r["total"], 4) for r in _paras])
check("and it compounds over the four shafts: the loss is more than one shaft's and less than four",
      abs(_paras[3]["total"] - _paras[0]["meshes"] * (1.0 - _paras[3]["per_shaft"]) ** 4) < 1e-12
      and _paras[3]["per_shaft"] < _paras[3]["added"] < 4.0 * _paras[3]["per_shaft"],
      (_paras[3]["added"], 4.0 * _paras[3]["per_shaft"]))
# the crossover the section quotes: the parasites cost as much as the teeth just under 0.9% a shaft
_lo = min(_paras, key=lambda r: abs(r["per_shaft"] - 0.005))
_hi = min(_paras, key=lambda r: abs(r["per_shaft"] - 0.010))
check("the row where the bearings cost what the teeth do is between 0.5% and 1% a shaft",
      _lo["added_over_meshes"] < 1.0 < _hi["added_over_meshes"],
      (_lo["added_over_meshes"], _hi["added_over_meshes"]))
check("the README quotes the parasitic table and the paragraph that reads it",
      T.parasitic_markdown(_paras) in readme)

check("every block the generator writes has a marker pair in the README",
      all(("<!-- %s:start -->" % name) in readme and ("<!-- %s:end -->" % name) in readme
          for name in bench.BLOCKS))
check("every marker pair in the README belongs to a block the generator writes, so a table cannot sit "
      "there with no code behind it",
      bench.readme_blocks() == sorted(bench.BLOCKS),
      (bench.readme_blocks(), sorted(bench.BLOCKS)))


# --- the two factors the root stress was missing -------------------------------------------------
# both are multipliers on a stress this package already computes, so the check that matters is the
# control: at no factor the table has to be the load-sharing section's own number.
_factors = T.factor_rows()
_share = T.load_share_rows()
_control = _factors[0]
check("at no factor the root stress is the load-sharing section's own worst member",
      _control["fillet"] == 1.0 and _control["dynamic"] == 1.0
      and abs(_control["worst_stress_mpa"] - max(r["stress_hpstc_mpa"] for r in _share)) < 1e-12,
      (_control["worst_stress_mpa"], max(r["stress_hpstc_mpa"] for r in _share)))
check("and every row's worst member is the same pinion, so the pinion is what a drawing is checked on",
      len({(r["worst"]["stage"], r["worst"]["member"]) for r in _factors}) == 1,
      [(r["worst"]["stage"], r["worst"]["member"]) for r in _factors])
check("the factors multiply, so the spread is the product of the two ranges",
      abs(max(r["factor"] for r in _factors)
          - max(T.FILLET_FACTORS) * max(T.DYNAMIC_FACTORS)) < 1e-12,
      max(r["factor"] for r in _factors))
check("and the README quotes the factor table, row for row",
      all(line in readme for line in T.factor_markdown(_factors).splitlines() if line.startswith("|")),
      T.factor_markdown(_factors).splitlines()[2:3])

# the flank: the contact stress, and the three things that decide it
_flank = F.flank_rows()
_by_station = {(r["stage"], r["station"]): r for r in _flank}
_r1, _r2 = T.pitch_radius(0.002, 12), T.pitch_radius(0.002, 36)
_phi = T.PRESSURE_ANGLE
check("the pitch point's radii of curvature are r sin(phi) on both members, and its stress is the "
      "closed form on those two radii",
      abs(_by_station[("12:36", "pitch point")]["stress_mpa"]
          - F.contact_stress_pa(500.0, 0.010, _r1 * math.sin(_phi), _r2 * math.sin(_phi)) / 1e6) < 1e-9,
      _by_station[("12:36", "pitch point")]["stress_mpa"])
check("the contact stress goes as the square root of the load and the inverse square root of the face",
      abs(F.contact_stress_pa(2000.0, 0.010, 0.004, 0.012)
          / F.contact_stress_pa(500.0, 0.010, 0.004, 0.012) - 2.0) < 1e-12
      and abs(F.contact_stress_pa(500.0, 0.040, 0.004, 0.012)
              / F.contact_stress_pa(500.0, 0.010, 0.004, 0.012) - 0.5) < 1e-12)
_u_start, _u_end, _u_pitch = F.path_limits(0.002, 12, 36)
_rb1 = T.pitch_radius(0.002, 12) * math.cos(_phi)
check("the HPSTC radius this module computes is the one the root section already computes",
      abs(math.sqrt(_rb1 ** 2 + (_u_start + math.pi * 0.002 * math.cos(_phi)) ** 2)
          - T.hpstc_radii(0.002, 12, 36)[0]) < 1e-12,
      (math.sqrt(_rb1 ** 2 + (_u_start + math.pi * 0.002 * math.cos(_phi)) ** 2),
       T.hpstc_radii(0.002, 12, 36)[0]))
check("the peak finite contact stress is at the LPSTC, not at the pitch point and not at the tip",
      _by_station[("12:36", "LPSTC")]["stress_mpa"]
      > _by_station[("12:36", "pitch point")]["stress_mpa"]
      > _by_station[("12:36", "end, pinion tip")]["stress_mpa"],
      [(k[1], v["stress_mpa"]) for k, v in _by_station.items() if k[0] == "12:36"])
check("the 12-tooth pinion's contact begins at its base circle, so that station has no finite "
      "Hertz stress at all",
      _by_station[("12:36", "start, pinion root")]["stress_mpa"] == float("inf")
      and _by_station[("20:50", "start, pinion root")]["stress_mpa"] < float("inf"))
_sweep = F.share_sweep_rows()
check("the two-pair share moves the stations where two pairs are in contact and leaves the "
      "single-pair stations exactly alone",
      len({r["lpstc_mpa"] for r in _sweep}) == 1 and len({r["pitch_mpa"] for r in _sweep}) == 1
      and abs(_sweep[-1]["end_mpa"] / _sweep[0]["end_mpa"]
              - math.sqrt(_sweep[-1]["share"] / _sweep[0]["share"])) < 1e-9,
      [(r["share"], r["lpstc_mpa"], r["end_mpa"]) for r in _sweep])
_mat = F.flank_material_rows(rows=_flank)
check("contact rules out the steel bending allowed: the through-hardened band's top is below the "
      "worst contact stress and the case covers it",
      _mat[0]["sf_high"] < 1.0 < _mat[1]["sf_low"], [(r["band"], r["sf_low"], r["sf_high"]) for r in _mat])



def _material_table_is_the_factor_table_inverted():
    """The allowable each member would need, and which supplied steel band covers it.

    Two things have to hold for the section to be the factor section turned round rather than a second
    opinion: at a safety factor of 1.0 the requirement is that section's own worst stress, and the
    pinion's shift buys the same fraction here that it buys there - a multiplier cannot change a ratio.
    """
    from gearlab import train as T
    factors = T.factor_rows()
    worst = max(factors, key=lambda r: r["worst_stress_mpa"])
    rows = T.material_rows()
    plain = [r for r in rows if r["safety_factor"] == 1.0][0]
    # the control: no safety factor is the factor section's own worst row, to the last bit
    assert abs(plain["stress_mpa"] - worst["worst_stress_mpa"]) < 1e-9
    assert plain["fillet"] == worst["fillet"] and plain["dynamic"] == worst["dynamic"]
    # and the requirement is that stress times the factor, row by row
    for r in rows:
        assert abs(r["required_mpa"] - r["stress_mpa"] * r["safety_factor"]) < 1e-9
    # the shift's gain is the load-sharing section's own, not a second number
    share = T.load_share_rows()
    stage = [r for r in share if r["stage"] == plain["stage"]]
    base = [r for r in stage if r["member"] == "pinion"][0]["stress_hpstc_mpa"]
    shifted = [r for r in stage if r["member"] == "pinion, shifted"][0]["stress_hpstc_mpa"]
    assert abs(plain["shift_ratio"] - shifted / base) < 1e-12
    assert 0.15 < (1.0 - plain["shift_ratio"]) < 0.25, plain["shift_ratio"]
    # the through-hardened floor covers a factor of 1.5 and not 2.0: the table says something
    by_sf = {r["safety_factor"]: r for r in rows}
    assert by_sf[1.5]["bands"][0]["covers"] is True
    assert by_sf[2.0]["bands"][0]["covers"] is False
    assert all(r["bands"][1]["covers"] for r in rows)
    # and the README quotes the table it prints
    assert T.material_markdown(rows) in readme
    return True


# --- the error the load makes, which no tolerance removes --------------------------------
_lt = T.loaded_te_rows()
check("the loaded error vanishes with the load, so it is not a tolerance",
      T.loaded_te_rows(load_n=0.0)[0]["output_deg"] == 0.0
      and T.loaded_te_rows(load_n=0.0)[0]["te_um"] == 0.0,
      T.loaded_te_rows(load_n=0.0)[0]["te_um"])
check("and it is linear in the load, which a tolerance is not",
      abs(T.loaded_te_rows(load_n=1000.0)[1]["te_um"]
          - 2.0 * T.loaded_te_rows(load_n=500.0)[1]["te_um"]) < 1e-12,
      (T.loaded_te_rows(load_n=1000.0)[1]["te_um"], _lt[1]["te_um"]))
check("and inversely proportional to the tooth's stiffness",
      abs(_lt[0]["te_um"] * 8.0 - _lt[2]["te_um"] * 20.0) < 1e-9,
      (_lt[0]["te_um"] * 8.0, _lt[2]["te_um"] * 20.0))
check("the error is F/(2k) per mesh, which is the flank table's two-pair share",
      abs(_lt[1]["te_um"] - 1e6 * 500.0 / (2.0 * _lt[1]["k_mesh_n_per_m"])) < 1e-12,
      _lt[1]["te_um"])
check("the cantilever this file uses for the root stress is far too stiff to give this number",
      all(T.tooth_cantilever_stiffness(0.002, z, m) > 20.0 * 1.4e10 for z, m in T.REFERENCE),
      [round(T.tooth_cantilever_stiffness(0.002, z, m) / 1e9, 1) for z, m in T.REFERENCE])
for _line in T.loaded_te_markdown(_lt).splitlines():
    if _line.startswith("|"):
        check("the README quotes the loaded-error table", _line in open(os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "README.md")).read(), _line)

check("the material table is the factor table inverted, row for row",
      _material_table_is_the_factor_table_inverted())

pv = F.pv_rows()
check("the pitch point is where the teeth roll, so it does not slide and its PV is zero",
      all(r["sliding_m_s"] == 0.0 and r["pv_mpa_m_s"] == 0.0
          for r in pv if r["station"] == "pitch point"))
_one = [r for r in pv if r["stage"] == "12:36" and r["station"] == "LPSTC"][0]
_w1 = 2.0 * math.pi * F.PV_SPEED_RPM / 60.0
check("the sliding speed is (w1 + w2) times the distance from the pitch point",
      abs(_one["sliding_m_s"] - (_w1 + _w1 * 12.0 / 36.0) * abs(_one["s_mm"]) / 1000.0) < 1e-12,
      _one)
check("PV peaks at an end of the path in every stage, not at the station the stress peaks at",
      all(max([r for r in pv if r["stage"] == st and math.isfinite(r["pv_mpa_m_s"])],
              key=lambda r: r["pv_mpa_m_s"])["station"].split(",")[0] in ("start", "end")
          for st in ("12:36", "15:60", "20:50")))
_stress_peak = max([r for r in pv if math.isfinite(r["stress_mpa"])], key=lambda r: r["stress_mpa"])
_pv_peak = max([r for r in pv if math.isfinite(r["pv_mpa_m_s"])], key=lambda r: r["pv_mpa_m_s"])
check("the station with the worst PV is not the station with the worst stress",
      (_stress_peak["stage"], _stress_peak["station"]) != (_pv_peak["stage"], _pv_peak["station"]),
      (_stress_peak["station"], _pv_peak["station"]))
_fast = F.pv_rows(speed_rpm=2.0 * F.PV_SPEED_RPM)
check("PV is linear in the speed",
      all(abs(b["pv_mpa_m_s"] / a["pv_mpa_m_s"] - 2.0) < 1e-12
          for a, b in zip(pv, _fast) if math.isfinite(a["pv_mpa_m_s"]) and a["pv_mpa_m_s"] > 0.0))
_heavy = F.pv_rows(load_n=4.0 * 500.0)
check("PV grows as the square root of the load, because the stress does",
      all(abs(b["pv_mpa_m_s"] / a["pv_mpa_m_s"] - 2.0) < 1e-9
          for a, b in zip(pv, _heavy) if math.isfinite(a["pv_mpa_m_s"]) and a["pv_mpa_m_s"] > 0.0))

#: every count of checks the README states has to be this file's count. The old check looked for the
#: one string it knew about, which let a second, stale count sit in the Layout section - "99 checks"
#: against the 103 this file runs - and pass. A number the code can produce is not retyped anywhere.
import re as _re
_quoted = [int(m) for m in _re.findall(r"(\d+) checks", readme)]
check("every count of checks the README states is the number this file runs",
      bool(_quoted) and all(q == ran[0] + 1 for q in _quoted), _quoted)

print("\nall %d checks passed" % ran[0])
