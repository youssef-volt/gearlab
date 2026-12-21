"""Every check this repository runs. No pytest: `python3 tests/test_gearlab.py`."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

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
check("the README states the number of checks this file runs",
      ("%d checks" % (ran[0] + 1)) in readme, ran[0] + 1)

print("\nall %d checks passed" % ran[0])
