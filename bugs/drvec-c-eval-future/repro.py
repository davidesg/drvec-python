"""C defect and its port, FIXED: atsw-gui BUG-68 (engines/drvec/docs/BUGS.md),
inherited from the C and fixed with it (C: atsw-gui 82151d2, main e964abd,
drvec C 0.14; port: 2026-11-29). Found on 2026-11-29 in the C, while adding
-O g: at the end of the window two forecasts of the same program disagreed
(13.447 in <base>.recursive, 13.374 in <base>.forecast).

What it was: the rolling evaluation (-estwin E -f H; forecast.rolling_eval)
estimates once on 1..E, holds the parameters and forecasts from every origin
E..n-H. The recursion needs the residuals up to the origin, and they came
from ONE pass of elf over the WHOLE sample. elf's residual at t is the
expectation of the shock given all the data it is handed, so the residual at
each origin had seen the observations the forecast was about to be scored
against: the published errors were too small (mink-muskrat, 2 1 1 -case 2
-f 4 -estwin 45: muskrat's RMSE 0.3351, 0.4525, 0.5901, 0.7335 at h = 1..4
where the cut sample gives 0.3541, 0.5256, 0.7075, 0.8625). Only with a
moving average: at q = 0 the recursion reads no residual.

Now Ybar and the residuals are rebuilt at each origin on 1..o, with the
parameters held: one elf per origin.

Two signs, on mink-muskrat (2 1 1 -case 2 -f 4 -estwin 45), as the C's own
repro reads them (engines/drvec/tests/repro/eval_future.py):
  1. changing only the LAST datum moves the forecast from origin 45, although
     the parameters come from 1..45 and the origin is 17 periods earlier;
  2. the forecast from origin 45 in <base>.recursive is not the forecast the
     program itself prints from the end of the window (<base>.forecast).

This repro runs the port and, when one is found, a drvec C (DRVEC_BIN, the
bundled binary, the PATH or an ATSW install: c_engine.candidates(), whatever
its version). drvec C 0.13 -- the port's bundled binary, csrc/ at atsw-gui
800a540 -- still has the defect; 0.14 (e964abd) does not.

    python3 bugs/drvec-c-eval-future/repro.py   # exits 1 while open, 2 without drvec C
"""
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src"))
FIX = os.path.join(ROOT, "tests", "data", "fixtures")
NAMES = ["mmpre.muskrat.pre", "mmpre.mink.pre"]
ARGS = ["2", "1", "1", "-case", "2", "-f", "4", "-estwin", "45"]

import drvec                                                     # noqa: E402
from drvec import c_engine                                       # noqa: E402


def write_inputs(folder):
    """The fixtures, and a copy with only the LAST datum of each changed."""
    sets = {}
    for tag in ("orig", "last"):
        d = os.path.join(folder, tag)
        os.makedirs(d)
        for f in NAMES:
            lines = open(os.path.join(FIX, f)).read().split("\n")
            if tag == "last":
                k = max(i for i, l in enumerate(lines) if l.strip())
                lines[k] = "%.10f" % (float(lines[k]) + 1.0)
            with open(os.path.join(d, f), "w") as fh:
                fh.write("\n".join(lines))
        sets[tag] = d
    return sets


def origin45(recursive):
    for line in recursive.splitlines():
        t = line.strip().split(",")
        if t[:3] == ["45", "1", "muskrat"]:
            return float(t[4])
    return float("nan")


def from_the_window(forecast):
    block = forecast.split("Series 1")[1]
    return float(re.findall(r"^\s*\d{4}\s+([\d.]+)", block, re.M)[0])


def signs(who, o, l, v):
    print("%s: forecast of muskrat from origin 45, h = 1" % who)
    print("    in <base>.recursive                       : %.10f" % o)
    print("    the same, with only the LAST datum changed: %.10f" % l)
    print("    the program's own forecast from the window: %.6f" % v)
    bad = []
    if not abs(o - l) <= 1e-9:
        bad.append("the last datum moves the forecast from origin 45")
    if not abs(o - v) <= 1e-5:
        bad.append("the evaluation and the forecast disagree at the same origin")
    print("    " + ("OPEN: " + "; ".join(bad) if bad else "fixed"))
    return bool(bad)


open_ = []
with tempfile.TemporaryDirectory() as t:
    sets = write_inputs(t)
    res = {tag: drvec.fit([os.path.join(d, f) for f in NAMES], 2, 1, 1, case=2,
                          forecast=4, estwin=45) for tag, d in sets.items()}
    if signs("port", origin45(res["orig"].recursive_text()),
             origin45(res["last"].recursive_text()),
             from_the_window(res["orig"].forecast_text("r"))):
        open_.append("port")
    cands = [p for _src, p in c_engine.candidates() if os.path.isfile(p)]
    if cands:
        binary = cands[0]
        for d in sets.values():
            subprocess.run([binary] + NAMES + ARGS + ["-name", "r"], cwd=d,
                           capture_output=True, timeout=900)
        rd = lambda tag, ext: open(os.path.join(sets[tag], "r." + ext),   # noqa: E731
                                   errors="replace").read()
        try:
            version = c_engine.banner_version(binary)
        except c_engine.CEngineUnavailable:
            version = "?"
        if signs("C %s (%s)" % (version, binary), origin45(rd("orig", "recursive")),
                 origin45(rd("last", "recursive")), from_the_window(rd("orig", "forecast"))):
            open_.append("C")
    else:
        print("C   : no drvec C found (c_engine.candidates(); DRVEC_BIN names one)")
        sys.exit(1 if open_ else 2)
print("the evaluation uses nothing later than each origin:",
      "OPEN in " + " and ".join(open_) if open_ else "fixed")
sys.exit(1 if open_ else 0)
