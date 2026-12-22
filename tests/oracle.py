"""Readers of the oracle's outputs and of the captured goldens (data/golden)."""
import json
import os
import re

from conftest import DATA

GOLDEN = os.path.join(DATA, "golden")
ORACLE = os.path.join(DATA, "oracle")


def est_pairs(run):
    """[(start, logelf, sigma2, ifault, x_final)] in the C's call order."""
    out = []
    lines = open(os.path.join(GOLDEN, f"{run}.est.txt")).read().splitlines()
    for a, b in zip(lines[0::2], lines[1::2]):
        assert a.startswith("START") and b.startswith("EST")
        start = [float(v) for v in a.split(" x= ")[1].split()]
        hd, xe = b.split(" x= ")
        f = dict(kv.split("=") for kv in hd.split()[1:])
        out.append((start, float(f["logelf"]), float(f["sigma2"]), int(f["ifault"]),
                    [float(v) for v in xe.split()]))
    return out


def specs(run):
    return json.load(open(os.path.join(GOLDEN, "specs.json")))[run]


def out_text(name):
    return open(os.path.join(ORACLE, name)).read()


_ROW = re.compile(r"^  (\S.*?)\s{2,}(-?\d+\.\d+)\s+(-?\d+\.\d+|-)\s+(\S+)\s+(\S+)")


def param_table(text):
    """{label: (estimate, se or None)} from 'Estimated Parameters'."""
    body = text.split("Estimated Parameters and Standard Deviations")[1]
    body = body.split("Signif. codes")[0]
    out = {}
    for line in body.splitlines():
        m = _ROW.match(line)
        if m:
            out[m.group(1).strip()] = (float(m.group(2)),
                                       None if m.group(3) == "-" else float(m.group(3)))
    return out


def number_after(text, key):
    m = re.search(re.escape(key) + r"\s*(-?\d+\.\d+(?:e[-+]\d+)?)", text)
    return float(m.group(1))


def boot_rows(name="rankboot.boot"):
    rows = []
    for line in open(os.path.join(ORACLE, name)):
        if line[0].isdigit():
            h0, rep, st, lr = line.strip().split(",")
            rows.append((int(h0), int(rep), st, float(lr) if lr else None))
    return rows


_DROP = [re.compile(r"^DRVEC .* EML Estimation"), re.compile(r"^Program  *: DRVEC"),
         re.compile(r"^# drvec .* -bootstrap ")]


def golden_filter(text):
    """tools/golden.sh's hash_of filter: the version banner lines dropped and any
    /tmp path removed; everything else counts."""
    out = []
    for line in text.split("\n"):
        if any(p.search(line) for p in _DROP):
            continue
        out.append(re.sub(r"/tmp/[^ ]*", "", line))
    return "\n".join(out)


_HUGE_WALD = re.compile(r"(Wald chi2\(\d+\) = )(\d{7,}\.\d+)")


def wall_wald(text):
    """A Wald statistic of 1e6 or more has a near-singular covariance (an MA
    root on the invertibility wall): its last printed digits are rounding, and
    two Linux x86_64 machines print them differently (CI's ubuntu-24.04 and
    the oracle's, 2026-12-22: 954639370.9938 and .9970, ew45's Theta(1)).
    Such statistics are compared to 9 significant digits; nothing else moves."""
    return _HUGE_WALD.sub(lambda m: m.group(1) + "%.8e" % float(m.group(2)), text)


_FUF = re.compile(r"\nFORECAST REPORT: \n(?:.*\n)*? \+-+\+\n(?:.*\n)*? \+-+\+\n"
                  r"(?:.*\n)*? \+-+\+\n")


def fuf_reports(text):
    """fuf's FORECAST REPORT blocks of a .out, one per series, in the file's
    order: the table -f H writes after its own since drvec C 0.14 (atsw-gui
    90470f3, write_fuf_report; the port's forecast.fuf_report). Each block
    runs from its title to the third border line of its table."""
    return _FUF.findall(text)


def without_fuf_report(text):
    """A .out without fuf's FORECAST REPORT blocks: what a drvec C 0.13 writes
    for a -f run. The oracle's -f files are 0.14's on this point (SOURCE) and
    the port writes the table, so the port's comparisons take the files
    WHOLE; this is for the bundled C, vendored from 0.13 (test_bundled.py),
    and for the tolerance tier, which compares the table on its own
    (test_fuf_report.py)."""
    return _FUF.sub("", text)


def fuf_rows(block):
    """A FORECAST REPORT block -> (name, origin, H, observed, forecast): the
    two lists of rows, each (date, [seven fields]), a field a float or None
    for a dash. The columns: LEVEL value and s.d., period variation and s.d.,
    annual variation and s.d., ERR."""
    lines = block.split("\n")
    name = [l for l in lines if l.startswith("VARIABLE NAME: ")][0].split(": ", 1)[1]
    origin = [l for l in lines if l.startswith("FORECAST ORIGIN :")][0].split(":")[1].strip()
    H = int([l for l in lines if l.startswith("LEAD TIME")][0].split(":")[1])
    obs, fc = [], []
    for l in lines:
        t = l.split()
        if len(t) != 8 or t[0] in ("|", "+"):
            continue
        row = (t[0], [None if v == "-" else float(v) for v in t[1:]])
        (obs if row[1][1] is None else fc).append(row)
    return name, origin, H, obs, fc
