"""fuf's FORECAST REPORT in the .out (write_fuf_report, drvec C 0.14, atsw-gui
90470f3; the port's forecast.fuf_report, docs/PORT.md §15): after -f H's own
table, one table per series with the last H + 1 observations, their period
and annual variation and their one-step error (ERR), then the H forecasts
with the s.d. of the level and of the two variations.

* AGAINST THE C, on every -f case of the oracle (tests/data/oracle, SOURCE:
  all cut with drvec C 0.14 at e964abd on this point): annual (fc201, fc211,
  fcpre, ewin, dfc, dcpfc, b40), quarterly and in logarithms (e1fc, e1sfc),
  monthly (dfcmon), with deterministic terms (dfc, dfcmon, e1sfc, dcpfc, b40)
  and with a window and an origin (ew45, ew45o46, ew45o51, ew45end, ew40).
  Byte for byte on the oracle's platform; elsewhere the same table to 1e-2
  relative. The window-45 cases replay one trajectory and are skipped off the
  oracle's platform (test_origin._one_trajectory).
* WHAT THE TABLE PROMISES, which needs no golden value and holds on every
  platform: the identities of the C's battery (run_tests.sh 8af) that tie
  the new standard deviations to the band, the scale of the variations
  (100/refactor under a log, 1/refactor otherwise), and ERR under tracking.
"""
import math
import os
import re

import pytest

from conftest import E1, FIXTURES, on_the_wall, PRE, STRICT
from oracle import fuf_reports, fuf_rows, golden_filter, out_text
from test_forecast import _close

import drvec
import test_forecast
import test_m5
import test_origin

# label -> (the fit, the files' frequency, logs?)
CASES = {
    "fc201": (test_forecast._fit, 1, False),
    "fc211": (test_forecast._fit, 1, False),
    "fcpre": (test_forecast._fit, 1, False),
    "ewin": (test_forecast._fit, 1, False),
    "e1fc": (test_forecast._fit, 4, True),
    "dfc": (test_m5._run, 1, False),
    "dfcmon": (test_m5._run, 12, False),
    "e1sfc": (test_m5._run, 4, True),
    "dcpfc": (test_m5._run, 1, False),
    "b40": (test_m5._run, 1, False),
    "ew45": (test_origin._fit, 1, False),
    "ew45o46": (test_origin._fit, 1, False),
    "ew45o51": (test_origin._fit, 1, False),
    "ew45end": (test_origin._fit, 1, False),
    "ew40": (test_origin._fit, 1, False),
}
# the cases whose numbers do not depend on one trajectory: checked everywhere
STABLE = [k for k in CASES if not k.startswith("ew45")]


def _out(label):
    return CASES[label][0](label).out_text(label)


def _blocks(label):
    return fuf_reports(_out(label))


# --------------------------------------------------------------------------- #
#  Against the C                                                               #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("label", list(CASES))
def test_the_table_is_the_cs(label):
    on_the_wall(label)
    test_origin._one_trajectory(label)
    mine = fuf_reports(golden_filter(_out(label)))
    theirs = fuf_reports(golden_filter(out_text(label + ".out")))
    M = CASES[label][0](label).spec.M
    assert len(theirs) == M and len(mine) == M
    if STRICT:
        assert mine == theirs
    else:
        for a, b in zip(mine, theirs):
            _close(a, b, rel=1e-2)


@pytest.mark.parametrize("label", list(CASES))
def test_where_it_goes(label):
    """After -f's own table and its closing note, before -estwin's
    evaluation; nothing else of the .out moves."""
    out = _out(label)
    head, tail = out.split("\nFORECAST REPORT: \n", 1)
    assert head.endswith("    because the two are tied by the cointegrating relation\n")
    last = tail.rsplit(" +" + "-" * 76 + "+\n", 1)[1]
    if "estwin" in label or label.startswith(("ew", "e1fc", "e1sfc")):
        assert last.startswith("\n=== Rolling-origin evaluation (out of sample) ===\n")
    else:
        assert last == ""


# --------------------------------------------------------------------------- #
#  What the table promises                                                     #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("label", list(CASES))
def test_one_table_per_series_and_its_rows(label):
    res = CASES[label][0](label)
    blocks = _blocks(label)
    assert [fuf_rows(b)[0] for b in blocks] == list(res.names)
    H = res.forecast_h
    for b in blocks:
        _name, _origin, lead, obs, fc = fuf_rows(b)
        assert lead == H and len(obs) == H + 1 and len(fc) == H
        # an observation has no s.d., a forecast has no ERR
        assert all(r[1][1] is None and r[1][3] is None and r[1][5] is None for r in obs)
        assert all(r[1][6] is None and r[1][1] is not None and r[1][3] is not None
                   for r in fc)
        # the annual variation: only with a seasonal calendar
        annual = CASES[label][1] > 1
        assert all((r[1][4] is not None) == annual for r in fc)
        assert all((r[1][5] is not None) == annual for r in fc)


@pytest.mark.parametrize("label", list(CASES))
def test_the_identities_with_the_band(label):
    """run_tests.sh 8af: at h = 1 the period variation's error IS the level's;
    while h <= freq the annual one's is too (the datum a year back is
    observed); and a forecast variation is the difference of two levels of
    y* = refactor * BoxCox(z), times the scale. The fixtures' refactor is 1."""
    _fit, freq, logs = CASES[label]
    tr = (lambda z: 100.0 * math.log(z)) if logs else (lambda z: z)
    for b in _blocks(label):
        _name, _origin, _H, obs, fc = fuf_rows(b)
        rows = [r[1] for r in obs + fc]
        k0 = len(obs)
        for h, r in enumerate(rows[k0:], start=1):
            if h == 1:
                assert abs(r[3] - r[1]) <= 1e-4
            if freq > 1 and h <= freq:
                assert abs(r[5] - r[1]) <= 1e-4
            # the printed levels carry four decimals: the tolerance is theirs
            tol = 2e-4 * (max(1.0, 100.0 / min(r[0], rows[k0 + h - 2][0])) if logs else 1.0)
            assert abs(tr(r[0]) - tr(rows[k0 + h - 2][0]) - r[2]) <= tol
            if freq > 1 and k0 + h - 1 - freq >= 0:
                back = rows[k0 + h - 1 - freq][0]
                tol = 2e-4 * (max(1.0, 100.0 / min(r[0], back)) if logs else 1.0)
                assert abs(tr(r[0]) - tr(back) - r[4]) <= tol
        # and the observations' variations are the data's
        for k in range(1, k0):
            assert abs(tr(rows[k][0]) - tr(rows[k - 1][0]) - rows[k][2]) <= (
                2e-4 * (max(1.0, 100.0 / min(rows[k][0], rows[k - 1][0])) if logs else 1.0))


@pytest.mark.parametrize("label", STABLE)
def test_the_levels_are_the_forecast_files(label):
    """The LEVEL column of the forecast rows is <base>.forecast's, and its
    s.d. is the band's in y* units: the file's s.e. where lambda = 1 (the
    Jacobian is 1/refactor), 100 s.e. / level under a log."""
    res = CASES[label][0](label)
    logs = CASES[label][2]
    f = res.forecasts()
    for i, b in enumerate(_blocks(label)):
        fc = fuf_rows(b)[4]
        for h, (_date, r) in enumerate(fc):
            assert "%.4f" % f.level[h][i] == "%.4f" % r[0]
            sd = 100.0 * f.se[h][i] / f.level[h][i] if logs else f.se[h][i]
            assert abs(sd - r[1]) <= 1e-4


def _refactored(tmp_path, files, factor):
    """Copies of the fixtures with their rescaling factor replaced."""
    out = []
    for f in files:
        text = open(f).read()
        new, n = re.subn(r"(?m)^(\s*0\.95) 1\.00?$", r"\1 %s" % factor, text)
        assert n == 1, f
        p = tmp_path / os.path.basename(f)
        p.write_text(new)
        out.append(str(p))
    return out


@pytest.mark.parametrize("files,logs,factor", [(PRE, False, "10.0"), (E1, True, "100.0")])
def test_the_scale(tmp_path, files, logs, factor):
    """The variations and the standard deviations are on y* = refactor *
    BoxCox(z), times 100/refactor under a log (a percentage) and 1/refactor
    otherwise: with a factor that is not 1 they are still the differences of
    BoxCox(level), in per cent under a log, and the level's s.d. is still the
    band's. (No fixture of the oracle has a factor other than 1.)"""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = drvec.fit(_refactored(tmp_path, files, factor), 2, 0, 1, case=2, forecast=3)
    assert [float(v) for v in res.data.refactors] == [float(factor)] * res.spec.M
    f = res.forecasts()
    tr = (lambda z: 100.0 * math.log(z)) if logs else (lambda z: z)
    blocks = fuf_reports(res.out_text("x"))
    assert len(blocks) == res.spec.M
    for i, b in enumerate(blocks):
        _name, _origin, _H, obs, fc = fuf_rows(b)
        rows = [r[1] for r in obs + fc]
        for k in range(1, len(rows)):
            tol = 2e-4 * (max(1.0, 100.0 / min(rows[k][0], rows[k - 1][0])) if logs else 1.0)
            assert abs(tr(rows[k][0]) - tr(rows[k - 1][0]) - rows[k][2]) <= tol
        for h, (_date, r) in enumerate(fc):
            sd = 100.0 * f.se[h][i] / f.level[h][i] if logs else f.se[h][i]
            assert abs(sd - r[1]) <= 1e-4
        # ERR is in the same units: a one-step error of the size of the
        # one-step s.d., whatever the factor
        errs = [abs(r[6]) for r in rows[:len(obs)]]
        assert max(errs) < 6.0 * fc[0][1][1] and max(errs) > 0.0


# --------------------------------------------------------------------------- #
#  ERR, and tracking                                                           #
# --------------------------------------------------------------------------- #

def test_err_is_the_one_step_level_error():
    """ERR is G_0 a_t: the residual itself in the nabla Y2 block, and the
    residual of W minus B2' that of nabla Y2 in Y1 (mink-muskrat: lambda = 1
    and refactor = 1, so the scale is 1)."""
    res = test_forecast._fit("fc211")
    a = res.residuals                               # (n, M): [nabla Y2 ; W]
    B2 = res.beta[:res.spec.M - res.spec.r, :]      # beta = [B2 ; I_r]
    H = res.forecast_h
    blocks = _blocks("fc211")
    for i, b in enumerate(blocks):
        obs = fuf_rows(b)[3]
        for k, (_date, r) in enumerate(obs):
            t = a.shape[0] - H + k - 1              # 0-based row of nabla Y
            e = a[t, i] if i < res.spec.M - res.spec.r else a[t, i] - B2[:, 0] @ a[t, :1]
            assert abs(e - r[6]) <= 5.1e-5


def test_tracking_fills_err_after_the_window():
    """-estwin 45 -O -1: the residuals are those of the data cut at the
    ORIGIN, with the window's parameters, so the observations that arrived
    after the window (1896 on; here the last five, 1907..1911) carry their
    one-step error: numbers, not dashes. It is what a tool downstream reads
    to follow the model. Whatever the optimum: no comparison with the C."""
    win, trk = _blocks("ew45"), _blocks("ew45end")
    for b, name in zip(trk, ("muskrat", "mink")):
        nm, origin, H, obs, fc = fuf_rows(b)
        assert (nm, origin, H) == (name, "1911", 4)
        assert [d for d, _ in obs] == ["1907", "1908", "1909", "1910", "1911"]
        assert all(int(d) > 1895 for d, _ in obs)           # all after the window
        assert all(r[6] is not None and math.isfinite(r[6]) for _, r in obs)
        assert any(abs(r[6]) > 1e-4 for _, r in obs)
        assert [d for d, _ in fc] == ["1912", "1913", "1914", "1915"]
    for b in win:
        _nm, origin, _H, obs, fc = fuf_rows(b)
        assert origin == "1895" and [d for d, _ in obs][-1] == "1895"
        assert all(r[6] is not None for _, r in obs)
        assert [d for d, _ in fc][0] == "1896"
    # the one-step s.d. is the window's in both: the scale is the estimation's
    for a, b in zip(win, trk):
        assert fuf_rows(a)[4][0][1][1] == fuf_rows(b)[4][0][1][1]
    # and -O 46 names the window's end: the same tables
    assert _blocks("ew45o46") == win


def test_a_short_history_writes_the_rows_there_are():
    """An origin with fewer than H observations behind it: the C skips the
    rows before the first observation, and the first observation has no
    variation and no ERR (it is consumed by the difference)."""
    res = drvec.fit(PRE, 2, 0, 1, case=2, forecast=12, origin=11)
    for b in fuf_reports(res.out_text("x")):
        _nm, origin, H, obs, fc = fuf_rows(b)
        assert (origin, H) == ("1860", 12) and len(fc) == 12
        assert [d for d, _ in obs] == [str(y) for y in range(1850, 1861)]
        assert obs[0][1][2] is None and obs[0][1][6] is None
        assert all(r[2] is not None and r[6] is not None for _, r in obs[1:])


def test_no_table_without_a_forecast():
    assert "FORECAST REPORT" not in drvec.fit(PRE, 2, 0, 1, case=2).out_text("x")
    out = drvec.fit(PRE, 2, 0, 1, case=2, forecast=4, origin=5000).out_text("x")
    assert "FORECAST REPORT" not in out and "no forecast from that origin" in out
