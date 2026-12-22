"""-O g, the origin of the forecast report (forecast_at_origin, drvec.c), and
BUG-68, the rolling evaluation cut at each origin (rolling_eval), against the
oracle's files (tests/data/oracle, SOURCE; drvec C 0.14, atsw-gui e964abd):

  ew45     mink-muskrat 2 1 1 -case 2 -f 4 -estwin 45
  ew45o46  ... -O 46        the window's end, named: the same report
  ew45o51  ... -O 51        an origin inside the evaluation
  ew45end  ... -O -1        tracking: the window's parameters, the last datum
  ew40     mink-muskrat 2 1 1 -case 2 -f 3 -estwin 40

q = 1: with a moving average the recursion reads the residuals, which is where
the origin and BUG-68 show (the q = 0 cases of test_forecast.py do not move).
The checks of the C's battery (tests/run_tests.sh, 8e) are here too, on the
.pre route. The files are compared as in test_forecast.py -- the .out whole,
fuf's FORECAST REPORT included, byte for byte on the oracle's platform, to
1e-3 relative elsewhere (the table at its own tier, test_fuf_report.py); the
first line of the .forecast and the .recursive names the program and is not
compared."""
import io
import os
import shutil

import numpy as np
import pytest

from conftest import EXACT, FIXTURES, PRE, STRICT, on_the_wall
from oracle import golden_filter, out_text, wall_wald, without_fuf_report
from test_forecast import _close

import drvec
from drvec.cli import run

MM = ["mmpre.muskrat.pre", "mmpre.mink.pre"]
CASES = {
    "ew45": dict(forecast=4, estwin=45),
    "ew45o46": dict(forecast=4, estwin=45, origin=46),
    "ew45o51": dict(forecast=4, estwin=45, origin=51),
    "ew45end": dict(forecast=4, estwin=45, origin=-1),
    "ew40": dict(forecast=3, estwin=40),
    # not in the oracle: the fits without a window
    "plain": dict(forecast=4),
    "end": dict(forecast=4, origin=-1),
}
ORACLE = [k for k in CASES if k.startswith("ew")]
_FITS = {}


def _fit(label):
    if label not in _FITS:
        _FITS[label] = drvec.fit(PRE, 2, 1, 1, case=2, **CASES[label])
    return _FITS[label]


def _body(text):
    """<base>.forecast from its first series on: the C battery's fcbody."""
    return text[text.index("Series 1"):]


# --------------------------------------------------------------------------- #
#  Against the C                                                               #
# --------------------------------------------------------------------------- #

def _one_trajectory(label):
    """The fit on the first 45 observations with q = 1 is ONE trajectory of
    the search, and off the oracle's platform it ends at another optimum:
    macOS and Windows give 13.4676 where Linux x86_64 and the C give 13.3739
    for muskrat one step ahead (s.e. 0.2212 against 0.2070). That is a fit
    1e-3 cannot hold, so the comparison with the C's numbers is skipped there
    as conftest's `fragile` cases are. What -O and BUG-68 PROMISE does not
    depend on the optimum, and the tests below this block check it on every
    platform. The window of 40 (`ew40`) held its tolerance everywhere until
    the exact likelihood (2026-12-22): it ends on the MA wall too, and CI's
    macOS moves it (conftest.WALL)."""
    if not EXACT and label.startswith("ew45"):
        pytest.skip("replays one trajectory: the window-45 fit with q = 1 ends "
                    "at another optimum off the oracle's platform")
    on_the_wall(label)


@pytest.mark.parametrize("label", ORACLE)
def test_the_out_file(label):
    _one_trajectory(label)
    mine = golden_filter(_fit(label).out_text(label))
    theirs = golden_filter(out_text(label + ".out"))
    if STRICT:
        assert wall_wald(mine) == wall_wald(theirs)
    else:
        assert len(mine.splitlines()) == len(theirs.splitlines())
        sec = lambda t: without_fuf_report(  # noqa: E731
            t.split("  Forecast\n")[1].split("one-step self-check")[1])
        _close(sec(mine).split("\n", 1)[1], sec(theirs).split("\n", 1)[1])


@pytest.mark.parametrize("label", ORACLE)
def test_the_forecast_file(label):
    _one_trajectory(label)
    mine = _fit(label).forecast_text(label).split("\n", 1)[1]
    theirs = out_text(label + ".forecast").split("\n", 1)[1]
    if EXACT:
        assert mine == theirs
    else:
        _close(mine, theirs)


@pytest.mark.parametrize("label", ORACLE)
def test_the_recursive_file(label):
    _one_trajectory(label)
    mine = _fit(label).recursive_text().split("\n", 1)[1]
    theirs = out_text(label + ".recursive").split("\n", 1)[1]
    if EXACT:
        assert mine == theirs
    else:
        _close(mine, theirs)


def test_the_evaluation_summary():
    """The C's RMSE after BUG-68 (engines/drvec/docs/BUGS.md; before it they
    were 0.3351, 0.4525, 0.5901, 0.7335 and 0.3242, 0.5470, 0.5817, 0.5257) and
    with the exact likelihood (before 2026-12-22, the xi truncated: 0.354139,
    0.525615, 0.707520, 0.862541 and 0.344890, 0.555570, 0.581797, 0.510182)."""
    _one_trajectory("ew45")
    block = _fit("ew45").out_text("ew45").split("=== Rolling-origin evaluation")[1]
    rmse = {}
    for line in block.splitlines():
        t = line.split()
        if len(t) == 5 and t[1] in ("muskrat", "mink"):
            rmse.setdefault(t[1], []).append(float(t[3]))
    tol = 5e-7 if EXACT else 1e-3
    assert rmse["muskrat"] == pytest.approx([0.357818, 0.534108, 0.700922, 0.839016], abs=tol)
    assert rmse["mink"] == pytest.approx([0.330017, 0.524487, 0.549745, 0.487623], abs=tol)
    assert "13 origins, 45..57" in block


# --------------------------------------------------------------------------- #
#  -O g                                                                        #
# --------------------------------------------------------------------------- #

def test_the_end_of_the_data_without_a_window_is_the_plain_forecast():
    """-O -1 without -estwin: the origin is the end of the estimation sample."""
    assert _body(_fit("end").forecast_text("x")) == _body(_fit("plain").forecast_text("x"))
    assert _fit("end").out_text("x") == _fit("plain").out_text("x")


def test_the_window_end_named_is_the_forecast_without_an_origin():
    """-estwin 45 -O 46: observation 46 of the input is row 45 of nabla Y."""
    assert _body(_fit("ew45o46").forecast_text("x")) == _body(_fit("ew45").forecast_text("x"))


@pytest.mark.parametrize("label", ["ew45o46", "ew45o51", "ew45end"])
def test_the_origin_leaves_the_evaluation_untouched(label):
    assert _fit(label).recursive_text() == _fit("ew45").recursive_text()
    ev = lambda r: r.out_text("x").split("=== Rolling-origin evaluation")[1]  # noqa: E731
    assert ev(_fit(label)) == ev(_fit("ew45"))


def test_tracking():
    """-estwin 45 -O -1: the report leaves from the last datum (1911, the
    first forecast is 1912's), the scale is the WINDOW's (the one-step s.e. is
    the one from the window's end) and the path is another."""
    win, trk = _fit("ew45").forecasts(), _fit("ew45end").forecasts()
    assert win.dates[0] == (1896, 1) and trk.dates[0] == (1912, 1)
    text = _fit("ew45end").forecast_text("x")
    assert "\n  1912 " in text and "\n  1896 " not in text
    assert np.array_equal(trk.se[0], win.se[0])
    assert np.array_equal(trk.model_se, win.model_se)
    assert not np.allclose(trk.level[0], win.level[0], atol=1e-3)
    # the parameters and sigma2 are the estimation's: the fit is the same
    assert _fit("ew45end").x == _fit("ew45").x
    assert _fit("ew45end").sigma2 == _fit("ew45").sigma2


def test_the_origin_of_the_accessor():
    """FitResult.forecasts(origin=g) is fit(origin=g)'s report; 0 is the end
    of the estimation sample whatever the fit was asked."""
    res = _fit("ew45")
    for label, g in (("ew45o46", 46), ("ew45o51", 51), ("ew45end", -1)):
        a, b = res.forecasts(origin=g), _fit(label).forecasts()
        assert a.dates == b.dates and np.array_equal(a.level, b.level)
        assert np.array_equal(a.se, b.se)
    assert np.array_equal(_fit("ew45end").forecasts(origin=0).level, res.forecasts().level)
    assert res.origin == 0 and _fit("ew45end").origin == -1


def test_an_origin_outside_the_data():
    """Inside 11..nobs_raw (62 here), as the C: the .out says so and there is
    no <base>.forecast; -estwin's evaluation is still written."""
    for g in (10, 63, 5000):
        res = drvec.fit(PRE, 2, 0, 1, case=2, forecast=4, estwin=50, origin=g)
        out = res.out_text("x")
        assert ("\n(-O %d: no forecast from that origin; it must be inside 11..62)\n" % g) in out
        assert "one-step self-check" not in out
        assert res.forecast_text("x") is None
        assert res.recursive_text() == drvec.fit(
            PRE, 2, 0, 1, case=2, forecast=4, estwin=50).recursive_text()
        with pytest.raises(ValueError, match="no forecast from that origin"):
            res.forecasts()
    for g in (11, 62):
        assert drvec.fit(PRE, 2, 0, 1, case=2, forecast=2, origin=g).forecast_text("x")


def test_refusals():
    with pytest.raises(ValueError, match="-O needs a horizon: give -f H"):
        drvec.fit(PRE, 2, 0, 1, case=2, origin=-1)
    with pytest.raises(ValueError, match="-O needs an observation number"):
        drvec.fit(PRE, 2, 0, 1, case=2, forecast=4, origin=-2)


# --------------------------------------------------------------------------- #
#  The command line                                                            #
# --------------------------------------------------------------------------- #

@pytest.fixture
def scratch(tmp_path, monkeypatch):
    for f in MM:
        shutil.copy(os.path.join(FIXTURES, f), tmp_path)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _err(args):
    out, err = io.StringIO(), io.StringIO()
    rc = run(args, out=out, err=err)
    return rc, out.getvalue(), err.getvalue()


@pytest.mark.parametrize("args,code,msg", [
    (["2", "1", "1", "-case", "2", "-O", "-1"], 2, "ERROR: -O needs a horizon: give -f H\n"),
    (["2", "1", "1", "-case", "2", "-f", "4", "-O", "0"], 1,
     "-O needs an observation number >= 1, or -1 for the end of the data, got `0'"),
    (["2", "1", "1", "-case", "2", "-f", "4", "-O", "-2"], 1,
     "-O needs an observation number >= 1, or -1 for the end of the data, got `-2'"),
    (["2", "1", "1", "-case", "2", "-f", "4", "-O", "x"], 1, "got `x'"),
    (["2", "1", "1", "-case", "2", "-f", "4", "-O"], 1, "-O needs g"),
    (["2", "1", "1", "-case", "2", "-f", "4", "-O", "-1", "-lrtest"], 2,
     "-f and -estwin act on a single fit"),
])
def test_the_command_line_checks(args, code, msg):
    rc, _out, err = _err(MM + args)
    assert rc == code and msg in err, err


def test_usage_lists_the_option():
    rc, out, _ = _err(["-h"])
    assert rc == 0 and "  -O g           the ORIGIN of the forecast report" in out
    assert "-estwin E" in out.split("Every option")[1] and "-O g" in out.split("Every option")[1]


def test_end_to_end(scratch):
    """drvec-py ... 2 1 1 -case 2 -f 4 -estwin 45 -O -1 -name ew45end: the
    three files, as the oracle's."""
    rc, out, err = _err(MM + "2 1 1 -case 2 -f 4 -estwin 45 -O -1 -name ew45end".split())
    assert rc == 0, err
    assert "Forecasts written to ew45end.forecast" in out
    _one_trajectory("ew45end")
    mine = golden_filter((scratch / "ew45end.out").read_text())
    theirs = golden_filter(out_text("ew45end.out"))
    pairs = [((scratch / ("ew45end" + e)).read_text().split("\n", 1)[1],
              out_text("ew45end" + e).split("\n", 1)[1]) for e in (".forecast", ".recursive")]
    if STRICT:
        assert wall_wald(mine) == wall_wald(theirs)
    else:
        assert len(mine.splitlines()) == len(theirs.splitlines())
    for a, b in pairs:
        if EXACT:
            assert a == b
        else:
            _close(a, b)


def test_an_origin_beyond_the_data_writes_no_forecast_file(scratch):
    rc, out, err = _err(MM + "2 0 1 -case 2 -f 4 -O 5000 -name far".split())
    assert rc == 0, err
    assert "no forecast from that origin" in (scratch / "far.out").read_text()
    assert not (scratch / "far.forecast").exists()
    assert "Forecasts written" not in out


# --------------------------------------------------------------------------- #
#  BUG-68                                                                      #
# --------------------------------------------------------------------------- #

def _row(text, origin, h, name):
    for line in text.splitlines():
        t = line.split(",")
        if t[:3] == [str(origin), str(h), name]:
            return float(t[3]), float(t[4])
    raise AssertionError((origin, h, name))


def test_the_last_datum_does_not_move_an_earlier_forecast(tmp_path):
    """bugs/drvec-c-eval-future, its first sign: with only the LAST datum
    changed, the parameters (the window 1..45 is the same) and every forecast
    whose origin and target come before it are the same numbers. Before the
    fix the forecast from origin 45, 17 periods earlier, moved."""
    files = []
    for f in MM:
        lines = open(os.path.join(FIXTURES, f)).read().split("\n")
        k = max(i for i, l in enumerate(lines) if l.strip())
        lines[k] = "%.10f" % (float(lines[k]) + 1.0)
        (tmp_path / f).write_text("\n".join(lines))
        files.append(str(tmp_path / f))
    res = drvec.fit(files, 2, 1, 1, case=2, forecast=4, estwin=45)
    assert res.x == _fit("ew45").x
    mine, ref = res.recursive_text().splitlines(), _fit("ew45").recursive_text().splitlines()
    assert len(mine) == len(ref)
    moved = [a for a, b in zip(mine, ref) if a != b]
    # origins 45..57, h = 1..4: the last datum (row 61 of nabla Y) is the
    # target of origin 57 at h = 4 alone, and only its ACTUAL moves
    assert [m.split(",")[:2] for m in moved] == [["57", "4"], ["57", "4"]]
    for name in ("muskrat", "mink"):
        assert _row("\n".join(mine), 57, 4, name)[1] == _row("\n".join(ref), 57, 4, name)[1]
        assert _row("\n".join(mine), 45, 1, name) == _row("\n".join(ref), 45, 1, name)


def test_the_evaluation_and_the_report_agree_at_every_origin():
    """Its second sign: the evaluation's forecast from an origin is the
    program's own forecast from that origin. Row 50 of <base>.recursive is
    -O 51's report (observation 51 of the input is row 50 after the
    difference), and row 45 the report from the window's end."""
    rec = _fit("ew45").recursive_text()
    for label, o in (("ew45", 45), ("ew45o51", 50)):
        fc = _fit(label).forecasts()
        for h in range(1, 5):
            for i, name in enumerate(("muskrat", "mink")):
                assert "%.10f" % fc.level[h - 1][i] == "%.10f" % _row(rec, o, h, name)[1]
    # and to the digits of <base>.forecast, as the C's battery reads it
    line = _body(_fit("ew45o51").forecast_text("x")).splitlines()[2]
    assert "%.6f" % _row(rec, 50, 1, "muskrat")[1] == line.split()[1]
