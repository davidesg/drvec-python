"""-f H: forecasts in levels, with their theoretical bands; -O g: the origin
of that report; -estwin E: the rolling-origin evaluation that holds the
parameters fitted on 1..E and cuts the data at each origin.

C: `forecast_core` (drvec.c:5935), `forecast_vec` (6456), `rolling_eval`
(5990) and the back-transform `bt_level`/`bt_jac` (1517-1541), loop for loop;
`forecast_at_origin`, BUG-68's `rolling_eval` and `write_fuf_report` (fuf's
FORECAST REPORT, the table per series after -f's own) are drvec C 0.14's
(atsw-gui e964abd), docs/PORT.md §14 and §15.

The recursion runs on Ybar = [nabla Y2 ; W] with the fitted stationary VARMA,
the shocks after the origin at zero; the levels are rebuilt from the origin's
Y2 level (the Y2 block cumulated, then Y1 = W - B2'Y2). The bands come from
the psi weights through the level map G_m (level_error_map), Var(h) = sum of
G_m Sigma G_m'. Levels are handed back in each series' own units, z =
BoxCox^-1((w + det) / refactor), det the series' deterministic component at
that raw observation (bt_det, data.Data.det_path: known over the sample and
the horizon, a step or a trend goes on), and the s.e. by the delta method.
"""
from __future__ import annotations

from .loglik import XITOL

import math


def bt_level(lam, refac, w, det=0.0):
    """w (the system's units) -> z (the series' own units) at a raw
    observation whose deterministic component is det."""
    c = (w + det) / refac
    if abs(lam) < 1.0e-8:
        return math.exp(c)
    if abs(lam - 1.0) < 1.0e-12:
        return c
    if lam * c + 1.0 <= 0.0:
        return float("nan")
    return pow(lam * c + 1.0, 1.0 / lam)


def bt_jac(lam, refac, w, det=0.0):
    """dz/dw at w: the delta-method factor."""
    c = (w + det) / refac
    if abs(lam) < 1.0e-8:
        return math.exp(c) / refac
    if abs(lam - 1.0) < 1.0e-12:
        return 1.0 / refac
    if lam * c + 1.0 <= 0.0:
        return float("nan")
    return pow(lam * c + 1.0, 1.0 / lam - 1.0) / refac


def forecast_core(M, r, p, q, phi, theta, mu, w, a, y2, B2, o, H):
    """drvec.c:5935, from origin o (1-based: the last observation used).
    w, a: (n x M) lists, 0-based rows; y2: the Y2 levels (0-based rows).
    -> (Yb, lev), H x M lists, .inp column order."""
    s = M - r
    Yb = [[0.0] * M for _ in range(H)]
    for h in range(1, H + 1):
        for i in range(M):
            acc = 0.0
            for k in range(1, p + 1):
                t = h - k
                ph = phi[k - 1][i]
                for l in range(M):
                    acc += ph[l] * ((Yb[t - 1][l] if t >= 1 else w[o + t - 1][l]) - mu[l])
            for k in range(1, q + 1):
                t = h - k
                if t >= 1:
                    continue
                th = theta[k - 1][i]
                for l in range(M):
                    acc -= th[l] * a[o + t - 1][l]
            Yb[h - 1][i] = mu[i] + acc
    lev = [[0.0] * M for _ in range(H)]
    for h in range(H):
        for i in range(s):
            lev[h][i] = (y2[o - 1][i] if h == 0 else lev[h - 1][i]) + Yb[h][i]
        for j in range(r):
            acc = Yb[h][s + j]
            for i in range(s):
                acc -= B2[i][j] * lev[h][i]
            lev[h][s + j] = acc
    return Yb, lev


def _det_at(data, H):
    """bt_det over t = 1..nobs_raw + H (bt_alloc's horizon, drvec.c:6852):
    -> f(i, t) for a 1-based raw observation t, 0.0 outside it."""
    T = data.nobs_raw + H
    paths = [data.det_path(i, T) for i in range(data.M)]

    def at(i, t):
        return paths[i][t - 1] if 1 <= t <= T else 0.0
    return at


def _date(start, freq, k):
    """ObsToDate: the date of raw observation k (1-based)."""
    from .diagnose import obs_to_date
    return obs_to_date(start[0], start[1], k, freq)


def z_of(conf):
    """The band's multiplier, the C's three constants (forecast_vec)."""
    return 2.575829 if conf >= 0.99 else 1.959964 if conf >= 0.95 else 1.644854


def forecast_arrays(res, fv, H, conf=0.95):
    """THE forecast computation (drvec.c:6456's arithmetic, loop for loop):
    the recursion, the psi-weight variance through the level map, and the
    back-transform. forecast_vec prints the .out section and <base>.forecast
    from these numbers, and FitResult.forecasts hands them over as arrays, so
    there is one code and the two cannot disagree.
    -> dict with dates [(period, sub)] (H), and (H, M) lists in each series'
    own units: level, low, high, se (the delta-method s.e. the file prints),
    plus model_level and model_se (the level and its theoretical s.e. in the
    model's units, before the deterministic path and the back-transform), z;
    and, for fuf's report, _G (the level maps G_0..G_{H-1}) and _Sig."""
    from .report import compute_psi_weights, level_error_map
    spec, data = res.spec, res.data
    M, r, p, q = spec.M, spec.r, spec.p, spec.q
    n = fv.rd.n
    phi = [fv.phi[k].tolist() for k in range(p)]
    theta = [fv.theta[k].tolist() for k in range(q)]
    mu = [float(v) for v in fv.mu]
    qq = fv.qq.tolist()
    w = fv.w.tolist()
    raw_origin = n + 1
    lam = [float(v) for v in data.lambdas]
    ref = [float(v) for v in data.refactors]
    det = _det_at(data, H)
    Psi = compute_psi_weights(M, p, q, phi, theta, H)
    Sig = [[res.sigma2 * qq[i][j] for j in range(M)] for i in range(M)]
    _Yb, lev = forecast_core(M, r, p, q, phi, theta, mu, w, fv.a, fv.rd.y2, fv.B2, n, H)
    z = z_of(conf)
    Var = [[0.0] * M for _ in range(M)]
    Csum = [[0.0] * M for _ in range(M)]
    SE = [[0.0] * M for _ in range(H)]
    Gs = []
    for h in range(1, H + 1):
        m = h - 1
        for i in range(M):
            for j in range(M):
                Csum[i][j] += Psi[m][i][j]
        G = level_error_map(Csum, Psi[m], fv.B2, M, r)
        Gs.append(G)                 # G_m kept, for fuf's report
        for i in range(M):
            for j in range(M):
                acc = 0.0
                for k in range(M):
                    for l in range(M):
                        acc += G[i][k] * Sig[k][l] * G[j][l]
                Var[i][j] += acc
        for i in range(M):
            SE[h - 1][i] = math.sqrt(Var[i][i]) if Var[i][i] > 0.0 else 0.0
    out = {"dates": [], "level": [], "low": [], "high": [], "se": [],
           "model_level": [list(row) for row in lev[:H]], "model_se": SE, "z": z,
           "conf": conf, "_G": Gs, "_Sig": Sig}
    for h in range(1, H + 1):
        out["dates"].append(tuple(_date(data.start, data.freq, raw_origin + h)))
        rl, rlo, rhi, rse = [], [], [], []
        for i in range(M):
            L = lev[h - 1][i]
            e = SE[h - 1][i]
            dt = det(i, raw_origin + h)
            rl.append(bt_level(lam[i], ref[i], L, dt))
            rlo.append(bt_level(lam[i], ref[i], L - z * e, dt))
            rhi.append(bt_level(lam[i], ref[i], L + z * e, dt))
            rse.append(bt_jac(lam[i], ref[i], L, dt) * e)
        out["level"].append(rl)
        out["low"].append(rlo)
        out["high"].append(rhi)
        out["se"].append(rse)
    return out


def forecast_vec(res, fv, H, base, conf=0.95):
    """-> (the .out's Forecast section, <base>.forecast's text), printed from
    forecast_arrays' numbers."""
    from .report import banner
    from . import __version__
    spec, data = res.spec, res.data
    M, r, p, q = spec.M, spec.r, spec.p, spec.q
    s = M - r
    n = fv.rd.n
    phi = [fv.phi[k].tolist() for k in range(p)]
    theta = [fv.theta[k].tolist() for k in range(q)]
    mu = [float(v) for v in fv.mu]
    w = fv.w.tolist()
    a = fv.a
    names = data.names
    fc = forecast_arrays(res, fv, H, conf)
    z = fc["z"]

    o = banner("Forecast")
    worst = 0.0
    t0 = n // 2 + 1
    if t0 < p + q + 1:
        t0 = p + q + 1
    for t in range(t0, n + 1):
        for i in range(M):
            pred = mu[i]
            for k in range(1, p + 1):
                for l in range(M):
                    pred += phi[k - 1][i][l] * (w[t - k - 1][l] - mu[l])
            for k in range(1, q + 1):
                for l in range(M):
                    pred -= theta[k - 1][i][l] * a[t - k - 1][l]
            d = abs(w[t - 1][i] - a[t - 1][i] - pred)
            if d > worst:
                worst = d
    o += ("\n  one-step self-check: max |Ybar_t - a_t - pred(t|t-1)| = %.3e over %d obs\n"
          % (worst, n - t0 + 1))
    if XITOL > 0.0:                      # as the C: -m 2, elf truncated xi
        o += "  (the residue is the xi truncation, of order xitol = %.0e)\n" % XITOL
    else:
        o += "  (the exact likelihood: the residue is rounding)\n"
    o += ("\n%d step%s ahead, in levels.  Columns are the .inp's: Y2 block (1..%d), then Y1.\n"
          "s.e. are THEORETICAL; a %.0f%% band is +/- %.4f s.e.\n"
          % (H, "" if H == 1 else "s", s, 100.0 * conf, z))
    o += ("Levels are in each series' OWN units: deterministic path added\n"
          "back, refactor divided out, Box-Cox inverted (the median under\n"
          "a log); s.e. by the delta method (BUG-36).\n")
    o += "\n   h" + "".join("  %14s %10s" % (nm, "s.e.") for nm in names) + "\n"
    for h in range(1, H + 1):
        o += "%4d" % h
        for i in range(M):
            o += "  %14.6f %10.6f" % (fc["level"][h - 1][i], fc["se"][h - 1][i])
        o += "\n"
    o += ("\n  ! the Y1 s.e. inherits the CUMULATED error of the nabla Y2 block,\n"
          "    because the two are tied by the cointegrating relation\n")
    o += fuf_report(res, fv, H, fc)

    f = ["DRVEC %s (python) -- forecasts from a VEC(%d) model" % (__version__, r),
         "input=%s.inp p=%d q=%d r=%d case=%d freq=%d horizon=%d bands=%.0f%%"
         % (base, p, q, r, spec.case, data.freq, H, 100.0 * conf),
         "Levels in each series' own units (deterministic path added back, refactor "
         "divided out, Box-Cox inverted: the median under a log).  Columns 1..%d are "
         "the Y2 block, %d..%d the Y1 block." % (s, s + 1, M),
         "Low/High are +/- %.4f standard errors in the model's units, transformed at "
         "both ends; s.e. by the delta method and are THEORETICAL: they assume the "
         "specification is right." % z, ""]
    for i in range(M):
        f.append("Series %d (%s):" % (i + 1, names[i]))
        f.append("  %-9s %14s %14s %14s %12s" % ("date", "Level", "Low", "High", "s.e."))
        for h in range(1, H + 1):
            per, sub = fc["dates"][h - 1]
            d = ("  %3d/%-5d" % (sub, per)) if data.freq > 1 else ("  %-9d" % per)
            f.append(d + " %14.6f %14.6f %14.6f %12.6f" % (
                fc["level"][h - 1][i], fc["low"][h - 1][i], fc["high"][h - 1][i],
                fc["se"][h - 1][i]))
        f.append("")
    return o, "\n".join(f) + "\n"


def _fuf_sd(Gs, Sig, M, i, h, k):
    """fuf_var_k (drvec.c): the s.d. of the error of y*(n+h) - y*(n+h-k) for
    series i, whose weights are G_m - G_{m-k} (G_{<0} = 0): the SAME G_m as
    the band of the level, and no second route to them."""
    var = 0.0
    for m in range(h):
        g = Gs[m][i]
        if k > 0 and m - k >= 0:
            g0 = Gs[m - k][i]
            w = [g[a] - g0[a] for a in range(M)]
        else:
            w = [g[a] - 0.0 for a in range(M)]
        for a in range(M):
            for b in range(M):
                var += w[a] * Sig[a][b] * w[b]
    return math.sqrt(var) if var > 0.0 else 0.0


_FUF_RULE = " +" + "-" * 76 + "+\n"
_FUF_HEAD = (_FUF_RULE
             + " |       |       LEVEL        |              VARIATION              |         |\n"
             + " | DATE  +--------------------+-------------------------------------+   ERR   |\n"
             + " |       |   VALUE   |  STD   | QUARTER |  STD   | ANNUAL  |  STD   |         |\n"
             + " |       |           |        | /MONTH  |        |         |        |         |\n"
             + _FUF_RULE)


def fuf_report(res, fv, H, fc):
    """write_fuf_report (drvec.c, drvec C 0.14): fuf's FORECAST REPORT, the
    table fue/fuf, drtran and drvarma write, series by series, after -f's own
    table: the last H + 1 observations with their period and annual variation
    and their one-step error (ERR), then the H forecasts with the s.d. of the
    level and of the two variations. `fc` is forecast_arrays' dict for the
    same fv and H: one computation, as the C hands its lev, SE, Gs and Sig.

    THE SCALE. The variations are taken on the transformed level, y* =
    refactor * BoxCox(z) = w + det, and multiplied by 100/refactor under a log
    (a percentage) or 1/refactor otherwise; the LEVEL column is z, the series'
    own units. ERR is the one-step level error G_0 a_t: the residual itself
    for the Y2 block, for Y1 the residual of W minus B2' that of nabla Y2. An
    observation after the rows the residuals cover has no ERR: with -O g the
    residuals are those of the data cut at the origin, so they reach it."""
    spec, data = res.spec, res.data
    M, r = spec.M, spec.r
    s = M - r
    n = fv.rd.n
    f = data.freq
    raw_origin = n + 1
    raw = data.raw
    a = fv.a
    B2 = fv.B2
    lev, SE, Gs, Sig = fc["model_level"], fc["model_se"], fc["_G"], fc["_Sig"]
    det = _det_at(data, H)
    y0, s0 = data.start

    def date(t):
        per, sub = _date((y0, s0), f, t)
        return ("  %2d/%4d" % (sub, per)) if f > 1 else ("     %4d" % per)

    o = ""
    for i in range(M):
        lam, rf = float(data.lambdas[i]), float(data.refactors[i])
        vs = (100.0 if abs(lam) < 1.0e-8 else 1.0) / rf

        def ystar(t, w, i=i):
            return w + det(i, t)

        def obs(t, i=i):
            return float(raw[t - 1, i])

        per, sub = _date((y0, s0), f, raw_origin)
        o += "\nFORECAST REPORT: \n"
        o += "VARIABLE NAME: %s\n" % data.names[i]
        o += ("FORECAST ORIGIN : %2d/%4d\n" % (sub, per)) if f > 1 else (
            "FORECAST ORIGIN : %4d\n" % per)
        o += "LEAD TIME FOR FORECASTING: %d\n\n" % H
        o += _FUF_HEAD
        # the last H + 1 observations
        for t in range(raw_origin - H, raw_origin + 1):
            tw = t - 1                              # its row of nabla Y
            if t < 1:
                continue
            o += date(t)
            o += " %11.4f %8s" % (bt_level(lam, rf, obs(t), det(i, t)), "-")
            if t - 1 >= 1:
                o += " %9.4f %8s" % (vs * (ystar(t, obs(t)) - ystar(t - 1, obs(t - 1))), "-")
            else:
                o += " %9s %8s" % ("-", "-")
            if f > 1 and t - f >= 1:
                o += " %9.4f %8s" % (vs * (ystar(t, obs(t)) - ystar(t - f, obs(t - f))), "-")
            else:
                o += " %9s %8s" % ("-", "-")
            if 1 <= tw <= n:
                e = a[tw - 1][i]
                if i >= s:
                    for k in range(s):
                        e -= B2[k][i - s] * a[tw - 1][k]
                o += " %9.4f\n" % (vs * e)
            else:
                o += " %9s\n" % "-"
        # the H forecasts: y*(n+h) - y*(n+h-k), observed when h <= k
        for h in range(1, H + 1):
            tr = raw_origin + h
            yh = ystar(tr, lev[h - 1][i])
            y1 = (ystar(tr - 1, lev[h - 2][i]) if h > 1
                  else ystar(raw_origin, obs(raw_origin)))
            yf = 0.0
            if f > 1:
                if h > f:
                    yf = ystar(tr - f, lev[h - f - 1][i])
                else:
                    yf = ystar(tr - f, obs(tr - f)) if tr - f >= 1 else yh
            o += date(tr)
            o += " %11.4f %8.4f" % (bt_level(lam, rf, lev[h - 1][i], det(i, tr)),
                                    vs * SE[h - 1][i])
            o += " %9.4f %8.4f" % (vs * (yh - y1), vs * _fuf_sd(Gs, Sig, M, i, h, 1))
            if f > 1:
                o += " %9.4f %8.4f" % (vs * (yh - yf), vs * _fuf_sd(Gs, Sig, M, i, h, f))
            else:
                o += " %9s %8s" % ("-", "-")
            o += " %9s\n" % "-"
        o += _FUF_RULE
    return o


class CutFit:
    """The fitted model on the data CUT AT ROW o of nabla Y: the cast and elf's
    residuals on rows 1..o with the parameters held (the C's `nobs = o;
    vec_shootx(...); elf(..., atf = TRUE)`). It carries what forecast_core,
    forecast_arrays and forecast_vec read of report._Fit: rd, mu, phi, theta,
    qq, w, a and B2. `ifault` > 0 when the cast or elf refuse the point."""

    def __init__(self, res, o):
        from .cast import shootx, unpack
        from .loglik import elf
        spec = res.spec
        self.rd = rd = res.data.at(spec.r, upto=o)
        self.mu, self.phi, self.theta, self.qq, self.w, ifc = shootx(spec, rd, res.x)
        self.B2 = unpack(spec, res.x)[5]
        self.a = None
        self.ifault = 6 if ifc else 0
        if not ifc:
            _f1, _f2, a, ifa = elf(spec, rd, res.x, atf=True)
            self.ifault = ifa
            if ifa <= 0:
                self.a = [[float(a[t, i]) for i in range(1, spec.M + 1)]
                          for t in range(1, rd.n + 1)]


def origin_row(data, origin):
    """-O g -> the row of nabla Y the report leaves from (report_fit,
    drvec.c): observation g of the input is row g - 1, one being consumed by
    the difference; -1 is the end of the data."""
    return data.nobs_raw - 1 if origin < 0 else origin - 1


def forecast_at_origin(res, origin):
    """THE ORIGIN OF THE FORECAST REPORT, -O g (forecast_at_origin, drvec.c).
    The estimation sample and the origin of the report are two independent
    choices, as in drtran and drvarma: the parameters and sigma2 are the
    ESTIMATION's (forecast_arrays reads res.sigma2); the residuals up to the
    origin come from elf on the data CUT AT THE ORIGIN, with the parameters
    held: nothing later than the origin enters. With -estwin E, -O -1 is
    tracking: new observations, the same parameters, the forecast from the
    last datum. -> the CutFit forecast_vec/forecast_arrays take in the place
    of the fit's own structures, or None when there is no forecast from that
    origin (outside 11..nobs_raw, or the point refused there)."""
    o = origin_row(res.data, origin)
    if o < 10 or o > res.data.nobs_raw - 1:
        return None
    fv = CutFit(res, o)
    return None if fv.ifault > 0 else fv


def origin_refused(res, origin):
    """The .out's line when -O g gives no forecast."""
    return ("\n(-O %d: no forecast from that origin; it must be inside 11..%d)\n"
            % (origin, res.data.nobs_raw))


def rolling_eval(res, E, H):
    """rolling_eval (drvec.c). The parameters of the fit on 1..E held fixed,
    the origin rolled over E..n-H. THE RESIDUALS are obtained AT EACH ORIGIN,
    from the data CUT AT THAT ORIGIN: Ybar is rebuilt over 1..o and elf called
    with atf = TRUE (one elf per origin, the parameters held).

    It used to be ONE pass over the whole sample, on the belief that no
    information was brought forward. It is: elf's residual at t is the
    expectation of the shock given ALL the data it is handed, so the residual
    at the origin had already seen the observations the forecast was about to
    be scored against (atsw-gui BUG-68, inherited from the C and fixed with
    it; bugs/drvec-c-eval-future).

    -> (the .out's section, <base>.recursive's text), or None when E + H
    passes the end or the first origin cannot be cast."""
    from . import __version__
    spec, data = res.spec, res.data
    M, r, p, q = spec.M, spec.r, spec.p, spec.q
    s = M - r
    nfull = data.nobs_raw - 1
    if E + H > nfull:
        return None
    # the first origin, here: it is also the check that the cast and elf work
    # at all with these parameters
    fv = CutFit(res, E)
    if fv.ifault > 0:
        return None
    # the actuals, which the C reads off the whole sample's datamat/Y2_levels
    rd = data.at(r, full=True)
    B2 = fv.B2
    lam = [float(v) for v in data.lambdas]
    ref = [float(v) for v in data.refactors]
    names = data.names
    det = _det_at(data, H)
    sae = [[0.0] * M for _ in range(H)]
    sse = [[0.0] * M for _ in range(H)]
    spe = [[0.0] * M for _ in range(H)]
    cnt = [[0] * M for _ in range(H)]
    csv = ["# DRVEC %s (python)  rolling-origin errors, one row per (origin, horizon, "
           "series)" % __version__,
           "# estwin=%d horizon=%d p=%d q=%d r=%d case=%d" % (E, H, p, spec.q, r, spec.case),
           "origin,h,series,actual,forecast,error"]
    nor = 0
    o = E
    while o + H <= nfull:
        if o > E:
            # BUG-68: Ybar and the residuals rebuilt on 1..o, and nothing later
            fv = CutFit(res, o)
            if fv.ifault > 0:
                o += 1
                continue                     # this origin cannot be scored
        _Yb, lev = forecast_core(M, r, p, q, [fv.phi[k].tolist() for k in range(p)],
                                 [fv.theta[k].tolist() for k in range(q)],
                                 [float(v) for v in fv.mu], fv.w.tolist(), fv.a,
                                 fv.rd.y2, B2, o, H)
        nor += 1
        for h in range(1, H + 1):
            for i in range(M):
                act = rd.y2[o + h - 1][i] if i < s else rd.dm[o + h - 1][i]
                tr = o + h + 1                       # the raw observation
                act = bt_level(lam[i], ref[i], act, det(i, tr))
                fc = bt_level(lam[i], ref[i], lev[h - 1][i], det(i, tr))
                e = act - fc
                sae[h - 1][i] += abs(e)
                sse[h - 1][i] += e * e
                if abs(act) > 1.0e-12:
                    spe[h - 1][i] += abs(e / act)
                cnt[h - 1][i] += 1
                csv.append("%d,%d,%s,%.10f,%.10f,%.10f" % (o, h, names[i], act, fc, e))
        o += 1
    out = ("\n=== Rolling-origin evaluation (out of sample) ===\n"
           "  Estimated ONCE on observations 1..%d; parameters held FIXED.\n"
           "  %d origins, %d..%d, each compared with what actually happened.\n"
           "  The parameters have not seen the data they are scored against.\n\n"
           % (E, nor, E, E + nor - 1))
    out += "   h  series             MAE           RMSE          MAPE%\n"
    for h in range(H):
        for i in range(M):
            out += "%4d  %-12s %13.6f  %13.6f  %13.4f\n" % (
                h + 1, names[i], sae[h][i] / cnt[h][i], math.sqrt(sse[h][i] / cnt[h][i]),
                100.0 * spe[h][i] / cnt[h][i])
    out += ("\n  These are the numbers that decide whether the model earns its\n"
            "  parameters.  A likelihood, an AIC and a theoretical band do not.\n")
    return out, "\n".join(csv) + "\n"
