# The port: what drvec-python reproduces of the C, and how

Oracle: drvec C 0.13, atsw-gui commit `ae95446` (the tag `drvec-v0.13` comes
with the suite's release), directory `engines/drvec` (and `lib/optim`,
`lib/fuedet`). It is the tag `drvec-v0.12` with one change: the deterministic
component of a .pre follows fue's rule (§13); nothing else in its sources moved.
File:line references below are to `drvec-v0.12`, valid for both; `drvec.c` means
`engines/drvec/src/drvec.c`. The homologation target is the oracle's output on
the two milestone runs (tests/data/oracle):

```
drvec mmpre.muskrat.pre mmpre.mink.pre 2 1 1 -mean -case 2 -name proute
drvec mmpre.muskrat.pre mmpre.mink.pre 2 0 1 -case 2 -lrtest -bootstrap 20 -name rankboot
```

## 1. The result, in one paragraph

On these runs the port is not "within tolerance" of the C: it is **the same
computation**. The cast plus drvarma's compiled `elf` gives the C's logL at every
one of its optima with difference 0.0; the cold start, the 24 est() calls of case 1
(in the C's order, each with the C's start and the C's final vector), the ladder,
the entry gate (gap -7.567e-12), the route-(B) profile, the search table, the BFGS
standard errors, the bootstrap generator and the simulated data are bit-identical.
Johansen's canonical seed is too, with GSL's eigensolver from drvarma's compiled
engine (§6, decision D2); with scipy's instead (no compiled engine) it is a few ulps off, which moves the `johansen`
fits by up to 9.5e-8 in logL and two of the twenty LR* of the bootstrap by ~1e-13
here, and by much more on E1 (§6). All of this holds on Linux x86_64, the oracle's
platform; elsewhere the compiled likelihood rounds differently (tests/conftest.py).

## 2. The model, the vector and the two row orders

```
F(L) nabla Y_t = -Lambda (B'Y_{t-1} - E[W]) + Theta(L) A_t,   A_t ~ N(0, sigma2 Q)
B = [I_r ; B2],  W_t = Y1_t + B2'Y2_t,  Ybar_t = [nabla Y2_t ; W_t]
```

Johansen's alpha = -Lambda (printed so), beta_2 = B2, Gamma_k = F_k. The command
line's `p q r`: p is the AR order on Ybar (F_1..F_{p-1} are free), q the MA order,
r the rank; the first s = M - r series are the nabla-Y2 block, the last r the Y1
block (muskrat is Y2, mink Y1). `-mean` only means "case 2 unless a case is given"
(drvec.c:10566-10576). The default MA class is FREE (drvec.c:317, 10577-10597;
`docs/ARCHITECTURE.md` §4 of the C is stale on this).

**Two row orders** (the BUG-17 family). Lambda's rows, F's, Theta's and Sigma's
rows and columns are INTERNAL, [Y1 ; Y2] (so Q[1][1] = 1 is mink's variance); the
data, names, mu, B2 and w are in the .inp order [Y2 ; Y1]. `inp2lam(i) = i <= s ?
r + i : i - s` (2841), `lam2inp` (2850); it depends on r. In the port:
`params.RowOrder`, and `params.slot_labels` names every slot in the .inp's names.

**The vector** (`par_blocks` 881, walked by `vec_shootx` 4439-4583): mean (case 2:
E[W], r values) | Lambda row-major | F_k row-major | Theta_k in the class pattern
(free, diag, marow = rows 1..r, matri = rows 1..r plus the lower-right block) | Q:
Q[i][i] for i >= 2 then Q[i][j], j < i | B2 column-major. No transformation of any
block; Q[1][1] = 1 fixed (the scale is concentrated). In the port: `params.py`,
the one walker every module uses.

## 3. The cast (`vec_shootx`, drvec.c:4303-4790) — `cast.py`

```
Cbar = [0 I_s ; I_r B2']   Cinv = [-B2' I_r ; I_s 0]   Hbar = [0 0 ; 0 I_r]   LamBar = [0, Lambda]
PhiBar_1 = Cinv Hbar - LamBar + F_1 Cinv;  PhiBar_k = F_k Cinv - F_{k-1} Cinv Hbar;  PhiBar_p = -F_{p-1} Cinv Hbar
phi*_k = Cbar PhiBar_k,  theta*_k = Cbar Theta_k Cinv,  qq = Cbar Sigma Cbar',  mu = [0 ; E[W]]
w_t = [nabla Y2_t ; Y1_t + B2'Y2_t]
```

Sigma failing `choldcp` (the modified Cholesky, nlatools.c:124) refuses the point.
The products keep `matrix_multiply`'s loop order (nlatools.c:1068) and W is built
column by column in the C's order of additions: that is what makes the
trajectories bit-identical, at ~90-130 us per evaluation.

## 4. The likelihood — `loglik.py`

drvarma's `elf_c` (AS 311, the same engine as the C's elfvarma.c) with sigma2 = 1,
xitol = +1e-3 (truncated; -1e-3 only in the gate), and the C's concentrated logL
(drvmlest.c:139-142) with **LOG2PI = 1.837877066** (truncated, not log 2 pi).

## 5. The fitting order — `fit.py`, `rank.py`

* `est()` (drvmlest.c:33-145): objective (f1/f1_0)^m (f2/f2_0), 1.0 when refused;
  drvarma's `_qnewt.raxopt` with 500 iterations, gradtol 1e-5, steptol 1e-7
  (drvec.c:2898); the covariance from the BFGS factor (`stderr.py`); `est_run`'s
  checks on the final point (drvec.c:5020-5060).
* `make_admissible` (4919): F and Theta shrunk, Lambda halved, until elf accepts.
* `fit_search` (5079): seed, cold (`init_guess`), johansen (r >= 1), nested (the
  class below fitted by its own search from `init_guess`, embedded); the winner by
  strictly greater logL.
* `fit_r0_ladder` (5345): rung 0 (F, Theta, Sigma diagonal; the gate after it),
  rung 1 (Sigma free), rung 2 (the requested structure), each from the one below;
  cached per data set. `ladder_seed_r0` (5443) at r = 0; `gate_profile_seed`
  (5508) at r >= 1: the rung-2 optimum permuted to the internal order (BUG-32),
  Lambda scaled by the best admissible of 18 multipliers, then only mean, Lambda and
  B2 estimated; the result is the seed.
* The gate (`gate_contract`, 3014): the rung-0 fit against the sum of its own
  univariate components, both untruncated, |gap| < 1e-6. It does NOT compare with
  the `.pre` models: this route does not read their ARMA (§7).
* The rank test (`run_lrtest`, 9516): every rank r = 0..M-1 fitted as above,
  LR = 2[L(r+1) - L(r)], Osterwald-Lenum / MHM tables (161-172). The bootstrap
  (`bootstrap_rank` 2356, `simulate_h0` 2226): H0 = the fitted rank-r model in Ybar
  coordinates, burn-in 50 + 10p, the levels rebuilt from the observed first row,
  both ranks refitted exactly as the observed data; quantiles `stat[ceil(a nok)]`,
  p = (#{LR* >= LR} + 1)/(nok + 1). The generator (`rng.py`, 2203-2223): 64-bit
  LCG with the PCG constants, Box-Muller with a cached spare, seed 987654321,
  global for the whole run.

Case 1 makes 24 est() calls (the ladder 11, the profile 1, the r = 1 search 12 with
its nested chain); the rank test 11 per data set. On case 1 the four starts end
between -1.50 and 6.48 and the winner (`cold`, 66 iterations, steptol) sits on the
MA invertibility wall (root modulus 0.99995, BUG-49): only a trajectory-faithful
port lands there. On case 2 different starts end 1e-10 apart in logL and 1e-4 apart
in the parameters: the estimates are only reproduced if the same start wins.

## 6. Decisions of milestone 1

* **D1. drvec's own ladder.** The rungs, the profile and the four-start search are
  the C's; drvarma's `Ladder` class is not used (its rung 0 is the `.pre` models,
  drvec's is re-estimated). Reused from drvarma: `elf_c`, `_qnewt.raxopt`,
  `_qnewt.cholsol`, all matched line by line against qnewtopt.c and lib/optim/lnsrch.c.
* **D2. Johansen's eigenproblem** -- revised in milestone 2, and again on
  2026-10-15: GSL's own `gsl_eigen_gensymmv` (+ `_sort`), from drvarma's compiled
  engine (`drvarma._engine.gensymmv`, drvarma >= 0.3.0), which links GSL on every
  platform drvarma ships a binary wheel for; scipy's `eigh` only when that engine
  is unavailable (`_gsl.py`, `DRVEC_EIGEN=auto|gsl|scipy`). Until then `_gsl.py`
  looked for a system libgsl through ctypes, which Windows and macOS without
  Homebrew lack: off Linux the seed was scipy's. The two paths are bit-identical
  where both exist (Linux x86_64, the same libgsl): checked on every eigenproblem
  the full test suite solves, CHANGELOG 0.1.0. Why: on the three-series
  case (Lutkepohl's E1) scipy's few ulps moved the `johansen` start's optimum by 0.47
  in logL and one bootstrap LR* by 3.5e-5; with GSL the case is byte-identical
  (the search table, all 40 replications). The milestone-1 measurement with scipy: Measured: the
  canonical B2 is 0.41947218341803055 against the C's 0.4194721834180301; on case 1
  the `johansen` start ends 9.5e-8 away in logL (a tc-3 stop) and does not win; on
  case 2 it ends 6e-14 away; in the bootstrap it wins in some replications and two
  LR* (reps 6 and 13) differ by 1.1e-13 and 1.7e-13. No winner changes, no
  tolerance is approached; `rankboot.boot` is identical in 18 of 20 lines
  (tests/test_johansen.py, tests/test_rank.py).
* **D3. `nrerror`.** The line search's `disc < 0` branch exits the C program
  (`nrerror`, nlatools.c:367). drvarma's `_qnewt` raises RuntimeError; `fit.est`
  turns it into `drvec.LineSearchRoundoff` and nothing in drvec catches it, so it
  ends `fit()`/`rank_test()` with no partial result, which is what the C's exit
  does to its run. What cannot be mirrored is the process exit itself (status 1,
  the .out left truncated): a library raises instead. It does not fire on the
  milestone's cases.
* **D4. The bootstrap stream** is the 64-bit one (the oracle's). On Windows the C's
  `unsigned long` is 32-bit and its stream differs (TODO.md).

## 7. The `.pre` route — `data.py`

Each file is read with `fue.load()` and its series built by fue's own
univariate cast, `fue.cast_us.cast_us_py`, at the .pre's parameters, exactly
as drtran-python does: the two ports differ only in how they embed the model
(§13). drvec works in LEVELS, so it takes the cast of a copy of the model with
the non-stationary operator emptied (`levels_cast`): refactor * BoxCox(y)
MINUS the deterministic component, fue's regressor. The files are lined up by
DATE on the intersection of their samples (6810-6840; drvarma's ladder
requires a common last date instead). Not read: the ARMA (but for an -xpre
input, §13). Refused, where the C carries on: D > 0 (the C ignores it).

## 8. The .out writer — `report.py`, `diagnose.py`

The aim is byte identity with the oracle after tools/golden.sh's filter (the
`Program : DRVEC` line and the `.boot` banner dropped, `/tmp` paths removed). On
Linux x86_64 with drvarma's compiled engine, **every line** of the four milestone outputs is
byte-identical: `proute.out` (805 lines), `rankboot.out`, `e1fit.out` (1290),
`e1boot.out`, and the `.boot` files `rankboot.boot` (20 of 20 replications) and
`e1boot.boot` (40 of 40). The first line names the port (`DRVEC <version>
(python)`), which is the line the filter drops.

What it takes, beyond the numbers being bit-identical:

* the C's own `chisq()` (nlatools.c:772-885, Wilson-Hilferty above 30 df) for the
  p-values of Hosking's portmanteau and Jarque-Bera: scipy's exact tail prints
  0.7452 where the C prints 0.7456 (`nla.chisq`);
* GSL's `gsl_eigen_nonsymm` for the eigenvalues of Pi and the operator roots,
  because the ORDER in which they are printed is GSL's (`_gsl.eigen_nonsymm`,
  through `drvarma._engine.eigen_nonsymm`);
* choldcp's determinant in mantissa and exponent for `|Sigma|` (`nla.choldcp_det`);
* the transcription of diagnose.c's ASCII plot, histogram, ACF/PACF and CCF,
  with `round_local` and the C's string surgery.

Where the port computes the same quantity another way and only the printed
digits are compared (all byte-identical on the four outputs): the Wald tests (a
pseudo-inverse by numpy's SVD, where the C uses svdcp), their p-values (scipy's
chi2 where the C calls `gsl_cdf_chisq_Q`), `par_row`'s p-values (erfc for GSL's
ugaussian_Q), Granger's rank condition (numpy's QR and SVD; the smallest singular
value does not depend on the basis of Lambda_perp), the null vector of the MA
boundary block (numpy's SVD; printed in absolute value), Hosking's C0 inverse and
Jarque-Bera's S^(-1/2) (numpy). A p-value or a fourth decimal could round the
other way on another data set; none does on these four.

Without GSL, that is without drvarma's compiled engine (scipy's eigh for
Johansen, numpy's eigvals for Pi and the roots): the losing `johansen` row of a search table can differ, and the order
of printed eigenvalues may differ. The `.boot` replications where the Johansen
start wins move in the last digits (2 of 20 on rankboot, ~1e-13; on E1 up to
3.5e-5): the tests then compare the LR* numerically and the line count of the
.out files.

The same holds for every remaining PRE_CASE of golden.sh: `fixb2row.out`,
`nodrift.out`, `casepre.out`, `trend.out`, `xsys.out`, `xlink.out`,
`irfboot.out` and `irfboot.irfboot` are byte-identical (tests/test_options.py).

Milestone 3 adds the blocks of `-fdhess`, `-alpha`/`-weakex`, `-fixb2`, `-f`,
`-estwin`, `-multistart` and `-rungs` (§11). Not written yet: `-specs` and the
`-warma` blocks.

## 9. The options of milestone 2

* `-fixb2row i v` (`Spec.b2_hold`): the held rows are out of the vector and in
  the cast; the cold start sets them BEFORE W is built (BUG-33); the free model
  is fitted for the LR as the C does (cold start and search, no ladder).
* `-nodrift i`, `-case pre` (`Spec.drift`): a mask on case 3's drifts by series;
  `-case pre` reads each .pre's mean flag (the flag of its mean line), a mean held at
  a non-zero value goes free; the ladder is keyed on the mask.
* `-trend` (`Spec.trend`): r slopes after the means; W detrended on centred t in
  the cold start, `w - dtr (t - (n+1)/2)` in the cast.
* `-xsys i` (`Spec.xsys`): alpha = A psi (A the identity without the inputs'
  columns) and the inputs' rows of Gamma held at zero through `Spec.f_free`; psi
  seeded by projecting the conditional regression; the free VEC fitted with its
  ladder for the LR. q > 0 refused, as the C does.
* `-gzero i j` (`Spec.gzero`, pairs in the .inp's order, 0-based): Gamma_k[i][j]
  held at zero for every k through the same `Spec.f_free`; the ladder is keyed on
  the mask, as on -xsys's; with -alpha/-weakex the free VEC (no mask, alpha free)
  is fitted with its ladder for the joint LR and the alpha-only est() is not run.
* `-xpre/-xlink` (`xlink.py`): see its docstring. The VEC without the inputs is
  fitted first and its optimum with omega = 0 starts the search (the bridge).
* `-irfboot N` (`irfboot.py`): the rank bootstrap's generator from its seed, each
  replication refitted with the ladder start.

## 10. Not yet ported

`-specs` (it fits `-warma` and `-mawarma`, neither ported), `-warma`/`-mawarma`,
`-m 2`, `-matest`/`-artest`, `-eval`, the `-seed*` family, `-noladder`, `-rankadm`,
`-writeinp`/`-writeres`; the rank test with `-alpha`/`-weakex`/`-fixb2` or the
diagonal flags (with `-nodrift`/`-case pre` since milestone 4, §12); the .inp
route. drvec-py refuses each of them
by name (exit 2). The -lrtest internal rescaling is ported but not exercised (no
fixture triggers it).

## 11. Milestone 3

* **`-fdhess`** (`fdhess.py`; exact_hessian_se and fdh_obj, drvec.c:1877-2007).
  The objective normalised at the optimum, drvarma's `_qnewt.fdhess` (qnewtopt.c:404
  line for line) with eta = macheps, choldcp, cov = 2 f H^-1 / n. A refused step
  (the cast's Sigma, or AS 311) counts as 1e10 and as a rejection; any rejection
  keeps the BFGS s.e. ("the optimum is on the boundary"), and so does an
  indefinite Hessian; the .out and the stderr warning say which (BUG-34). The
  eigenvalues of the warning are numpy's, where the C uses eigenqr (they are
  only counted). **The s.e. are path-independent but not bit-stable**: AS 311's
  objective carries ~1e-14 relative noise (an ulp in x moves g by ~3e-14 on
  E1), the step is macheps^(1/3) max(|x|, 1) ~ 6e-6, and the second difference
  divides by its square: an s.e. moves by up to 4.5e-3 relative (E1) and
  1.3e-3 (mink-muskrat) for an ulp in x. Off the oracle's platform the compiled
  likelihood rounds differently, the same kind of perturbation, so the tests'
  tier is relative, TOL_FDSE_REL = 2e-2 (tests/test_fdhess.py, test_noise_floor).
* **`-alpha FILE`, `-weakex i`** (`Spec.alpha`, `api.load_alpha_A`): alpha = A psi
  through the machinery -xsys already had (A in the .inp's rows, permuted with
  lam2inp where it meets Lambda; the psi seed projected, drvec.c:4122). H(r) for
  the LR is ONE `est()` from init_guess, no search, no ladder, and its optimiser
  banner goes into the .out right after the header (drvec.c:11415-11439); df =
  (M - sa) r. With `-fixb2row` the free model drops both restrictions (init_guess
  and the search) and the LR is the joint one, df = (rows held) r + (M - sa) r.
  **Port difference**: the C checks A's rank with choldcp(A'A), which accepts an
  exactly singular A'A (a zero pivot is replaced, not refused) and then fits NaN
  and crashes (bugs/drvec-c-alpha-rank); the port adds numpy's matrix_rank and
  refuses with the C's own message.
* **`-fixb2 [v]`** (`Spec.b2_fix`, `fixb2_given`): B2 held whole. With v the seed
  is built from W = Y1 + v'Y2 (BUG-33) and the search adds the `ols-b2` start
  (init_guess with the static-OLS W, `consistent=False`, drvec.c:5143); without
  a value B2 is held at its static-OLS estimate (B2_fixed, which init_guess sets
  as a side effect in the C). No `johansen` start under -fixb2 (5151). No free
  model is fitted: the C prints no LR for -fixb2.
* **`-f H`** (`forecast.py`; forecast_core 5935, forecast_vec 6456): the recursion
  on Ybar from the origin with the shocks after it at zero, the levels through
  B2, the bands through the psi weights and level_error_map, the one-step
  self-check, and the back-transform to each series' units (bt_level/bt_jac;
  the det path is each file's deterministic component since milestone 5, §13).
  The `.forecast` file's first line names the port and its version. After its
  table the .out carries fuf's FORECAST REPORT, one table per series (§15).
* **`-estwin E`** (`Data.estwin`, rolling_eval 5990): the fit on rows 1..E of
  nabla Y; the rolling evaluation rolls the origin over E..n-H with those
  parameters, Ybar and the residuals rebuilt AT EACH ORIGIN on the data cut
  there (§14; until BUG-68 it filtered the WHOLE sample once);
  `<base>.recursive` (or -C FILE). The C's
  header dates the first observation as nobs_raw - nobs + 1 (1862 for a window
  on 1851..1900), and the per-series diagnosis is offset the same way; the port
  does the same.
* **`-multistart n`** (fit_search's step 5, 5202): n - 1 jitters of the caller's
  seed from the C's LCG, 64-bit (as `unsigned long` on Linux). In the rank test
  every observed rank gets them, the bootstrap replications do not (BUG-25).
* **`-rungs`** (`rungtable.py`, run_rungs 9047): the three rungs at r = 0 with
  the gate, which is `fit_r0_ladder` with every rung forced.
* **The CLI** (`cli.py`, `drvec-py`): parse_cli and validate_cli's checks and
  messages for the .pre route, the refusals in the C's order and words, the
  products named as the C names them. The terminal output is a summary, not
  the C's progress log.

Every milestone-3 case (tests/data/oracle/SOURCE) is byte-identical to the
oracle on Linux x86_64 with GSL: the .out, and the .forecast/.recursive but for
their first line.

## 12. Milestone 4

* **`-lrtest` with `-case pre` / `-nodrift i`** (`api.rank_test(case="pre",
  nodrift=)`). The C's mask is global (`nodrift[]`, drvec.c:779-798), so every
  rank of the test and every bootstrap replication is fitted with it: in the
  port the rank test's Spec carries `drift`, which fit_rank, simulate_h0 and
  the replications already honoured. The header says "(drifts as in the .pre
  files)" / "(some drifts held by -nodrift)" only when a drift is held (the
  E1 .pre files all free their mean: -case pre is plain case 3 there); the
  critical values are case 3's, "NOT TABULATED HERE"; the CLI writes the C's
  warning (drvec.c:10701) on stderr. -nodrift was the same mask and came for
  free.
* **Port difference, the ladder cache** (C defect, bugs/drvec-c-ladder-key):
  the C caches the r = 0 ladder in one slot keyed by a double that, with a
  drift held (+1e12 per held drift), rounds the data's contribution away; a
  bootstrap replication whose key equals the previous one's reuses that
  replication's ladder. The port keys the cache on the data object (one per
  replication, `Data.with_raw`), so it fits every replication's own ladder:
  cprboot.boot differs in replication 16 by 8e-11, and the .out is identical.
  Emulating the C's key would byte-match it (the repro and
  tests/test_rank_drift.py show the stale ladder reproduces the C's LR* bit for
  bit); not done, a decision for the lead.
* **The entry gate of a plain fit** (`FitResult.gate`, report._coint_block).
  At r = 0 with -diagar -diagma -diagcov, report_fit calls gate_contract after
  the Granger block (drvec.c:8903); main() has evaluated the logL at the
  start fit_search receives (drvec.c:11571-11595, truncated xi, concentrated),
  so the gate adds the optimality certificate: that logL, the fit's, their gap,
  and AN OPTIMUM / A SPECIFICATION at 1e-3. On this route the start is
  init_guess's (the ladder is the model itself at the diagonal rung and is
  not run, ladder_seed_r0), so the verdict is always A SPECIFICATION. The
  "largest coefficient movement" line needs load_seed_pre's univariate seeds
  (the .inp route's) and is never written here. In the rank test and -rungs
  the gate has no certificate, as in the C (gate_have_start is only set by
  the plain fit).

Every milestone-4 case (tests/data/oracle/SOURCE) is byte-identical to the
oracle on Linux x86_64 with GSL, but for cprboot.boot's replication 16.

## 13. Milestone 5

**The reader and the univariate cast are fue's** (decided by the lead,
2026-10-16; a first version of the milestone transcribed the C's reader,
`prefile.py`, and was undone). Every Python port of the suite reads a .pre
through `fue.load()` and builds its series with `fue.cast_us`; drvec and drtran
are siblings that differ only in how they embed each class of model, so the
construction is the same:

* **The series** (`data.levels_cast`): drtran's `_alt_est_specs` pattern -- a
  `copy.deepcopy` of fue's model with only the operator changed (here d = D = 0,
  no ifadf factors), `build_est_spec`, and `cast_us_py` at `_build_initial_x`
  (the .pre's values in fue's parameter order). Step [6] of the cast builds
  z = refactor * BoxCox(y) - det with fue's regressor (`_build_indicator` on
  the file's own calendar, t = 1 its first observation; `calcnu_py`'s nu(B));
  step [7] is then the identity. z is what the C calls w - det, in levels:
  drvec differences the nabla-Y2 block itself. The rows before the common
  sample are dropped after the cast, so the date, not the position, places
  each term. Everything downstream (the ladder, the fits, the rank test and its
  bootstrap, -xsys) sees z.
* **Forecasts in levels** (`forecast.py`, `Data.det_path`): the component on
  the common sample and over the horizon, fue's `_build_xi` at the .pre's
  omegas and deltas (a step or a trend goes on), as drtran's `to_level` uses
  it; added back before the Box-Cox inverse in the .out's table,
  `<base>.forecast` and -estwin's rolling evaluation; the delta-method s.e. at
  the same point.
* **-xpre inputs** (`xlink.py`): the same cast gives the input's z on its own
  sample, its ARMA multiplied out (fue's `_unscramble`: regular, annual at
  multiples of the period, fixed-frequency AR(2)/MA(2) with c1 = 2 cos(2 pi f /
  s) sqrt(-c2)) and its mean's value whatever its flag; the presample is
  backcast with them (xl_backcast, drvec.c:6965, drtran's backcast_arma) on
  the levels (d = 0) or on the differences, cumulated backwards (d = 1). An
  input with seasonal differencing or ifadf factors is refused, as the C
  refuses it.
* **Refused** as fue refuses it: an unknown word in the deterministic block is
  a non-standard variable to fue, which asks for its data column (`time`, the
  C's synonym of trend, is one). With its column, fue reads it and drvec
  refuses it with the C's message (by design: a transfer input is drtran's
  job). `easter` off monthly data is refused (fue would carry an identically
  null regressor; the C refuses it).

**The deterministic component: fue's rule, in the port and in the oracle.**
The rule is fue's everywhere in the suite: nu(B) = omega(B)/delta(B)
truncated at 40 lags for a rational term (Nomega lags otherwise), every
variable summed, one subtraction. It lives in one library, atsw-gui
`lib/fuedet` (ae95446); drvec C 0.13 calls it (`build_det_component`), and fue
>= 0.1.18 carries the same routine (`csrc/fuedet.c`) behind `cast_us_py`'s
step [6] and `forecast._build_xi`. BUG-40 (atsw-gui engines/drvec/docs/
BUGS.md) -- drvec C 0.12 applied the exact filter, never truncated, and fue
<= 0.1.17 subtracted one variable at a time -- is FIXED by agreeing with fue.
The port's w is fue's cast bit for bit, the oracle's is the same, and every
oracle case of tests/test_m5.py is byte-identical on Linux x86_64 with GSL
(23 cases, 30 files): ddet201, ddet211, dstep, e1seas, mon201, drank, dboot
(+ .boot), e1srank, dfc, dfcmon, e1sfc (+ .recursive), dcpfc, dfdh, dcpre,
dcprank, dxsys, xarma, xarma1, xar0, xdet, xmon, b40 and b40rank (+ the
.forecast of each -f case). ddet211 and dstep are ill-defined (a ridge, the
best start a criterion-3 stop) and byte-identical all the same.

b40 and b40rank are BUG-40's case at its size (mmb40.mink's step with delta
0.95 and 52 periods after it: the tail past lag 40 reaches 0.46). Against the
old oracle (0.12, exact filter) the logL moved by +0.47 and b40rank's LR(0)
from 13.2989 ("H0 not rejected") to 13.7873, across the 10% critical value
13.75; drvec C 0.13 gives 13.7873 and "reject H0 at 10%", as the port does.
The difference between the 0.12 and 0.13 oracle files of milestone 5 is the
deterministic component alone: the port fed 0.12's component (a test-only
transcription of its arithmetic, removed with this change) reproduced every
0.12 file byte for byte.

The transfer functions of an -xlink input (`xlink.compute`, the link's own
nu_k(B)) keep the exact filter, untruncated, as in the C: they are a
parameter of the VEC fit, not a .pre's deterministic component.

On a set of 211 real runs (their inputs are not distributed) no input has a delta
term, but every run but two has a file with two or more variables. With fue
0.1.17, which subtracted them one at a time, 209 of the 211 .out files
differed from the C's by the ulps of that order. With fue 0.1.18 and drvec C
0.13 (2026-10-17): 42 byte-identical and 169 with only the C's truncated
"Input Data File" line (a cosmetic C defect, TODO.md), 0 other; no rank-test
verdict changes, and C 0.13 gives C 0.12's files on all 211.

No C defect found in the deterministic or backcast paths.

## 14. The origin of the report and the cut evaluation (drvec C 0.14)

Two changes of drvec C 0.14 (atsw-gui e964abd, 2026-11-29: 82f9c58 and
82151d2), ported together. Both rest on one operation, the C's `nobs = o`
before its cast: `Data.at(r, upto=o)`, the rank data CUT AT ROW o of nabla Y
whatever the window, and `forecast.CutFit`, the cast and elf's residuals
(atf = TRUE) on it with the parameters held.

* **`-O g`** (`fit(origin=g)`, `FitResult.origin`, `forecasts(origin=g)`;
  forecast_at_origin). The estimation sample and the origin of the `-f H`
  report are two independent choices, as in drtran and drvarma. Observation g
  of the input is row g - 1 of nabla Y (one is consumed by the difference);
  -1 is the end of the data. The report -- the .out's Forecast section and
  `<base>.forecast` -- is forecast_vec's, handed the CutFit at that row in
  the place of the fit's own structures: the parameters and sigma2 are the
  ESTIMATION's (`res.sigma2`), the residuals come from the data cut at the
  origin, and the self-check's sample is the cut one. With `-estwin E -O -1`
  it is tracking. Without -O nothing changes. An origin outside 11..nobs_raw,
  or a point the cast or elf refuse there, gives the C's line in the .out,
  "(-O g: no forecast from that origin; it must be inside 11..n)", and no
  `<base>.forecast` (`forecast_text` is None; `forecasts()` raises). The
  command line's checks are the C's: `-O` without `-f H` is refused with exit
  2, a value below 1 other than -1 with exit 1 (the option table's `origin`
  kind, the C's A_ORIGIN).
* **BUG-68, the rolling evaluation** (rolling_eval; `bugs/drvec-c-eval-future`).
  The residuals came from ONE elf over the whole sample. elf's residual at t
  is the expectation of the shock given ALL the data it is handed, so the
  residual at each origin had seen the observations the forecast was about to
  be scored against. Now each origin o has its own CutFit on 1..o (the first,
  E, is also the check that the cast and elf work with these parameters; a
  later origin that is refused is skipped, not scored). It only moves a model
  with a moving average: at q = 0 forecast_core reads no residual, and Ybar's
  rows do not depend on the cut. Hence the oracle's three -estwin cases of
  before (ewin, e1fc, e1sfc, all q = 0) do not move, and the evaluation and
  -O agree at every origin: row o of `<base>.recursive` is the report of
  `-O o+1`.

The oracle for both is drvec C 0.14 at e964abd, on mink-muskrat with q = 1
(tests/data/oracle/SOURCE: ew45, ew45o46, ew45o51, ew45end, ew40; the command
lines of the C's battery on the .pre route). On Linux x86_64 with GSL the
.forecast and the .recursive are byte-identical but for their first line, and
the .out after golden.sh's filter, whole: fuf's FORECAST REPORT, which 0.14
writes per series after -f's own table, is §15. `csrc/`, the bundled C, is
not moved: it stays at 800a540 (0.13, with BUG-68 and without -O and that
table); only the bootstraps run on it, which none of these changes touches.

## 15. fuf's FORECAST REPORT in the .out (drvec C 0.14)

`forecast.fuf_report` is the C's `write_fuf_report` (atsw-gui 90470f3, read at
e964abd), called where the C calls it: at the end of forecast_vec's .out
section, after the note on the Y1 s.e. and before -estwin's evaluation. It is
the table fue/fuf, drtran and drvarma write (`forecast_table_acii`), one per
series in the .inp's column order (the Y2 block, then Y1), so the analyst and
the tools downstream read the same table whatever produced the forecast. The
table above it and `<base>.forecast` do not change.

* **The rows.** The last H + 1 observations up to the origin (the rows before
  the first observation are skipped, not padded), then the H forecasts. An
  observation prints its level, its period variation, its annual variation
  (freq > 1 and a datum a year back) and ERR; a forecast prints the level and
  the two variations, each with its standard deviation, and no ERR. Absent
  fields are a dash.
* **The scale.** The LEVEL column is z, the series' own units (bt_level, as
  -f's table). The variations, every standard deviation and ERR are on the
  transformed level y* = refactor·BoxCox(z) = w + det, times 100/refactor
  when lambda = 0 (a percentage) and 1/refactor otherwise: drvarma's
  convention. The level's s.d. is therefore NOT the one of -f's table (the
  delta-method s.e. in z units) but the theoretical SE of the band in y*
  units, scaled.
* **The standard deviations: no second route.** The error of
  y*(n+h) − y*(n+h−k) has weights G_m − G_{m−k}, G_{<0} = 0, on the same level
  maps G_m as the band (level_error_map; forecast_arrays keeps them, `_G` and
  `_Sig`, as the C keeps Gs and Sig): k = 1 is the period variation, k = freq
  the annual one. `_fuf_sd` is fuf_var_k with its order of sums.
* **ERR** is the one-step level error G_0 a_t: the residual itself for the Y2
  block (nabla Y2 is in levels one step ahead), and a_W − B2' a_∇Y2 for Y1.
  The residuals are the ones forecast_vec is handed: the fit's without -O,
  and with -O g those of the data cut at the origin with the estimation's
  parameters (CutFit, §14). So with `-estwin E -O -1`, tracking, the
  observations that arrived after the window carry their one-step error:
  ERR is how a tool downstream follows the model. The first observation of
  the input, which the difference consumes, has no ERR.
* **Not ported, because the port has no such route:** the C's refusal with
  -differenced ("no FORECAST REPORT: with -differenced the levels of the Y2
  block are unknown"; the .pre route is always in levels), its `bt_on` = 0
  branch (lambda = 1, refactor = 1, no det: the .inp route) and its guard
  M >= 64 (a stack buffer of the C).

Homologation (tests/test_fuf_report.py). On Linux x86_64 with GSL the .out of
the fifteen -f cases of the oracle is the C's at e964abd byte for byte after
golden.sh's filter, whole: fc201, fc211, fcpre, ewin, e1fc, dfc, dfcmon,
e1sfc, dcpfc, b40 (their stored .out, cut with 0.12/0.13, were cut again:
SOURCE) and ew45, ew45o46, ew45o51, ew45end, ew40. They cover annual,
quarterly and monthly calendars, logarithms (E1: the factor is 100) and
deterministic terms; no fixture has a refactor other than 1, so the division
by refactor is checked by what it must preserve (test_the_scale: with
refactor 10 or 100 the variations are still the differences of BoxCox(level),
and the level's s.d. still the band's) and was compared with the C once, by
hand (2026-11-30: E1 with refactor 100, mink-muskrat with refactor 10, annual
and relabelled monthly: the tables byte-identical). Off the oracle's platform
the table is compared to 1e-2 relative, and the window-45 cases, one
trajectory of the search (§14, tests/test_origin.py), are skipped; the
identities of the C's battery (run_tests.sh 8af) and the test of tracking
hold everywhere.
