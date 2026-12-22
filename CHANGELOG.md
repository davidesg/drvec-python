# Changelog

## 0.2.0 — unreleased

**The exact likelihood, as the C's corrected default.** drvec C's `-m 1`
truncated the ξ sequence at 1e-3 from its first version (the line
`(met == 2) ? -1e-3 : 1e-3`, inherited from drvarma, was inverted), and the
port, which ports the default only, truncated too (`XITOL = +1e-3`). drvec C
0.14 makes `-m 1` the exact likelihood, as designed, and the port follows:
`XITOL = -1e-3` (`loglik.py`). The report says "Exact … (Mauricio 1997)" and
the gate's note on the fit's truncated logL appears only when the fit
truncates, as in the C. `-m 2`, now the approximate, is still not ported.
The vendored C comes from that atsw-gui commit, drvec C 0.14 (it was 0.13,
800a540), and `c_engine.C_VERSION` is 0.14. The oracle cases are cut again
with it (`tests/data/oracle/SOURCE`): 83 of the 100 files move, 30 of them
in numbers, all models with q >= 1. On the MA wall the fit moves most: case 1
(`2 1 1 -case 2`) goes from logL 6.478620 to 5.918932 and its winner from
`cold` to `nested`; E1's fit from 773.1128 to 773.5834, and its gate, NOT
VERIFIED by -4.1e-6 with the truncation, is VERIFIED. The port's files equal
the C's on every case, byte for byte after golden.sh's filter.
Study: atsw-gui `engines/drvarma/docs/ESTUDIO-xitol.md`.

## 0.1.3 — 2026-12-18

Three changes of drvec C 0.14 (atsw-gui `e964abd`, unpublished); the port's
files equal the C's on them (`tests/test_origin.py`,
`tests/test_fuf_report.py`; five new oracle cases cut with that C and ten
`.out` cut again with it: `tests/data/oracle/SOURCE`).

- **The head of fuf's table in English**, with the C (atsw-gui, 30-nov-2026):
  `QUARTER /MONTH` and `ANNUAL` for `TRIMEST /MONT` and `ANUAL`. The widths
  do not move; the fifteen oracle `.out` change in those two lines only.

- **fuf's FORECAST REPORT in the `.out`** (`forecast.fuf_report`, the C's
  `write_fuf_report`; `docs/PORT.md` §15). After its own table, `-f H` writes
  the table fue/fuf, drtran and drvarma write, series by series: the last
  `H + 1` observations with their period and annual variation and their
  one-step error (ERR), then the `H` forecasts with the standard deviation of
  the level, of the period variation and of the annual one. The variations
  are on the transformed level, `y* = refactor·BoxCox(z)`, times
  `100/refactor` under a log (a percentage) and `1/refactor` otherwise; the
  level is in the series' own units. The two new standard deviations come
  from the same level maps `G_m` as the band (`G_m − G_{m−k}`), and ERR is
  `G_0 a_t`. With `-estwin E -O -1` (tracking) the residuals are those of the
  data cut at the origin, so the observations that arrived after the window
  carry their one-step error in ERR. **Every `.out` of a `-f` run gains those
  lines** (per series, `2H + 14`); the table above them, `<base>.forecast`,
  `<base>.recursive` and the accessors do not change. The `.out` of every
  `-f` case of the oracle, fifteen, is now the C's file whole.

- **`-O g`: the origin of the forecast report** (`fit(origin=g)`,
  `FitResult.forecasts(origin=g)`, `drvec-py ... -O g`). The report of `-f H`
  (the `.out`'s Forecast section and `<base>.forecast`) always left from the
  end of the estimation sample. `-O g` puts its origin at observation `g` of
  the input, and `-O -1` at the current end of the data, with the parameters
  and sigma2 of the estimation and the residuals computed on the data cut at
  the origin: the same option, with the same meaning, as in drtran and
  drvarma. With `-estwin E -O -1` it is tracking: new observations, the same
  model, the forecast from the last datum. Without `-O` nothing changes. The
  C's refusals and words: `-O` without `-f H` (exit 2), a value that is not an
  observation number or -1 (exit 1), and an origin outside 11..n, which the
  `.out` says and which writes no `<base>.forecast`.
- **BUG-68, inherited from the C and fixed with it: the rolling evaluation saw
  the data after each origin** (`bugs/drvec-c-eval-future`). `-estwin E -f H`
  took its residuals from ONE pass of the exact likelihood over the whole
  sample, with the window's parameters. The exact residual at the origin
  depends on the later data, those about to be scored too, so the published
  errors were too small: on mink-muskrat, `2 1 1 -case 2 -f 4 -estwin 45`,
  an RMSE 5 to 17 % below the cut sample's for the non-stationary series.
  Now Ybar and the residuals are rebuilt at each origin on the data cut
  there, with the parameters held (one likelihood per origin), as in drtran
  and drvarma. **`<base>.recursive` and the evaluation's summary change when
  the model has a moving average** (at q = 0 the recursion reads no residual:
  the stored oracle cases, all q = 0, do not move); the fit, `-f` and the rest
  do not change.
- Not moved: `csrc/`, the bundled C, stays at 0.13 (`800a540`), which runs
  the bootstraps only. Run by hand on a `-f` case it writes no FORECAST
  REPORT (and has BUG-68 and no `-O`); `tests/test_bundled.py` compares its
  three `-f` cases without the table.

## 0.1.2 — 2026-11-15

- **Files that do not share one rescaling factor are warned of, as in the C.**
  The system is built in w = refactor·BoxCox(z) units, so with `.pre` files of
  different factors each entry of B2 is its z-unit value times
  refactor_i / refactor_(Y1 block): beta printed -0.009955 for a relation that
  is (1, -0.9955). drvec C says so on stderr; the port said nothing
  (`bugs/py-pre-mixed-refactors-silent`). `read_pre` now raises a
  `RuntimeWarning` with the C's words (`drvec.data.MIXED_REFACTORS`).

## 0.1.1 — 2026-11-14

**macOS wheels for macOS 11, on Apple silicon and Intel.** The macOS wheels
are `macosx_11_0`, for arm64 and now also x86_64, the same floor as
atsw-gui's .dmg: GitHub retired the macos-14 runner on 2 November 2026, and
they are built on macos-15 (arm64) and macos-15-intel with
`MACOSX_DEPLOYMENT_TARGET=11.0`, with GSL 2.7.1 compiled from source for 11.0.
`tools/check_macos_minos.py` stops the workflow if any binary in a wheel asks
for a newer macOS than its tag. Until now the only macOS wheel was
`macosx_14_0_arm64`: an Intel Mac, or one before macOS 14, got the pure wheel,
and the bootstraps ran in Python instead of on drvec C. The code does not
change.

- **The tests measure whether they can demand the oracle's bytes**
  (`bugs/py-tests-exact-gsl-v3`, `bugs/py-tests-exact-libc`). On Linux
  x86_64 the suite compared byte for byte, assuming the oracle's trajectory;
  with Ubuntu 26.04's amd64v3 GSL, another glibc (Rocky 9, AlmaLinux 8) or
  musl (Alpine) it does not hold. `tests/conftest.py` now probes it (the port
  must write e1fit, e1fdh and e1seas as the oracle does, and drvec C proute):
  if the bytes match it compares bytes, otherwise it uses the tolerance it
  uses off Linux. `DRVEC_REQUIRE_EXACT=1` demands the bytes instead of
  measuring them, in tests.yml's reference job, now on ubuntu-24.04, the
  oracle's Ubuntu. Outside the exact tier, cprq's r = 0 row only checks the
  number of parameters: which start wins depends on the trajectory of drvec
  C's optimiser, which the port reproduces.
- **Repros for two drvec C defects the port inherits** (atsw-gui BUG-66,
  `-estwin` dates the sample from the wrong observation, and BUG-67, the
  `-fdhess` standard errors are not determined to the digits printed):
  `bugs/drvec-c-estwin-date` and `bugs/drvec-c-fdhess-step`, which exit 1
  while open.

## 0.1.0 — 2026-10-28

**The first release: the Python port of drvec C 0.13**, the VARMA-VEC of the
ATSW suite by exact maximum likelihood. `drvec.fit` (the VEC at a given rank:
alpha, beta, the short run, the restrictions on alpha, beta and Gamma with
their LR tests, forecasts and level responses), `drvec.rank_test` (the
sequential exact LR and its parametric bootstrap) and the `drvec-py` command,
which takes drvec C's arguments. On Linux x86_64 its files equal the C's byte
for byte on the oracle's commands; elsewhere to tolerance. The platform
wheels carry drvec C itself (`drvec/_bin`), on which the bootstraps run; the
pure wheel runs them in Python. The entries below are the port's development
diary, newest first.

- **`csrc/` from atsw-gui 800a540**, its main after PRs #93–#94: drvec C 0.13
  with BUG-64 fixed, the I(1, r) check before the rank bootstrap and the
  bootstrap block's text measured on Cavaliere, Rahbek and Taylor's (2012)
  design. The port follows the three:
  - **BUG-64** (`fit.make_admissible`): when no scaling of Lambda gives an
    admissible start, the last resort is Lambda = 0.05 [I_r; 0], with F and
    Theta shrunk as before. Ten oracles whose `cold` start found no admissible
    point now fit it (dboot, dcpfc, ddet201, ddet211, dfdh, dcpre, drank,
    dcprank, dfc, e1sfc): the search table changes, the optimum does not. In
    xdet the `cold` start reaches a better optimum, logL -17.7259 against
    -20.9312 (alpha error-correcting and significant), which `-multistart 30`
    did not find before; xdet.out is the new fit.
  - **The I(1, r) check** (`rank.i1r_check`, `rank.i1r_measure`): no sample
    is drawn from a model under H0 that is not I(1, r) (an AR root on the
    circle, or nabla Y2's long-run covariance singular); the `.out` says which
    and the `.boot` has no line for it. The C engine's hook expects the same
    comparisons to be skipped.
  - **The bootstrap block** no longer quotes HOMOLOGATION's "six times /
    four": rankboot, e1boot, cprboot and dboot carry the measured figures.
- **`csrc/` from atsw-gui abe6602**, its main after PRs #84–#86: drvec C 0.13
  with BUG-61, BUG-62 and BUG-63 fixed and `-gzero`. BUG-63 flushes the rank
  bootstrap's `.boot` line by line, so the C engine's progress
  (`c_engine.Job.wait`) now moves at every replication instead of every ~4 KB.
  `gzero.out` and `gzeroa.out` regenerated with it: each gains BUG-62's line,
  and nothing else moves (tests/data/oracle/SOURCE).
- **The residual block names its columns** (atsw-gui BUG-62,
  bugs/drvec-c-residual-labels). With r >= 1 the residuals drvec diagnoses
  are those of (nabla Y2, W): the last r columns are the innovations of
  beta'Y, not of the Y1 series, and the block printed them with no names. One
  line before "residual sd" names them, in the port as in the C; `csrc/` is
  vendored from atsw-gui e9304c6, and the 44 oracle `.out` files with r >= 1
  carry the line (tests/data/oracle/SOURCE).
- **The CLI with -irfboot and too few replications for bands** ends as the C
  does (`bugs/py-cli-irfboot-few`): exit 0, no `.irfboot` (the `.out` says
  "Too few replications for bands"), and the `.forecast`/`.recursive` after
  it written. It died writing None, left an empty `.irfboot` and skipped
  them. The library was not affected.
- **`-gzero i j`, entries of Gamma(k) held at zero** (`drvec.fit(...,
  gzero=[(i, j), ...])`, the CLI's `-gzero i j`): series j out of equation i's
  short run, every lag; with `alpha`/`weakex` the conditional model's joint
  restriction, its LR against the free VEC in the `.out` and in
  `report.restriction_lr` (kind "gzero" or "gzero+alpha", `FitResult.gz_df`).
  The port of drvec C's new option (atsw-gui 8626a2d, branch drvec-gamma-zero;
  csrc/ re-vendored from it, only drvec.c moves); the
  oracle's `gzero.out` and `gzeroa.out` are byte-identical, and in two series
  `-gzero 1 2 -weakex 1` is `-xsys 1` (tests/test_options.py). For sima's
  `test_restriction(gamma=...)`: the shakedown of sima 0.2.0, Martín Manjón
  and Treadway (1997), the conditional model R0T | (R30, R3).

- `drvec.to_levels_varma(fit)` (PLAN-vec A4): the fitted VEC as a VARMA in
  levels, forecast by drvarma's `forecast_given` (drvarma >= 0.3.0); it
  agrees with drvec's own `-f` to 1e-12 relative on every golden `.forecast`
  (docs/API.md). drvec's forecaster stays, under byte identity, and is now
  one computation: `forecast_arrays` computes, `forecast_vec` prints the
  `.out` section and the `.forecast` from its numbers.
- **drvec C inside the wheels** (PLAN-vec B5). The C sources of drvec 0.13
  and the `lib/` pieces it links (optim, diagmv, fuedet) are vendored in
  `csrc/`, byte for byte from atsw-gui 7ec4bf7 (0.13 with BUG-61 fixed;
  ae95446 until 2026-10-18): `csrc/VENDORED.json` records
  the commit and each file's sha256, `tests/test_vendored.py` checks them,
  and `tools/vendor_drvec_c.py --repo --commit` refreshes the copy and the
  manifest together. `setup.py` builds the executable (`csrc/build_drvec.py`:
  the Makefile's units and flags, GSL static) into the package as
  `drvec/_bin/drvec` (`drvec.exe`), which `c_engine` finds after
  `DRVEC_BIN`. The wheels: `py3-none-<platform>` for Linux x86_64 and
  aarch64 (manylinux, GSL 2.7.1 from source), macOS arm64 (the same) and
  Windows AMD64 (MinGW-w64 and MSYS2's GSL, `-static`), plus the pure
  `py3-none-any` wheel (`DRVEC_NO_C=1`) as the fallback and the sdist, which
  builds the C when it finds a compiler and GSL. `DRVEC_REQUIRE_C=1` turns
  a failed C build into an error (the wheels and the CI set it). On Linux
  x86_64 the wheel's binary writes the oracle's files byte for byte
  (`tests/test_bundled.py`, nineteen oracle commands); every wheel's smoke
  test runs a bootstrap through it and the C-path tests. The CI no longer
  builds the C from atsw-gui: it builds the vendored copy, on Windows too.
- **drvec C on Windows** (2026-10-18). drvec C 0.13 as vendored from ae95446
  never finished a bootstrap on Windows: its two generators held their
  64-bit state in an `unsigned long`, 32 bits there (`bugs/drvec-c-rng-long32`,
  found by the Windows wheel's smoke test). Fixed in the C as atsw-gui
  BUG-61 (7ec4bf7, `uint64_t`), before drvec-v0.13's tag, and re-vendored. On
  Linux x86_64 the fixed oracle writes ae95446's 83 files byte for byte
  (`tests/data/oracle/SOURCE`). The Windows wheel is built again by publish.yml with
  its smoke job, `c_engine.find()` no longer refuses drvec C on Windows (the
  banner cannot tell the fixed build from the old one, so a hand-built
  `DRVEC_BIN` from before the fix would still hang there), and tests.yml
  builds the C on Windows (MinGW-w64, MSYS2's GSL).
- `c_engine.Job.wait` reads the growing `.boot` in binary, with its offset
  in bytes (`bugs/py-boot-tail-crlf`). On Windows the C writes CRLF, text
  mode delivered one character less per line than the bytes read, and the
  next read began inside lines already delivered: `rank_test(engine="auto")`
  failed on a fragment such as `8938564272` (tests.yml on windows-latest,
  Python 3.10, the first run with the C there). Intermittent: it needs the C
  to write between two polls.
- The package: Python on drvarma's exact likelihood and fue's reader.
  Its oracle is drvec C 0.13 (atsw-gui ae95446; milestones 1-4 were
  homologated against drvec-v0.12, which 0.13 reproduces on them).
- Milestone 1: the VEC cast (`vec_shootx`), the cold and Johansen starts, `est`
  on drvarma's optimiser with the BFGS standard errors, the C's r = 0 ladder with
  its entry gate, the route-(B) profile and the four-start search, the sequential
  rank test with the parametric bootstrap and its `.boot` file. Public API:
  `drvec.fit(pre_files, p, q, r, case=2)` and `drvec.rank_test(pre_files, p, q,
  case=2, bootstrap=B)`. Homologated against the oracle's two milestone runs
  (bit-identical except Johansen's eigenproblem, docs/PORT.md).
- `tools/time_bootstrap.py`: the bootstrap's cost against the C's, split into
  the cast, the compiled likelihood and the rest; `--case e1` (M = 3).
- Milestone 2: the `.out` writer (`FitResult.out_text`, `RankTest.out_text`),
  byte-identical to the oracle's on every PRE_CASE of its golden set;
  `fit(..., fixb2row=, nodrift=, case="pre", trend=, xsys=, xpre=, xlink=,
  irfboot=)`; Johansen's seed through GSL (ctypes) when libgsl is present
  (from drvarma's engine since, below);
  the tests exact on Linux x86_64 and on a tolerance tier elsewhere.
- Milestone 3: `fit(..., fdhess=True)` (the finite-difference Hessian s.e.),
  `alpha=`, `weakex=`, `fixb2=` (restrictions with their LR against the free
  model), `forecast=H` and `estwin=E` (`FitResult.forecast_text`,
  `recursive_text`), `multistart=n` (also in `rank_test`), `drvec.rungs()`;
  the command line `drvec-py` (the C's .pre-route syntax and products). Every
  oracle case byte-identical on Linux x86_64. C defect found: -alpha accepts a
  rank-deficient A (bugs/drvec-c-alpha-rank).
- Milestone 4: `rank_test(..., case="pre")` and `rank_test(..., nodrift=[i])`
  (also with `bootstrap=N`; the CLI's `-lrtest -case pre`/`-nodrift`, with the
  C's warning on the mixed case); the entry gate with its optimality
  certificate in a plain fit at the diagonal rung (`FitResult.gate`). Every
  oracle case byte-identical on Linux x86_64 but one bootstrap replication of
  cprboot.boot, where the C reuses the previous replication's ladder: C defect
  bugs/drvec-c-ladder-key.
- Milestone 5: deterministic variables in a `.pre` (impulse, compimp, step,
  ramp, easter, trend, cos, sin, alter): each file's component subtracted from
  w and added back to the forecasts in levels; `-xpre` inputs with an ARMA
  model (the presample backcast, xl_backcast) and with deterministic
  variables. The `.pre` files are read and cast by fue (`fue.load`,
  `fue.cast_us.cast_us_py` with the non-stationary operator emptied:
  `drvec.data.levels_cast`), as in drtran-python; fue is a runtime dependency.
  (A first version transcribed the C's reader, `drvec.prefile`; it was
  removed.) The component follows fue's rule (a rational term truncated at
  40 lags, the variables summed and subtracted once), and every oracle case
  is byte-identical on Linux x86_64 with GSL, the BUG-40 case included (b40,
  b40rank: a step with delta 0.95, 52 periods on).
- The oracle is drvec C 0.13 (atsw-gui ae95446; the tag drvec-v0.13 comes
  with the release) and fue is required at >= 0.1.18: both build a .pre's
  deterministic component with the suite's one routine (atsw-gui
  lib/fuedet). BUG-40 -- drvec C 0.12 applied the exact filter where fue
  truncates at 40 lags, and fue <= 0.1.17 subtracted one variable at a time
  -- is closed by agreeing with fue. Milestone 5's oracle files regenerated
  (24 of 30; those of milestones 1-4, without deterministic variables, are
  byte-identical under 0.13 and were kept); the BYTE/FUE split of
  tests/test_m5.py and tests/cdet.py, the C's old exact component, removed.
- Johansen's seed and the printed eigenvalues come from GSL through
  drvarma's compiled engine (`drvarma._engine.gensymmv` and `eigen_nonsymm`,
  drvarma >= 0.3.0), on every platform drvarma ships a binary wheel for;
  `drvec._gsl` no longer looks for a system libgsl through ctypes, and the CI
  installs none. Without drvarma's engine, scipy's `eigh` and numpy's
  `eigvals` as before (decided 2026-10-15, TODO.md). Verified bit-identical
  to the ctypes path on Linux x86_64 before removing it: the full suite with
  `--runslow`, with every call solved both ways and compared with `==` --
  271 generalized eigenproblems (190 with M = 2, 81 with M = 3) and 117
  nonsymmetric ones (n = 2, 3, 4, 6), all equal; the suite is unchanged,
  byte-identical to the oracle.
- Packaging for PyPI (not published; the suite is released together): the
  name `drvec`, the metadata (description, keywords, classifiers for Python
  3.10-3.13, URLs, `license-files`), `MANIFEST.in` (the sdist carries the
  docs and the test suite with its public data; not TODO.md, tools/, bugs/),
  a README for the PyPI page with absolute links, and `publish.yml`: on a
  `v*` tag, the platform wheels (above), the pure wheel and the sdist,
  `twine check`, a check that nothing private ships, every one
  smoke-tested on Python 3.10 and 3.13, then trusted publishing. The tests can run against the installed package
  (`DRVEC_TEST_INSTALLED=1`; the CI does), and `tests.yml` has a manual run
  that builds fue and drvarma from git refs, to measure off the oracle's
  platform before they are released.
- **What sima 0.2.0 needs from the engine** (PLAN-vec A1-A3, B; none of it
  changes a number: the suite is byte-identical to the oracle as before).
  - The accessors (A1): `FitResult.alpha`, `beta2`, `beta`, `Pi`, `gamma`,
    `theta`, `Q`, `Sigma`, `means`, `delta`, `residuals` (with
    `residual_names`), `stationary` (the VARMA on Ybar); `level_irf(K)`,
    `fevd(K)`, `long_run()` (gain, mean lag); `irf_bands()`;
    `diagnostics()` (Hosking's Q and the multivariate JB with their df and
    p-values); `forecasts(H)` (point, bands, s.e. and dates); and
    `restriction_lr` (the LR with its df and p-value). Each comes from the
    routine that prints it (`report.level_irf_numbers`,
    `multivariate_numbers`, `restriction_lr`; `forecast.forecast_arrays`,
    from which `forecast_vec` prints the files), and `tests/test_accessors.py`
    checks every one against the printed number on every golden fit.
  - The parallel bootstrap (A2): `rank_test(..., workers=)` and
    `fit(..., irfboot=N, workers=)`. The samples are drawn in sequence, in the
    C's order, and refitted in a process pool (`drvec.parallel`); a refit
    draws no random numbers (checked: the only consumer of the generator is
    `simulate_h0`), so `workers=1` and `workers=4` give the same `.out`,
    `.boot` and `.irfboot` byte for byte (`tests/test_parallel.py`). Default
    `DRVEC_WORKERS`, else the cores less one. The `-irfboot` bootstrap gains
    `progress(b, ok)`; the rank test's `progress` is now also called for a
    replication whose sample could not be drawn (simfail).
  - `seed=` on both bootstraps (A3), the C's 987654321 by default.
  - drvec C as the bootstrap engine (B): `drvec.c_engine` finds the binary
    (`DRVEC_BIN`, a binary bundled at `drvec/_bin/drvec`, `drvec` on the PATH,
    the ATSW install directory), refuses any version but 0.13, translates the
    call into the C's argv (the inverse of the CLI's parser), runs it in a
    folder and reads its `.boot` and `.irfboot` back into the same
    `RankTest`/`FitResult`. `engine="auto" | "python" | "c"` on both
    bootstraps (`DRVEC_ENGINE`; "auto" takes the C when it matches). Every
    result carries `provenance` (engine, version, path, backend, platform
    tier, workers, seed). On Linux x86_64 the two engines give the same bytes
    (`tests/test_c_engine.py`), except the C's BUG-60 replication of cprboot.
  - `docs/API.md`; `tools/time_bootstrap.py --engines` measures the engines.
