"""The scientific guards, checked against the shipped cache.

Each of these encodes a failure that actually reached a committed analysis.
They are the reason the tuning is constrained rather than a free minimisation
of MAE.
"""
from __future__ import annotations

import numpy as np
import pytest

from conftest import CLASSICAL, LINES, STD_RATIO_HI, STD_RATIO_LO, mae, mae_scalefree, std_ratio

BASE = "Cubic (LR)"          # the no-deconvolution baseline


# ── guard 1: amplitude ────────────────────────────────────────────────────────
@pytest.mark.parametrize("method", CLASSICAL)
def test_classical_methods_preserve_amplitude(method, reconstructions, x_high, valid):
    """No published classical method may rescale its input.

    Measured against the method's own input (cubic LR on the same scale), not
    the target: on the common flux scale a correctly scaled prism spectrum
    carries ~1/3 of the grating's std because its lines are broad, so the
    target is the wrong yardstick (changed 2026-11-30).

    Regression: Wiener tuned to snr=0.8 had DC gain 0.444 and scored best on
    MAE while sitting at 42% of the reference's amplitude.
    """
    r = (std_ratio(reconstructions[method], x_high, valid)
         / std_ratio(reconstructions[BASE], x_high, valid))
    assert STD_RATIO_LO <= r <= STD_RATIO_HI, \
        f"{method} amplitude over its input {r:.3f} outside [{STD_RATIO_LO}, {STD_RATIO_HI}]"


def test_ml_line_flux_deficit_is_still_present(fits):
    """SR2 recovers less integrated line flux than the reference; classical do not.

    A characterisation test.  The amplitude diagnostic on the common flux
    scale is integrated line flux (``metrics.line_flux_ratio``), and the paper
    says SR2 sits near 0.8 of it while every classical deconvolver keeps the
    flux.  If SR2 is retrained and this fails, the claim needs revisiting
    rather than the test being deleted.
    """
    from specsrbench.metrics import line_flux_ratio
    sr2 = line_flux_ratio(fits, "ML (SR2)", LINES)
    assert sr2 < 0.9, f"SR2 now recovers {sr2:.2f} of the line flux"
    for m in ("Cubic (LR)", "Wiener", "Tikhonov", "TV", "R-L", "Sparse"):
        r = line_flux_ratio(fits, m, LINES)
        assert 0.9 <= r <= 1.3, f"{m} line-flux ratio {r:.2f}"


# ── guard 2: line preservation ────────────────────────────────────────────────
@pytest.mark.parametrize("method", CLASSICAL)
def test_classical_methods_do_not_destroy_lines(method, fits):
    """A filter that erases the lines scores well on MAE. Regression: Tikhonov
    at lam=1e6 reached the best MAE with median Halpha S/N of 0.75."""
    key = {"Wiener": "Wiener", "Tikhonov": "Tikhonov", "TV": "TV",
           "R-L": "R-L", "Sparse": "Sparse", "Wiener + MF": "Wiener + MF"}[method]
    for line_key in LINES:
        got = np.nanmedian(fits[f"{key}_{line_key}_sn"])
        base = np.nanmedian(fits[f"{BASE}_{line_key}_sn"])
        assert got >= 0.5 * base, \
            f"{method}/{line_key}: median S/N {got:.2f} vs baseline {base:.2f}"


# ── guard 3: must not blur ────────────────────────────────────────────────────
def _fwhm_bias(fits, method):
    bias = []
    for line_key in LINES:
        hr_sn = fits[f"HR target_{line_key}_sn"]
        sm, sh = fits[f"{method}_{line_key}_sigma"], fits[f"HR target_{line_key}_sigma"]
        m = np.isfinite(hr_sn) & (hr_sn > 5) & np.isfinite(sm) & np.isfinite(sh)
        if m.sum():
            bias.append(np.median(2.355 * (sm[m] - sh[m])) * 1000)
    return float(np.mean(bias))


@pytest.mark.parametrize("method", CLASSICAL)
def test_deconvolution_does_not_broaden_lines(method, fits):
    """A deconvolution must not leave lines wider than doing nothing.

    Regression: the unit-gain Wiener filter has max(W)/W(0) == 1 for every
    snr <= 1, making it a pure low-pass.  Tuned on MAE alone it landed at
    snr=0.3 and broadened lines to 55 nm against a 30 nm baseline.
    """
    got, base = _fwhm_bias(fits, method), _fwhm_bias(fits, BASE)
    assert got <= base * 1.10, \
        f"{method} FWHM bias {got:.1f} nm exceeds the no-deconvolution baseline {base:.1f} nm"


def test_wiener_filter_can_amplify(cache):
    """The shipped Wiener setting must actually deconvolve, not just smooth."""
    import json

    import specsrbench.classical  # noqa: F401  (the package must be importable)
    params = json.loads((cache / "classical_params.json").read_text())
    snr = params["tuned"]["wiener"]["snr"]
    f = np.fft.rfftfreq(params["tuned"]["wiener"]["segment_len"])
    H = np.exp(-2.0 * (np.pi * f * 25.0) ** 2)
    W = H / (H ** 2 + 1.0 / snr)
    assert W.max() / W[0] > 1.0, \
        f"Wiener at snr={snr} is a pure low-pass (max gain {W.max() / W[0]:.3f}); it cannot sharpen"


# ── the headline result ───────────────────────────────────────────────────────
def test_scalefree_spread_is_small(reconstructions, x_high, valid):
    """The paper's claim: on a scale-free metric no method stands out."""
    vals = {k: mae_scalefree(v, x_high, valid) for k, v in reconstructions.items()}
    spread = (max(vals.values()) - min(vals.values())) / min(vals.values())
    assert spread < 0.05, f"scale-free spread is {spread:.1%}, paper claims ~1%"


def test_ml_leads_pixel_metrics_only_marginally(reconstructions, x_high, valid):
    """SR2 is first on raw and scale-free MAE, by at most a few percent.

    Until 2026-11-30 the paper said SR2 led raw MAE by 30% and ranked seventh
    scale-free.  Both came from scoring classical outputs in the prism's
    z-score units; on the common flux scale SR2 leads both, narrowly.
    """
    for metric in (mae, mae_scalefree):
        vals = {k: metric(v, x_high, valid) for k, v in reconstructions.items()}
        best = min(vals, key=vals.get)
        assert best == "ML (SR2)", f"{metric.__name__}: {best} now leads"
        classical = min(v for k, v in vals.items() if k != "ML (SR2)")
        lead = 1.0 - vals["ML (SR2)"] / classical
        assert 0.0 < lead < 0.03, f"{metric.__name__}: SR2 leads by {lead:.1%}"


def test_summary_csv_matches_recomputation(cache, reconstructions, x_high, valid):
    """The committed summary must agree with a fresh computation."""
    import csv
    path = cache / "summary_final.csv"
    if not path.exists():
        pytest.skip("summary_final.csv not present")
    rows = {r["Method"]: r for r in csv.DictReader(path.open())}
    for name, arr in reconstructions.items():
        if name not in rows:
            continue
        assert float(rows[name]["MAE"]) == pytest.approx(mae(arr, x_high, valid), abs=1e-3)
        assert float(rows[name]["MAE_scalefree"]) == pytest.approx(
            mae_scalefree(arr, x_high, valid), abs=1e-3)
        assert float(rows[name]["std_ratio"]) == pytest.approx(
            std_ratio(arr, x_high, valid), abs=1e-3)


# ── guard 4: must not merge a resolvable line pair ────────────────────────────
# Guards 1-3 are all statistics of a Gaussian fitted to a single line, and a
# Gaussian fitted to a *blended* doublet has much the same amplitude, S/N and
# width as one fitted to a separated pair.  All three passed while Wiener,
# Tikhonov and Wiener+TV resolved the [OIII] doublet in 0% of the spectra where
# their own input resolves it in 43%.  Peak structure is the only thing that
# sees this, so it is measured from peaks and not from a fit.
OIII_5007 = 0.5007
PAIR_MIN_UM = 3.0


def _pair_resolved(y, wave, z_i):
    from scipy.signal import find_peaks

    c = OIII_5007 * (1.0 + z_i)
    m = (wave >= c - 0.045) & (wave <= c + 0.045)
    seg = np.asarray(y)[m]
    if seg.size < 5 or not np.isfinite(seg).all() or np.nanmax(seg) <= 0:
        return False
    pk, _ = find_peaks(seg, prominence=0.10 * np.nanmax(seg))
    return len(pk) >= 2


@pytest.fixture(scope="session")
def pair_survival(cache, wave, x_high, reconstructions):
    """Fraction of resolvable [OIII] pairs each method keeps resolved.

    Selection is on the grating truth alone -- the pair must actually be there
    to be destroyed -- over the part of the band where it is wider than the LSF.
    """
    z = np.load(cache / "z_test.npy")
    idx = [i for i in np.where(OIII_5007 * (1.0 + z) > PAIR_MIN_UM)[0]
           if _pair_resolved(x_high[i], wave, z[i])]
    assert len(idx) > 30, f"only {len(idx)} resolvable pairs; the guard is toothless"
    return {k: float(np.mean([_pair_resolved(v[i], wave, z[i]) for i in idx]))
            for k, v in reconstructions.items()}


@pytest.mark.parametrize("method", CLASSICAL)
def test_deconvolution_does_not_merge_close_line_pairs(method, pair_survival, cache):
    """A filter must not destroy a separation carried by its own input.

    A method is allowed to fail this only if the tuner recorded that no setting
    passes it -- an undocumented failure means the caches drifted from the
    parameters, which is exactly how the merging methods reached the paper.
    """
    import json

    got, base = pair_survival[method], pair_survival[BASE]
    if got >= base:
        return
    key = {"Wiener": "wiener", "Tikhonov": "tikhonov", "TV": "tv",
           "R-L": "rl", "Sparse": "sparse", "Wiener + MF": "mf"}[method]
    failed = json.loads((cache / "classical_params.json").read_text()).get(
        "failed_guards", {})
    assert key in failed, (
        f"{method} keeps only {got:.0%} of resolvable pairs against a "
        f"{base:.0%} no-deconvolution baseline, and no failure is recorded "
        f"for it in classical_params.json")


def test_the_merging_guard_has_teeth(pair_survival):
    """At least one method must beat the baseline, or the measure is degenerate."""
    base = pair_survival["Cubic (LR)"]
    better = [k for k, v in pair_survival.items() if v > base]
    assert better, "no method exceeds the no-deconvolution pair baseline"
