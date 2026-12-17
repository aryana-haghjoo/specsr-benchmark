"""The results prose must match the cache, not just the summary table.

The global-fidelity table has been guarded since the first rebuild and stayed
correct.  The paragraphs around it were not guarded, and after the classical
methods were retuned every classical number in Sections 4.3-4.7 was left
quoting the pre-retune cache -- line S/N ratios, detection fractions,
false-detection rates, FWHM biases, flux-ratio rankings and the redshift bins.
Two of those stale numbers had also inverted a qualitative claim.  These tests
recompute each quoted quantity and assert the manuscript states it.

On 2026-10-01 the prose was cut back to one or two rounded numbers per claim,
the rest being left to the figures and tables.  Where a number left the text
its string guard went with it, but the *claim* the sentence still makes is
recomputed here -- "every classical method falls below the reference" is as
easy to leave stale as "$0.22$ to $0.71$" was.
"""
from __future__ import annotations

import re

import numpy as np
import pytest

from conftest import REPO, SRC

PAPER = REPO / "paper" / "paper.tex"
LINES = ["Halpha", "Hbeta", "OII3727", "OIII5007"]
# snr.npz key prefix -> fit_params_cache.npz method name
SNR_KEY = {"LR": "Cubic (LR)", "Wiener": "Wiener", "Tikhonov": "Tikhonov",
           "TV": "TV", "RL": "R-L", "Sparse": "Sparse", "MF": "Wiener + MF",
           "SR2": "ML (SR2)"}
CLASSICAL = [k for k in SNR_KEY if k != "SR2"]


@pytest.fixture(scope="module")
def tex():
    if not PAPER.exists():
        pytest.skip("paper.tex not present")
    from conftest import strip_rev
    return strip_rev(PAPER.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def snr(cache):
    return np.load(cache / "snr.npz", allow_pickle=True)


@pytest.fixture(scope="module")
def fits(cache):
    return np.load(cache / "fit_params_cache.npz", allow_pickle=True)


def _states(tex, value, fmt=".2f"):
    return f"${value:{fmt}}$" in tex


def _said(tex, text):
    """``text`` appears verbatim, except that any space may be a line break."""
    return re.search(re.escape(text).replace(r"\ ", r"\s+"), tex) is not None


# ── per-line S/N (Section 4.3) ────────────────────────────────────────────────
@pytest.fixture(scope="module")
def snr_ratios(snr):
    """Median per-spectrum S/N ratio vs the HR reference, over the HR>5 subset."""
    out = {}
    for key in SNR_KEY:
        out[key] = []
        for line in LINES:
            hr, me = snr[f"HR_{line}"], snr[f"{key}_{line}"]
            sel = np.isfinite(hr) & (hr > 5) & np.isfinite(me)
            out[key].append(float(np.median(me[sel] / hr[sel])))
    return out


def test_sr2_line_snr_ratios(tex, snr_ratios):
    sr2 = dict(zip(LINES, snr_ratios["SR2"]))
    assert min(sr2.values()) > 1, "SR2 no longer exceeds the reference for every line"
    ha = sr2.pop("Halpha")
    assert _said(tex, f"by a factor of ${ha:.2f}$ for \\ha"), \
        f"paper does not state SR2's Halpha S/N ratio {ha:.2f}"
    assert round(ha) == 3, f"abstract says three times the reference's; it is {ha:.2f}"
    lo, hi = min(sr2.values()), max(sr2.values())
    assert _said(tex, f"${lo:.1f}$--${hi:.1f}$ for the others"), \
        f"paper does not state the other lines' S/N ratios {lo:.1f}-{hi:.1f}"


def test_classical_line_snr_range(tex, snr_ratios):
    arr = np.array([snr_ratios[k] for k in CLASSICAL])
    assert arr.max() < 1, f"a classical method exceeds the reference ({arr.max():.2f})"
    assert _said(tex, "every classical method falls below the grating reference "
                      "for every line")


# ── amplitude recovery (Sections 4.3 and 5) ───────────────────────────────────
@pytest.fixture(scope="module")
def amp_recovery(fits):
    out = {}
    for line in LINES:
        h = fits[f"HR target_{line}_amp"]
        s = fits[f"ML (SR2)_{line}_amp"]
        hs = fits[f"HR target_{line}_sn"]
        v = np.isfinite(h) & np.isfinite(s) & (hs > 5) & (h != 0)
        out[line] = 100.0 * float(np.median(s[v] / h[v]))
    return out


def test_peak_amplitude_is_not_quoted_as_the_deficit(tex, amp_recovery):
    """The deficit is quoted in integrated flux, which the joint fit measures.

    The peak-amplitude ratio (about half until 2026-11-30) mixes the flux
    deficit with SR2's 20-30% excess width, and stopped being quoted.
    """
    assert "about half the reference value for \\ha" not in tex
    assert max(amp_recovery.values()) < 70


# ── detection fractions (Section 4.3) ─────────────────────────────────────────
def test_detection_fractions(tex, snr):
    def frac(key, line):
        return 100.0 * float(np.nanmean(snr[f"{key}_{line}"] > 5))

    for line in ("Hbeta", "OII3727"):
        sr2, hr = frac("SR2", line), frac("HR", line)
        assert sr2 > hr, f"SR2 no longer out-detects the reference for {line}"
        assert _said(tex, f"${sr2:.0f}\\%$ against ${hr:.0f}\\%$"), \
            f"paper does not state the {line} detection fractions {sr2:.0f}% / {hr:.0f}%"
    hi = max(frac(k, line) for k in CLASSICAL for line in ("Hbeta", "OII3727"))
    assert _said(tex, f"the classical methods reach at most ${hi:.0f}\\%$"), \
        f"paper does not state the classical weak-line detection ceiling {hi:.0f}%"


# ── false-detection rates (Section 4.4) ───────────────────────────────────────
@pytest.fixture(scope="module")
def fdr(fits):
    out = {}
    for key, name in SNR_KEY.items():
        out[key] = []
        for line in LINES:
            h = fits[f"HR target_{line}_sn"]
            s = fits[f"{name}_{line}_sn"]
            v = np.isfinite(h) & (h < 3) & np.isfinite(s)
            out[key].append(float(np.mean(s[v] > 5)))
    return out


def test_sr2_weak_line_fdr(tex, fdr):
    hb, oii = (fdr["SR2"][LINES.index(k)] for k in ("Hbeta", "OII3727"))
    assert len(re.findall(rf"reaches \${hb:.2f}\$ and \${oii:.2f}\$", tex)) == 1, \
        f"results do not state the SR2 weak-line FDRs {hb:.2f} / {oii:.2f}"
    assert round(oii, 1) == 0.4, "paper says roughly two in five for [O II]"


def test_strong_line_fdr_band(tex, fdr):
    """For Halpha and [O III] every method, SR2 included, sits in one band."""
    arr = np.array([[fdr[k][LINES.index(line)] for line in ("Halpha", "OIII5007")]
                    for k in SNR_KEY])
    band = f"${arr.min():.2f}$--${arr.max():.2f}$"
    assert tex.count(band) == 1, \
        f"results do not state the strong-line FDR band {band}"


def test_no_classical_method_exceeds_the_stated_weak_line_fdr(tex, fdr):
    arr = np.array([fdr[k] for k in CLASSICAL])
    worst = max(arr[:, LINES.index("Hbeta")].max(), arr[:, LINES.index("OII3727")].max())
    stated = [float(v) for v in
              re.findall(r"No classical method exceeds \$([0-9.]+)\$", tex)]
    assert len(stated) == 1, "paper does not bound the classical weak-line FDR"
    for v in stated:
        assert worst <= v < worst + 0.01, \
            f"paper bounds the classical weak-line FDR at {v}, cache says {worst:.3f}"


# ── are SR2's weak-line "false detections" false? (Section 4.4) ───────────────
# "Grating S/N < 3" is a limit of the reference, not proof that no line is
# there.  Stacking the grating spectra of exactly the spectra SR2 flags shows
# the lines are mostly real: SR2's fault is their significance.  Until
# 2026-10-26 the paper called them hallucinations on the strength of the FDR
# alone, and explained the strong-line FDR floor as the fit inventing lines
# when a quarter of that floor is the grating missing the pixel.
REST_UM = {"Halpha": 0.65628, "Hbeta": 0.48613, "OII3727": 0.3728, "OIII5007": 0.50068}


def _stack_sigma(arr, idx, z, wl, lam0, half=3000.0, nbin=81, core=400.0,
                 side=(1200.0, 3000.0)):
    """Line amplitude and significance of the rest-frame mean stack of ``arr[idx]``."""
    v = np.linspace(-half, half, nbin)
    rows = []
    for i in idx:
        lo = lam0 * (1 + z[i])
        if not wl[0] < lo < wl[-1]:
            continue
        vv = (wl / lo - 1) * 299792.458
        ok = np.isfinite(arr[i]) & (np.abs(vv) < 1.5 * half)
        if ok.sum() >= 10:
            rows.append(np.interp(v, vv[ok], arr[i][ok], left=np.nan, right=np.nan))
    rows = np.array(rows)
    m = np.nanmean(rows, 0)
    e = np.nanstd(rows, 0) / np.sqrt(np.sum(np.isfinite(rows), 0))
    c, s = np.abs(v) < core, (np.abs(v) > side[0]) & (np.abs(v) < side[1])
    amp = np.nanmean(m[c]) - np.nanmean(m[s])
    err = np.sqrt(np.nanmean(e[c] ** 2) / c.sum() + np.nanmean(e[s] ** 2) / s.sum())
    return float(amp), float(amp / err)


def _rate(sn, sel):
    """Fraction of ``sel`` with a finite S/N above 5."""
    ok = sel & np.isfinite(sn)
    return float(np.mean(sn[ok] > 5))


@pytest.fixture(scope="module")
def weak_audit(cache, fits):
    from specsrbench.data import load_cache
    c = load_cache(cache)
    wl, z = np.asarray(c.wl_high, float), np.asarray(c.z, float)
    valid = np.asarray(c.valid, bool)
    hr, sr2 = np.asarray(c.x_high, float), np.asarray(c.arrays["SR2"], float)

    def covered(lam0):
        return np.array([wl[0] < lam0 * (1 + zi) < wl[-1]
                         and valid[i][np.argmin(np.abs(wl - lam0 * (1 + zi)))]
                         for i, zi in enumerate(z)])

    out = {}
    for line, lam0 in REST_UM.items():
        h, ha = fits[f"HR target_{line}_sn"], fits[f"HR target_{line}_amp"]
        s, lr = fits[f"ML (SR2)_{line}_sn"], fits[f"Cubic (LR)_{line}_sn"]
        cov = covered(lam0)
        den = np.isfinite(h) & (h < 3)
        flagged = np.where(den & np.isfinite(s) & (s > 5))[0]
        strict = den & cov & (ha <= 0)
        out[line] = {
            "uncovered": float(np.mean(~cov[den])),
            "prism_det_uncovered": float(np.mean(lr[den & ~cov] > 5)),
            "hr_stack": _stack_sigma(hr, flagged, z, wl, lam0),
            "sr2_stack": _stack_sigma(sr2, flagged, z, wl, lam0),
            "sr2_sn": float(np.nanmedian(s[flagged])),
            "hr_sn": float(np.nanmedian(h[flagged])),
            "strict": {k: _rate(fits[f"{n}_{line}_sn"], strict) for k, n in SNR_KEY.items()},
        }
    return out


def test_strong_line_fdr_floor_is_partly_missing_grating(tex, weak_audit):
    assert _said(tex, "In a fifth to a quarter of these spectra the grating has no valid pixel "
                      "at the line, while the prism often detects it.")
    for line in ("Halpha", "OIII5007"):
        a = weak_audit[line]
        assert 0.17 <= a["uncovered"] <= 0.28, \
            f"{line}: {a['uncovered']:.2f} is not a fifth to a quarter"
        assert a["prism_det_uncovered"] >= 0.5, f"{line}: the prism does not often detect it"


def test_weak_line_detections_are_real_in_the_grating_stack(tex, weak_audit):
    hb, oii = (round(weak_audit[k]["hr_stack"][1]) for k in ("Hbeta", "OII3727"))
    assert _said(tex, f"recovers \\hb\\ and \\oii\\ at ${hb}\\sigma$ and ${oii}\\sigma$"), \
        f"paper does not state the grating-stack significances {hb} / {oii} sigma"
    for k in ("Hbeta", "OII3727"):
        ratio = weak_audit[k]["hr_stack"][0] / weak_audit[k]["sr2_stack"][0]
        assert 0.6 <= ratio <= 0.85, \
            f"{k}: grating/SR2 stack amplitude {ratio:.2f} is not about three quarters"
    assert _said(tex, "with about three quarters of \\gls{sr2}'s amplitude")


def _prism_magnitude(cache):
    """AB magnitude from the raw prism flux, mean f_nu over 3.1-4.0 um.

    A stand-in for a broadband magnitude (roughly F356W) that every galaxy in
    the sample has, measured from the input rather than from any reconstruction.
    """
    E = np.load(SRC / "eval_set.npz", allow_pickle=True)
    w, fl, vl = E["wave"], E["flux_low"], E["valid_low"]
    band = (w >= 3.1) & (w <= 4.0)
    flam = np.nanmean(np.where(vl[:, band], fl[:, band], np.nan), axis=1)
    fnu = flam * 3.55e4 ** 2 / 2.998e18
    return np.where(fnu > 0, -2.5 * np.log10(np.clip(fnu, 1e-40, None)) - 48.6, np.nan)


def test_weak_line_detections_by_brightness(tex, cache, fits):
    """Are the extra lines real at every brightness (added 2026-11-30)?

    The flagged galaxies are split at the median prism magnitude and the
    grating spectra of each half stacked.  H-beta is real in the fainter half
    and absent in the brighter half, where the grating could have seen it;
    [O II] is real in both.  The extra detections also do not concentrate in
    the faintest tertile, as they would if they only tracked grating depth.
    """
    from specsrbench.data import load_cache
    c = load_cache(cache)
    wl, z = np.asarray(c.wl_high, float), np.asarray(c.z, float)
    hr, sr2 = np.asarray(c.x_high, float), np.asarray(c.arrays["SR2"], float)
    mag = _prism_magnitude(cache)
    med = np.nanmedian(mag)
    out = {}
    for line in ("Hbeta", "OII3727"):
        h, s = fits[f"HR target_{line}_sn"], fits[f"ML (SR2)_{line}_sn"]
        flagged = np.isfinite(h) & (h < 3) & np.isfinite(s) & (s > 5)
        for half, sel in (("faint", mag >= med), ("bright", mag < med)):
            idx = np.where(flagged & sel)[0]
            a, sig = _stack_sigma(hr, idx, z, wl, REST_UM[line])
            a2, _ = _stack_sigma(sr2, idx, z, wl, REST_UM[line])
            out[line, half] = (sig, a / a2)
        edges = np.nanpercentile(mag, [33.3, 66.7])
        t = np.digitize(mag, edges)
        den = np.isfinite(h) & (h < 3) & np.isfinite(s) & np.isfinite(mag)
        rates = [np.mean(s[den & (t == k)] > 5) for k in range(3)]
        assert rates[2] < max(rates[:2]), \
            f"{line}: SR2's extra detections now peak in the faintest tertile {rates}"
    sig, amp = out["Hbeta", "faint"]
    assert round(sig) == 6 and 0.8 <= amp <= 1.2, \
        f"faint-half Hbeta stack {sig:.1f} sigma, {amp:.2f}"
    assert _said(tex, "the fainter half stacks to a clear \\hb\\ line ($6\\sigma$) as bright as")
    assert out["Hbeta", "bright"][0] < 2, \
        f"bright-half Hbeta stack is {out['Hbeta', 'bright'][0]:.1f} sigma"
    assert _said(tex, "stacks to no line at all")
    for half in ("faint", "bright"):
        assert out["OII3727", half][0] > 5, f"[O II] {half} half is not recovered"
    assert _said(tex, "\\oii\\ is recovered in both halves")
    assert _said(tex, "not concentrated in the faintest galaxies")


def test_weak_line_significance_is_inflated(tex, weak_audit):
    lo, hi = sorted(round(weak_audit[k]["sr2_sn"]) for k in ("Hbeta", "OII3727"))
    said = f"a median \\gls{{snr}} of ${lo}$--${hi}$ where the grating measures about $2$"
    assert _said(tex, said), \
        f"paper does not state the SR2 median S/N {lo}-{hi} of the flagged lines"
    for k in ("Hbeta", "OII3727"):
        assert round(weak_audit[k]["hr_sn"]) == 2, f"{k}: grating S/N is not about 2"


def test_oii_still_added_where_grating_is_empty(tex, weak_audit):
    assert _said(tex, "still adds an \\oii\\ line in about a third of spectra, "
                      "several times the classical rate")
    st = weak_audit["OII3727"]["strict"]
    assert 0.25 <= st["SR2"] <= 0.40, f"SR2 strict [O II] rate {st['SR2']:.2f} is not about a third"
    worst = max(v for k, v in st.items() if k != "SR2")
    assert st["SR2"] >= 3 * worst, \
        f"SR2 {st['SR2']:.2f} is not several times the classical {worst:.2f}"


# ── FWHM bias (Section 4.6) ───────────────────────────────────────────────────
@pytest.fixture(scope="module")
def fwhm_bias(fits):
    out = {}
    for key, name in SNR_KEY.items():
        out[key] = []
        for line in LINES:
            hf = 2.355 * fits[f"HR target_{line}_sigma"] * 1e3
            mf = 2.355 * fits[f"{name}_{line}_sigma"] * 1e3
            hs = fits[f"HR target_{line}_sn"]
            v = np.isfinite(hf) & np.isfinite(mf) & (hs > 5)
            out[key].append(float(np.nanmedian(mf[v] - hf[v])))
    return out


def test_sr2_fwhm_bias_is_subnanometre(tex, fwhm_bias):
    worst = max(abs(v) for v in fwhm_bias["SR2"])
    assert worst < 1.0, f"SR2 FWHM bias reaches {worst:.2f} nm; paper claims sub-nanometre"


def test_classical_fwhm_bias_range(tex, fwhm_bias):
    arr = np.array([fwhm_bias[k] for k in CLASSICAL])
    lo, hi = arr.min(), arr.max()
    assert f"${lo:.0f}$--${hi:.0f}$\\,nm" in tex, \
        f"paper does not state the classical FWHM bias range {lo:.0f}-{hi:.0f} nm"
    assert f"${lo:.0f}$\\,nm" in tex, \
        f"paper does not state the best classical FWHM bias of {lo:.0f} nm"
    assert "$16$\\,nm" not in tex, "the pre-retune 16 nm best-classical FWHM survives"


# ── flux ratios (Section 4.5) ─────────────────────────────────────────────────
# Ratios of *integrated* fluxes, sqrt(2 pi) A sigma, with Hbeta and [O III]
# from the joint fit (specsrbench.build.lines).  They were ratios of fitted
# amplitudes until 2026-10-07, which is not what a flux ratio is: SR2 looked
# biased (its lines are narrower than the classical ones by different factors
# at Halpha and Hbeta) when in flux it is unbiased and noisy.
def _flux_ratio_stats(fits, num, den, strict=None):
    def col(name, line, q):
        return fits[f"{name}_{line}_{q}"]
    out = {}
    for name in SNR_KEY.values():
        v = np.ones(len(col(name, num, "flux")), dtype=bool)
        for who in ("HR target", name):
            for line in (num, den):
                v &= np.isfinite(col(who, line, "flux")) & (col(who, line, "flux_amp") > 0.01)
        if strict is not None:
            v &= strict
        rm = np.log10(col(name, num, "flux")[v] / col(name, den, "flux")[v])
        rh = np.log10(col("HR target", num, "flux")[v] / col("HR target", den, "flux")[v])
        out[name] = {"mae": float(np.mean(np.abs(rm - rh))),
                     "bias": float(np.median(rm - rh)),
                     "std": float(np.std(rm)), "std_hr": float(np.std(rh)),
                     "n": int(v.sum())}
    return out


@pytest.fixture(scope="module")
def flux_ratio_stats(fits):
    return {"balmer": _flux_ratio_stats(fits, "Halpha", "Hbeta"),
            "o3hb": _flux_ratio_stats(fits, "OIII5007", "Hbeta")}


@pytest.fixture(scope="module")
def flux_ratio_logmae(flux_ratio_stats):
    return {k: {m: s["mae"] for m, s in v.items()} for k, v in flux_ratio_stats.items()}


def _two_worst(d):
    return set(sorted(d, key=d.get)[-2:])


def test_flux_ratio_ranking(tex, flux_ratio_logmae):
    for key, d in flux_ratio_logmae.items():
        assert min(d, key=d.get) == "Cubic (LR)", \
            f"interpolation no longer has the smallest {key} error"
    o, b = flux_ratio_logmae["o3hb"], flux_ratio_logmae["balmer"]
    assert max(o, key=o.get) == "ML (SR2)", "SR2 no longer has the largest [O III]/Hbeta error"
    assert sorted(b, key=b.get)[-2:] == ["ML (SR2)", "Wiener + MF"], \
        "SR2 is no longer second worst, after the matched filter, on the Balmer decrement"
    assert _said(tex, "\\gls{sr2} has the largest error on \\oiii/\\hb\\ and the second "
                      "largest, after Wiener\\,+\\,\\gls{mf}, on the Balmer decrement")
    assert _said(tex, "No method improves on the input")
    assert not re.search(r"second of (the )?eight", tex), \
        "paper still ranks SR2 second on the Balmer decrement (the amplitude-ratio result)"
    assert "integrated line fluxes" in " ".join(tex.split())


def test_flux_ratio_bias_and_scatter(tex, flux_ratio_stats):
    b, o = flux_ratio_stats["balmer"], flux_ratio_stats["o3hb"]
    for d in (b, o):
        assert abs(d["ML (SR2)"]["bias"]) < 0.1, "SR2's median ratio is no longer close"
    others = [k for k in CLASSICAL if k != "MF"]
    for k in others:
        bias = b[SNR_KEY[k]]["bias"]
        assert 0.04 < bias < 0.16, f"{k}'s Balmer offset is {bias:+.2f}, paper says ~0.1 high"
    med = np.median([b[SNR_KEY[k]]["bias"] for k in others])
    assert med == pytest.approx(0.1, abs=0.03)
    assert abs(b["ML (SR2)"]["bias"] - med) < 0.06, \
        "SR2's Balmer offset is no longer 'a similar one'"
    assert b["Wiener + MF"]["bias"] > 0.2, "the matched filter is no longer the exception"
    sr2 = b["ML (SR2)"]
    assert 1.8 < sr2["std"] / sr2["std_hr"] < 2.6, "SR2's Balmer scatter is not about twice"
    assert f"${sr2['std']:.2f}$ vs.\\ ${sr2['std_hr']:.2f}$" in tex, \
        f"paper does not state the Balmer widths {sr2['std']:.2f} vs {sr2['std_hr']:.2f}"


def test_sr2_integrated_flux_range(tex, fits):
    vals = []
    for line in LINES:
        h, s = fits[f"HR target_{line}_flux"], fits[f"ML (SR2)_{line}_flux"]
        v = np.isfinite(h * s) & (fits[f"HR target_{line}_sn"] > 5) & (h > 0)
        vals.append(100.0 * float(np.median(s[v] / h[v])))
    assert f"${min(vals):.0f}$--${max(vals):.0f}\\%$ of the reference's" in " ".join(tex.split()), \
        f"paper does not state the SR2 flux range {min(vals):.0f}-{max(vals):.0f}%"


def test_flux_ratio_spans(tex, flux_ratio_logmae):
    allv = (list(flux_ratio_logmae["balmer"].values())
            + list(flux_ratio_logmae["o3hb"].values()))
    m = re.search(r"\{\\sim\}([0-9.]+)\$--\$([0-9.]+)\\,\\mathrm\{dex\}", tex)
    assert m, "paper does not state the overall log-ratio error range"
    assert float(m.group(1)) == pytest.approx(min(allv), abs=0.02)
    assert float(m.group(2)) == pytest.approx(max(allv), abs=0.02)


# ── line width as a ratio, and line centres (Section 4.6) ─────────────────────
FIG6_LINES = ["Halpha", "OIII5007", "Hbeta", "OII3727"]      # figure 6's column order
FIG6_CLASSICAL = ["LR", "Wiener", "Tikhonov", "TV", "RL", "Sparse", "MF"]


@pytest.fixture(scope="module")
def fig6(cache):
    from specsrbench.data import load_cache
    from specsrbench.figures.fig6_per_line_snr import compute
    return compute(load_cache(cache))


def _span(fig6, key, methods, line=None, scale=1.0):
    cols = [FIG6_LINES.index(line)] if line else range(4)
    vals = [scale * fig6[key][m][j] for m in methods for j in cols]
    return min(vals), max(vals)


def _kms(v):
    """How the paper typesets a velocity: thousands separated by {,}."""
    return f"{v:,.0f}".replace(",", "{,}")


def test_reference_line_widths(tex, fits):
    med = [float(np.median(2.355e3 * fits[f"HR target_{ln}_sigma"][
        np.isfinite(fits[f"HR target_{ln}_sigma"]) & (fits[f"HR target_{ln}_sn"] > 5)]))
        for ln in FIG6_LINES]
    lo, hi = np.floor(min(med)), np.ceil(max(med))
    assert _said(tex, f"only ${lo:.0f}$--${hi:.0f}$\\,nm wide"), \
        f"paper does not bracket the reference line widths {min(med):.1f}-{max(med):.1f} nm"


def test_fwhm_relative_bias(tex, fig6):
    """Figure 6 row 3: (FWHM_pred - FWHM_obs) / FWHM_obs, and the ratio it implies."""
    lo, hi = _span(fig6, "fwhm_ratio", FIG6_CLASSICAL)
    assert _said(tex, f"make them ${lo:.0f}$--${hi:.0f}$ times as broad"), \
        f"paper does not state the classical width ratio {lo:.1f}-{hi:.1f}"
    lo, hi = _span(fig6, "fwhm_rel", ["SR2"])
    lo_pct, hi_pct = 100 * round(lo, 1), 100 * round(hi, 1)
    assert _said(tex, f"broadens them by ${lo_pct:.0f}$--${hi_pct:.0f}\\%$"), \
        f"paper does not state the SR2 relative width bias {lo:.2f}-{hi:.2f}"


def test_line_centre_offsets(tex, fig6):
    def stated(pattern):
        m = re.search(pattern, tex)
        assert m, f"paper does not state a centre offset matching {pattern}"
        return float(m.group(1).replace("{,}", ""))

    hi = _span(fig6, "centre_offset", ["SR2"])[1]
    bound = stated(r"line\s+within \$\{\\sim\}([0-9{},]+)\$\\,km")
    assert 0.9 * bound <= hi <= bound, f"paper bounds SR2's centres at {bound}, worst is {hi:.0f}"
    assert round(hi / 299792.458, 3) == 0.001, "SR2's worst centre offset is not dz/(1+z) ~ 0.001"

    ha = _span(fig6, "centre_offset", FIG6_CLASSICAL, "Halpha")
    assert ha[1] <= 1.05 * _span(fig6, "centre_offset", ["SR2"], "Halpha")[0], \
        "paper says the classical methods do as well as SR2 on Halpha centres; they do not"
    no_mf = [m for m in FIG6_CLASSICAL if m != "MF"]
    assert _span(fig6, "centre_offset", no_mf, "OIII5007")[1] == pytest.approx(
        stated(r"For \\oiii\\ the offset reaches \$\{\\sim\}([0-9{},]+)\$\\,km"), rel=0.05)
    assert _span(fig6, "centre_offset", ["MF"], "OIII5007")[1] == pytest.approx(
        stated(r"places it within \$\{\\sim\}([0-9{},]+)\$\\,km"), rel=0.1)
    assert _span(fig6, "centre_offset", FIG6_CLASSICAL, "Hbeta")[1] == pytest.approx(
        stated(r"For \\hb\\ and \\oii\\ it reaches \$\{\\sim\}([0-9{},]+)\$ and"), rel=0.05)
    assert _span(fig6, "centre_offset", FIG6_CLASSICAL, "OII3727")[1] == pytest.approx(
        stated(r"\$ and \$\{\\sim\}([0-9{},]+)\$\\,km\\,s\$\^\{-1\}\$\.  Many"), rel=0.05)


def test_oiii_centres_are_no_longer_said_to_drift_blueward(tex):
    """The blueward pull was the blend; the joint fit removes it (2026-11-30)."""
    assert "drawn blue-ward" not in tex


def test_line_centre_bound_fractions(tex, fig6):
    """"Many [O II] fits reach the bound", so the classical offsets are lower limits."""
    frac = _span(fig6, "centre_at_bound", FIG6_CLASSICAL, "OII3727", scale=100)[1]
    assert frac > 25, f"only {frac:.0f}% of classical [O II] fits reach the bound"
    assert _said(tex, "Many of the \\oii\\ fits reach the fitting bound, so these offsets are "
                      "lower limits")


# ── redshift dependence (Section 4.7) ─────────────────────────────────────────
@pytest.fixture(scope="module")
def z_bins(cache, x_high, reconstructions):
    z = np.load(cache / "z_test.npy")
    valid = np.asarray(np.load(SRC / "eval_set.npz", allow_pickle=True)["valid_high"],
                       dtype=bool)
    edges = np.quantile(z, np.linspace(0, 1, 7))
    rows = []
    for i in range(6):
        lo, hi = edges[i], edges[i + 1]
        sel = (z >= lo) & (z <= hi) if i == 5 else (z >= lo) & (z < hi)
        row = {}
        for k, a in reconstructions.items():
            d = np.where(valid[sel], a[sel] - x_high[sel], np.nan)
            row[k] = float(np.nanmean(np.nanmean(np.abs(d), axis=1)))
        rows.append(row)
    return rows


def test_methods_track_one_another_in_every_redshift_bin(tex, z_bins):
    """Same shape across redshift, a few percent apart (Tikhonov is the outlier)."""
    for i, row in enumerate(z_bins):
        spread = max(row.values()) / min(row.values()) - 1
        assert spread < 0.06, f"bin {i}: the methods span {spread:.1%} in MAE"
    curves = {k: np.array([row[k] for row in z_bins]) for k in z_bins[0]}
    mean = np.mean(list(curves.values()), axis=0)
    for k, v in curves.items():
        r = np.corrcoef(v, mean)[0, 1]
        assert r > 0.98, f"{k}'s MAE no longer follows the common redshift trend (r={r:.3f})"
    assert _said(tex, "The eight methods track one another in every bin")


@pytest.fixture(scope="module")
def fig7(cache):
    from specsrbench.data import load_cache
    from specsrbench.figures.fig7_redshift_mae import compute
    return compute(load_cache(cache))


def test_figure7_plots_the_numbers_the_text_quotes(fig7, z_bins):
    """The figure once pooled every pixel, padding included; the text did not."""
    for key, name in [("SR2", "ML (SR2)"), ("Wiener", "Wiener"), ("MF", "Wiener + MF")]:
        got = np.round(fig7["mae"][key], 3)
        want = np.round([row[name] for row in z_bins], 3)
        assert np.array_equal(got, want), f"{key}: figure {got} vs text {want}"


def test_redshift_noise_floor(tex, fig7, cache):
    assert fig7["floor"][0] < fig7["floor"][-1], "the noise floor does not rise with redshift"
    from specsrbench.data import load_cache
    c = load_cache(cache)
    err = np.where(c.valid, c.x_high_err, np.nan)
    floor = np.sqrt(2 / np.pi) * np.nanmean(err, axis=1)
    w = np.nanmean(np.abs(np.where(c.valid, c.arrays["Wiener"] - c.x_high, np.nan)), axis=1)
    r2 = np.corrcoef(floor, w)[0, 1] ** 2
    assert r2 > 0.5, f"the noise floor explains only {100 * r2:.0f}% of Wiener's MAE"
    assert _said(tex, "it accounts for most of the trend")


def test_redshift_knee_is_where_wiener_error_stops_growing(tex, fig7, cache):
    """Noise-subtracted MSE: an unbiased estimate of error against the truth."""
    from specsrbench.data import load_cache
    from specsrbench.figures.fig7_redshift_mae import bin_index
    c = load_cache(cache)
    err2 = np.where(c.valid, c.x_high_err, np.nan) ** 2
    d2 = np.where(c.valid, c.arrays["Wiener"] - c.x_high, np.nan) ** 2
    _edges, idx = bin_index(c.z)
    own = [np.nanmean(d2[idx == b]) - np.nanmean(err2[idx == b]) for b in range(6)]
    peak = int(np.argmax(own))
    assert all(np.diff(own[:peak + 1]) > 0), f"Wiener's own error is not rising to its peak: {own}"
    assert _said(tex, f"grows only up to $z \\approx {fig7['z_median'][peak]:.1f}$"), (
        f"paper does not place the knee at the bin where it peaks "
        f"(z = {fig7['z_median'][peak]:.1f})")


def test_redshift_line_flux_trend(tex, fig7):
    sr2 = fig7["amp"]["SR2"]
    assert sr2[0] < sr2[-1], "SR2's line flux no longer rises with redshift"
    assert _said(tex, f"rises from ${sr2[0]:.2f}$ of the reference's in the lowest bin "
                      f"to ${sr2[-1]:.2f}$ in the highest"), \
        f"paper does not state SR2's line-flux trend {sr2[0]:.2f}-{sr2[-1]:.2f}"
    cls = np.array([fig7["amp"][k] for k in fig7["amp"] if k not in ("SR2", "MF")])
    assert 0.9 < cls.min() and cls.max() < 1.3, \
        f"classical deconvolver line flux spans {cls.min():.2f}-{cls.max():.2f}"
    assert _said(tex, "the classical deconvolvers keep the line flux at every redshift")
    assert fig7["amp"]["MF"][0] < 0.7, "the matched filter no longer loses flux at low z"


def test_halpha_significance_rises_with_redshift(tex, snr, cache):
    z = np.load(cache / "z_test.npy")
    h, s = snr["HR_Halpha"], snr["SR2_Halpha"]
    v = np.isfinite(h) & np.isfinite(s) & (h > 5)
    q = np.digitize(z, np.percentile(z[v], [25, 50, 75]))
    r = [np.median((s / h)[v & (q == b)]) for b in range(4)]
    assert all(np.diff(r) > 0), f"SR2's Halpha S/N ratio is not monotonic in z: {r}"
    assert _said(tex, f"rises from ${r[0]:.2f}$ in the lowest redshift quartile "
                      f"to ${r[-1]:.2f}$ in the highest"), \
        f"paper does not state the Halpha S/N trend {r[0]:.2f}-{r[-1]:.2f}"


def test_halpha_gain_by_brightness_and_line_dominance(tex, snr, fits):
    """Section 6: the S/N gain is largest where the data are noisiest."""
    h, s = snr["HR_Halpha"], snr["SR2_Halpha"]
    ha, o3 = fits["HR target_Halpha_amp"], fits["HR target_OIII5007_amp"]
    v = np.isfinite(h) & np.isfinite(s) & (h > 5)
    q = np.digitize(ha, np.nanpercentile(ha[v], [25, 50, 75]))
    r = [np.median((s / h)[v & (q == b)]) for b in range(4)]
    assert r[0] > r[-1]
    assert _said(tex, f"falls monotonically from ${r[0]:.2f}\\times$ in the faintest \\ha\\ "
                      f"amplitude quartile to ${r[-1]:.2f}\\times$ in the brightest")
    with np.errstate(divide="ignore", invalid="ignore"):
        dom = ha / o3
    vv = v & np.isfinite(dom) & (o3 > 0)
    o3dom, hadom = np.median((s / h)[vv & (dom < 1)]), np.median((s / h)[vv & (dom >= 1)])
    assert o3dom > hadom
    assert _said(tex, f"ratio of ${o3dom:.2f}$ against ${hadom:.2f}$ for \\ha-dominated systems")


def test_every_method_beats_a_spectrum_of_zeros(tex, fig7):
    """On the common flux scale zeros lose to every method in every bin.

    Until 2026-11-30 the paper said zeros beat every classical method above
    z ~ 1.7, which was the prism-unit scale mismatch, not the methods.
    """
    for b in range(6):
        worst = max(fig7["mae"][k][b] for k in fig7["mae"])
        assert fig7["zero"][b] > worst * 1.05, f"bin {b}: zeros score {fig7['zero'][b]:.3f}"
    assert _said(tex, "all lie well below the \\gls{mae} of a spectrum of zeros")
    assert "it scores lower than every classical" not in tex


def test_redshift_scalefree_cluster(tex, fig7):
    sf = fig7["sf"]
    spread = max(100 * (max(sf[k][b] for k in sf) - min(sf[k][b] for k in sf))
                 / min(sf[k][b] for k in sf) for b in range(6))
    assert spread < 5, f"the scale-free metric separates the methods by {spread:.1f}% in a bin"
    extremes = [sf["SR2"][b] in (min(sf[k][b] for k in sf), max(sf[k][b] for k in sf))
                for b in range(6)]
    assert not all(extremes), "SR2 is the extreme method in every bin"
    assert _said(tex, "no method separates from the others at any redshift")


def test_mf_versus_wiener_direction(tex, z_bins):
    """The paper once claimed the MF degrades faster than Wiener; it does not."""
    worse = [i for i, r in enumerate(z_bins) if r["Wiener + MF"] > r["Wiener"]]
    assert not worse, f"MF is worse than Wiener in bins {worse}; prose says otherwise"
    assert not re.search(r"\\gls\{mf\} degrades faster than the filter", tex), \
        "paper still claims the MF degrades faster than Wiener"


# ── fit-bound artefacts (Section 4.6) ─────────────────────────────────────────
# The sub-nanometre FWHM result only means anything if the widths are measured
# rather than pinned at the fitting bound, so the paper states how often they
# are -- which makes it a number that has to be recomputed like any other.
def test_width_bound_fractions(tex, fits, cache, wave):
    z = np.load(cache / "z_test.npy")
    rest = {"Halpha": 0.6563, "OIII5007": 0.5007,
            "Hbeta": 0.4861, "OII3727": 0.3727}
    dpix = np.gradient(wave)

    def pinned(sig, line):
        mu = rest[line] * (1.0 + z)
        dx = np.interp(mu, wave, dpix)
        return (sig <= 0.5 * dx * 1.01) | (sig >= 0.12 * 0.99)

    worst, both = {}, 0
    for name, key in (("ML (SR2)", "sr2"), ("HR target", "hr")):
        worst[key] = max(
            100.0 * float(np.mean(pinned(fits[f"{name}_{line_key}_sigma"], line_key)
                                  [np.isfinite(fits[f"{name}_{line_key}_sigma"])]))
            for line_key in rest)
    for line_key in rest:
        a, b = fits[f"ML (SR2)_{line_key}_sigma"], fits[f"HR target_{line_key}_sigma"]
        ok = np.isfinite(a) & np.isfinite(b)
        both += int((pinned(a, line_key) & pinned(b, line_key) & ok).sum())

    m = re.search(r"fewer than \$([0-9]+)\\%\$ of the \\gls\{sr2\} and reference fits", tex)
    assert m, "paper does not bound the fraction of fits at the width bound"
    for key in ("sr2", "hr"):
        assert worst[key] < float(m.group(1)), \
            f"{worst[key]:.1f}% of {key} fits sit at the width bound; paper says < {m.group(1)}%"
    assert both < 0.01 * len(z) * len(rest), f"both fits are pinned together in {both} cases"


# ── residual-map streaks (Section 4.1) ────────────────────────────────────────
# The prose called the red diagonals "systematic underestimation of the line
# flux".  The maps plot method - reference on RdBu_r, where red is the method
# reading *high*, so the claim inverted the figure it described.  What the
# streaks show is line flux spread into broad wings, with a thin depleted core
# -- and SR2's core is the most depleted of any method, which is the amplitude
# deficit seen pixel by pixel.  These numbers are what the text now quotes.
RESID_BANDS = {"core": (0.0, 3.0), "wing": (3.0, 10.0)}


@pytest.fixture(scope="module")
def line_residuals(reconstructions, x_high, wave, cache):
    z = np.load(cache / "z_test.npy")
    out = {}
    for line, lam_rest in (("Halpha", 0.6563), ("OIII5007", 0.5007)):
        centers = lam_rest * (1.0 + z)
        d_nm = (wave[None, :] - centers[:, None]) * 1000.0
        on_grid = (centers > wave[0] + 0.05) & (centers < wave[-1] - 0.05)
        per_method = {}
        for name, arr in reconstructions.items():
            resid = np.asarray(arr, float) - x_high
            bands = {}
            for band, (lo, hi) in RESID_BANDS.items():
                m = (np.abs(d_nm) >= lo) & (np.abs(d_nm) < hi) & on_grid[:, None]
                bands[band] = float(np.nanmean(resid[m]))
            per_method[name] = bands
        out[line] = per_method
    return out


def test_residual_streaks_are_wings_not_missing_flux(line_residuals):
    """The direction of the claim, independent of the numbers quoted."""
    for line, per_method in line_residuals.items():
        for name, bands in per_method.items():
            if name == "ML (SR2)":
                continue
            assert bands["wing"] > 0, (
                f"{name} does not read high in the {line} wings; the paper's "
                "description of the red streaks no longer holds")
            assert bands["core"] < 0, f"{name} does not read low in the {line} core"


def test_sr2_has_the_shallowest_cores(tex, line_residuals):
    """On the common flux scale SR2's cores are the *least* depleted.

    In prism units they read as the most depleted (the paper said so until
    2026-11-30), because every classical output was ~3x too large there.
    """
    for line in ("Halpha", "OIII5007"):
        per = line_residuals[line]
        sr2 = per["ML (SR2)"]
        shallowest = max(v["core"] for k, v in per.items() if k != "ML (SR2)")
        assert sr2["core"] > shallowest, f"{line}: SR2 core {sr2['core']:.2f} vs {shallowest:.2f}"
        assert sr2["core"] < 0 < sr2["wing"], f"{line}: SR2 no longer shows the same pattern"
    assert _said(tex, "its line cores are the least depleted of any method")


def test_sr2_scatter_by_wavelength(tex, cache):
    """SR2's residual scatter is lowest below ~3 um and highest beyond it.

    The paper said it "most closely tracks the noise floor" at every wavelength
    until 2026-12-13, true only in prism units.  Figure 5(d) is the same excess,
    weighted by the grating's precision.
    """
    wave = np.load(cache / "wl_high.npy")
    hr = np.load(cache / "x_high.npy").astype(float)
    err = np.load(cache / "flux_high_err.npz")
    valid = err["valid_high"].astype(bool)
    sigma = err["flux_high_err"] / err["hi_std"]
    good = sigma[valid & np.isfinite(sigma) & (sigma > 0)]
    sigma = np.maximum(sigma, np.percentile(good, 1))
    arrays = {n: np.load(cache / f"{n}_cache.npy").astype(float)
              for n in ("cubic", "wiener", "tikhonov", "tv", "rl", "sparse", "mf")}
    arrays["sr2"] = np.load(cache / "ml_inference_cache.npz")["sr2_mean"].astype(float)
    blue = wave < 2.9
    scatter, weighted = {}, {}
    for name, a in arrays.items():
        d = a - hr
        s = 1.4826 * np.median(np.abs(d - np.median(d, axis=0)), axis=0)
        scatter[name] = (s[blue].mean(), s[~blue].mean())
        w = np.where(valid, np.abs(d) / sigma, np.nan)
        weighted[name] = (np.nanmean(np.nanmean(w, axis=1)),
                          np.nanmean(w[:, blue]), np.nanmean(w[:, ~blue]))
    others = [n for n in arrays if n != "sr2"]
    assert scatter["sr2"][0] < min(scatter[n][0] for n in others)
    excess = scatter["sr2"][1] / np.median([scatter[n][1] for n in others]) - 1
    assert 0.15 < excess < 0.25, f"SR2's red scatter excess is {excess:.2f}"
    assert _said(tex, r"is the lowest of any method below ${\sim}3\,\mu$m, but about $20\%$ higher")
    total = weighted["sr2"][0] / np.median([weighted[n][0] for n in others]) - 1
    assert 0.08 < total < 0.13, f"SR2's uncertainty-weighted excess is {total:.2f}"
    assert weighted["sr2"][1] < 1.02 * np.median([weighted[n][1] for n in others])
    assert weighted["sr2"][2] > 1.2 * np.median([weighted[n][2] for n in others])
    assert _said(tex, r"\gls{sr2} has the largest error, by about $10\%$")
    assert "most closely tracks" not in tex and "most closely approaches" not in tex


# ── flux-ratio robustness check (Section 4.5) ────────────────────────────────
@pytest.fixture(scope="module")
def flux_ratio_strict(fits, snr):
    """Log-ratio MAE with both lines detected at S/N > 5 in the reference.

    The amplitude threshold used in the main comparison is weak, and a ratio is
    most sensitive to its faintest line.  This is the check that the section's
    conclusions do not depend on that threshold.
    """
    def one(num, den):
        strict = (snr[f"HR_{num}"] > 5) & (snr[f"HR_{den}"] > 5)
        return {m: s["mae"] for m, s in _flux_ratio_stats(fits, num, den, strict).items()}
    return {"balmer": one("Halpha", "Hbeta"), "o3hb": one("OIII5007", "Hbeta")}


def test_strict_flux_ratio_conclusions_are_unchanged(tex, flux_ratio_strict, flux_ratio_logmae):
    b, o = flux_ratio_strict["balmer"], flux_ratio_strict["o3hb"]
    for key, d in flux_ratio_strict.items():
        assert min(d, key=d.get) == "Cubic (LR)", \
            f"interpolation is no longer best on {key} under the strict cut"
    assert max(o, key=o.get) == "ML (SR2)", "SR2 is no longer worst on [O III]/Hbeta, strict cut"
    assert sorted(b, key=b.get)[-2:] == ["ML (SR2)", "Wiener + MF"], \
        "SR2 is no longer second worst on the Balmer decrement under the strict cut"
    assert _said(tex, "leaves these conclusions unchanged")
    for name in b:
        assert b[name] < flux_ratio_logmae["balmer"][name] + 0.01 and \
            o[name] < flux_ratio_logmae["o3hb"][name] + 0.01, \
            f"{name}'s error does not fall under the strict cut"
    allv = list(b.values()) + list(o.values())
    assert f"${min(allv):.2f}$--${max(allv):.2f}\\,$dex" in tex, \
        f"paper does not state the strict-cut span {min(allv):.2f}-{max(allv):.2f}"


# ── 1D toy demonstration (Section 3.4) ────────────────────────────────────────
# The toy RMSEs are quoted in the prose and were unguarded: the classical
# panels are deterministic (only the CNN panel is not), so there is no reason
# for the paper to state a number the generator does not reproduce.
def test_toy_claims_hold(tex):
    pytest.importorskip("skimage")
    pytest.importorskip("pywt")
    from specsrbench.figures import fig1_toy_methods as toy

    _x, true, lsf, _blurred, obs = toy.make_toy()
    centers = [p[0] for p in toy.TRUE_PARAMS]
    sigma = float(np.mean([p[1] for p in toy.TRUE_PARAMS]))

    def rmse(a):
        return float(np.sqrt(np.mean((a - true) ** 2)))

    def peak(a):
        return float(a[150:210].max() / true[150:210].max())

    got = {
        "matched filter": toy.m_matched_filter(obs, lsf, centers, sigma),
        "Tikhonov": toy.m_tikhonov(obs, lsf, lam=0.01),
    }
    for name, arr in got.items():
        assert _states(tex, rmse(arr), ".3f"), \
            f"paper does not state the toy {name} RMSE of {rmse(arr):.3f}"

    # "Recovers most of the peak amplitude but amplifies the noise."
    rl = toy.m_richardson_lucy(obs, lsf, n_iter=30)
    assert peak(rl) > 0.75, f"Richardson-Lucy recovers only {peak(rl):.0%} of the peak"
    assert rl.min() <= obs.min() * 0.9, \
        "Richardson-Lucy no longer leaves excursions as deep as the noisy input"

    # The toy parameters are conventional, not optimized: stronger Tikhonov
    # regularization buys less ringing and a lower RMSE for a lower peak.
    assert "tuned separately for the toy" not in tex, \
        "the toy parameters are fixed conventional values, not tuned"
    loose, tight = got["Tikhonov"], toy.m_tikhonov(obs, lsf, lam=0.3)
    assert rmse(tight) < rmse(loose) and tight.min() > loose.min(), \
        "stronger Tikhonov regularization no longer reduces the toy ringing"
    assert peak(tight) < peak(loose), \
        "stronger Tikhonov regularization no longer costs peak amplitude"


def test_what_each_method_changes(tex, reconstructions, wave, cache):
    """Figure 4: method - cubic (a block of figure 3 until 2026-12-14)."""
    z = np.load(cache / "z_test.npy")
    base = reconstructions["Cubic (LR)"]
    stats = {}
    for name, arr in reconstructions.items():
        if name == "Cubic (LR)":
            continue
        r = np.asarray(arr, float) - base
        core, wing = [], []
        for lam_rest in (0.6563, 0.5007):
            cen = lam_rest * (1.0 + z)
            d = np.abs(wave[None, :] - cen[:, None]) * 1000.0
            on = ((cen > wave[0] + 0.05) & (cen < wave[-1] - 0.05))[:, None]
            core.append(np.nanmean(r[(d < 3) & on]))
            wing.append(np.nanmean(r[(d >= 6) & (d < 20) & on]))
        stats[name] = (core, wing, np.nanmean(np.abs(r[:, wave < 1.6])),
                       np.nanmean(np.abs(r)))
    deconv = ["Wiener", "Tikhonov", "TV", "R-L", "Sparse"]
    cores = [c for k in deconv for c in stats[k][0]]
    assert 0.05 <= min(cores) and max(cores) <= 0.45, f"classical core changes {cores}"
    for k in deconv:
        for c, w in zip(stats[k][0], stats[k][1]):
            assert 0 <= w < c, f"{k}: wings no longer raised by less than the core"
    assert _said(tex, "raising the line cores by $0.1$--$0.4$ in normalized flux")
    cls = [k for k in stats if k != "ML (SR2)"]
    assert max(cls, key=lambda k: stats[k][3]) == "Tikhonov"
    blue = sorted(stats[k][2] for k in cls)
    assert stats["Tikhonov"][2] == blue[-1] and blue[-1] > 2.5 * blue[-2]
    assert sorted(cls, key=lambda k: stats[k][3])[:2] == ["R-L", "Sparse"] or \
        set(sorted(cls, key=lambda k: stats[k][3])[:2]) == {"R-L", "Sparse"}
    for k in ("Wiener + MF", "ML (SR2)"):
        assert all(w < 0 < c for c, w in zip(stats[k][0], stats[k][1])), \
            f"{k} no longer moves flux from the wings into the cores"
    assert stats["ML (SR2)"][3] > 3 * max(stats[k][3] for k in cls)
    # Caption: only SR2 shifts the continuum (per-spectrum median offset).
    off = {k: np.median(np.abs(np.nanmedian(
        (np.asarray(reconstructions[k], float) - base)[:, wave > 2.9], axis=1)))
        for k in stats}
    assert _said(tex, "shifts the continuum level")
    assert off["ML (SR2)"] > 0.05 and max(off[k] for k in cls) < 0.005, off
