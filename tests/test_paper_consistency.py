"""Every number the paper states must match the cache it was computed from.

Stale numbers in the manuscript have been the single most persistent failure
mode in this project: the analysis is rebuilt, the figures are regenerated, and
a sentence three sections away still quotes the old value.  These tests parse
the manuscript and check it against a fresh computation.
"""
from __future__ import annotations

import csv
import re

import numpy as np
import pytest

from conftest import CACHE, REPO, mae, mae_scalefree

PAPER = REPO / "paper" / "paper.tex"


@pytest.fixture(scope="module")
def tex():
    if not PAPER.exists():
        pytest.skip("paper.tex not present")
    from conftest import strip_rev
    return strip_rev(PAPER.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def summary():
    path = CACHE / "summary_final.csv"
    if not path.exists():
        pytest.skip("summary_final.csv not present")
    return {r["Method"]: r for r in csv.DictReader(path.open())}


# figure 5 label -> summary_final.csv label
FIG5_ROWS = {
    "Cubic (LR)": "Cubic (LR)",
    "Wiener": "Wiener",
    "Tikhonov": "Tikhonov",
    "Wiener + TV": "TV",
    "R-L": "R-L",
    "Sparse": "Sparse",
    "Wiener + MF": "Wiener + MF",
    "ML (SR2)": "ML (SR2)",
}


def test_figure4_panels_match_the_cache(tex, summary, cache):
    """Every bar of figure 5's MAE, amplitude and scale-free panels.

    These three panels replaced the manuscript's global-fidelity table on
    2026-10-02, and this test replaced the one that parsed that table.  The
    numbers a reader takes from the paper are now the ones the figure module
    computes, so they are checked against the build's own summary instead.
    """
    from specsrbench.data import load_cache
    from specsrbench.figures.fig5_mae_summary import compute

    assert "deluxetable" not in tex, "a table is back in paper.tex; guard its rows"
    rows = {r["Method"]: r for r in compute(load_cache(cache))[0]}
    for shown, key in FIG5_ROWS.items():
        got, want = rows[shown], summary[key]
        assert got["MAE"] == pytest.approx(float(want["MAE"]), abs=0.002), \
            f"{shown}: figure 5 plots MAE {got['MAE']:.4f}, cache says {want['MAE']}"
        assert got["AmpRatio"] == pytest.approx(float(want["std_ratio"]), abs=0.002), \
            f"{shown}: figure 5 plots amplitude {got['AmpRatio']:.4f}, " \
            f"cache says {want['std_ratio']}"
        assert got["MAE_scalefree"] == pytest.approx(float(want["MAE_scalefree"]), abs=0.0005), \
            f"{shown}: figure 5 plots scale-free {got['MAE_scalefree']:.4f}, " \
            f"cache says {want['MAE_scalefree']}"

    # The caption's and the text's reading of the panels.
    sf = {k: rows[k]["MAE_scalefree"] for k in FIG5_ROWS}
    assert min(sf, key=sf.get) == "ML (SR2)", "SR2 no longer leads scale-free"
    flux = {k: rows[k]["FluxRatio"] for k in FIG5_ROWS}
    for k in ("ML (SR2)", "Wiener + MF"):
        assert 0.75 <= flux[k] <= 0.85, f"{k} line flux {flux[k]:.2f} is not about 80%"
    deconv = [flux[k] for k in
              ("Cubic (LR)", "Wiener", "Tikhonov", "Wiener + TV", "R-L", "Sparse")]
    span = f"${min(deconv):.2f}$--${max(deconv):.2f}$"
    assert _said(tex, f"preserve line flux, with ratios of {span}"), \
        f"paper does not state the classical line-flux range {min(deconv):.2f}-{max(deconv):.2f}"
    assert _said(tex, "sit at about $0.8$")


def _said(tex, text):
    """``text`` appears verbatim, except that any space may be a line break."""
    return re.search(re.escape(text).replace(r"\ ", r"\s+"), tex) is not None


def test_pixel_level_claims(tex, reconstructions, x_high, valid):
    """Section 5.2 and the abstract: within 3%, SR2 1% ahead, cubic within 2%."""
    m = {k: mae(v, x_high, valid) for k, v in reconstructions.items()}
    spread = 100 * (max(m.values()) / min(m.values()) - 1)
    assert round(spread) == 3, f"MAE spread is {spread:.1f}%"
    assert _said(tex, "all eight methods lie within $3\\%$ of one another")
    assert "the deep-learning model achieves the lowest mean absolute error, by about 1\\%" in tex
    best_cls = min(v for k, v in m.items() if k != "ML (SR2)")
    lead = 100 * (1 - m["ML (SR2)"] / best_cls)
    assert round(lead) == 1, f"SR2 leads by {lead:.1f}%"
    assert _said(tex, f"lowest \\gls{{mae}} (${m['ML (SR2)']:.3f} \\pm 0.006$), a $1\\%$ reduction")


def test_separate_normalisation_claims(tex, reconstructions, x_high, valid, cache):
    """Section 4.3: in the prism's units classical MAE rises ~40% and SR2 leads by 30%.

    Recomputed by undoing the conversion the build applies, so the number
    the paper uses to explain the old headline is checked like any other.
    """
    sc = np.load(cache / "scale.npz")
    lo_m, lo_s, hi_m, hi_s = (sc[k].reshape(-1, 1) for k in
                              ("lo_mean", "lo_std", "hi_mean", "hi_std"))
    prism = {k: (v * hi_s + hi_m - lo_m) / lo_s
             for k, v in reconstructions.items() if k != "ML (SR2)"}
    common = {k: mae(v, x_high, valid) for k, v in reconstructions.items()}
    rise = [100 * (mae(v, x_high, valid) / common[k] - 1) for k, v in prism.items()]
    assert 40 <= min(rise) and max(rise) <= 55, \
        f"classical MAE rises by {min(rise):.0f}-{max(rise):.0f}%"
    assert _said(tex, "every classical \\gls{mae} rises by roughly half")
    old = 100 * (1 - common["ML (SR2)"] / min(mae(v, x_high, valid) for v in prism.values()))
    assert abs(old - 30) < 1, f"the separately-normalised lead is {old:.1f}%"
    assert _said(tex, "appears to lead by $30\\%$ rather than $1\\%$")
    assert _said(tex, "a $30\\%$ lead in \\gls{mae} that is $1\\%$ on a common flux scale")
    g = np.median(lo_s / hi_s)
    assert 0.3 <= g <= 0.37, f"grating std is {1 / g:.1f}x the prism's, paper says about three"


def test_sample_size_is_stated_correctly(tex, x_high):
    n = x_high.shape[0]
    assert f"$N = {n}$" in tex, f"paper does not state N = {n}"
    assert "1{,}187" not in tex and "1,187" not in tex, \
        "the superseded 1,187-spectrum sample size is still quoted"


def test_grid_is_described_correctly(tex, wave):
    assert f"${{{len(wave):,}}}".replace(",", "{,}") in tex or "6{,}671" in tex, \
        "paper does not state the 6,671-pixel grid"
    assert "2500-pixel" not in tex, "the superseded 2,500-pixel grid is still described"


def test_abstract_line_flux_and_snr(tex, cache):
    """Abstract: S/N up to three times the reference's, at about 80% of the flux."""
    from specsrbench.data import load_cache
    from specsrbench.methods import line_keys
    from specsrbench.metrics import line_flux_ratio
    r = line_flux_ratio(load_cache(cache).fits, "ML (SR2)", line_keys())
    assert 0.75 <= r <= 0.85, f"SR2 recovers {r:.2f} of the line flux"
    assert "at about $80\\%$ of the reference's line flux" in tex
    assert "which are mostly real" in tex


def test_scalefree_spread_claim(tex, reconstructions, x_high, valid):
    # Eight methods: SR2 and seven classical.  SR1 is an intermediate stage of
    # the pipeline and is neither cached nor reported.
    sf = {k: mae_scalefree(v, x_high, valid) for k, v in reconstructions.items()}
    vals = list(sf.values())
    spread_pct = 100 * (max(vals) - min(vals)) / min(vals)
    assert len(sf) == 8
    assert not re.search(r"Stage \\gls\{sr1\} alone", tex), \
        "the paper reports an SR1 result; only the pipeline's output is reported"
    m = re.search(r"On scale-free \\gls\{mae\} the eight methods lie within "
                  r"\$?([0-9.]+)\\%\$? of one another", tex)
    assert m, "paper does not state the scale-free spread"
    assert float(m.group(1)) == pytest.approx(spread_pct, abs=0.1), \
        f"paper says {m.group(1)}%, computed {spread_pct:.2f}%"
    cls = min(v for k, v in sf.items() if k != "ML (SR2)")
    lead = 100 * (1 - sf["ML (SR2)"] / cls)
    assert min(sf, key=sf.get) == "ML (SR2)" and round(lead) == 1, \
        f"SR2 scale-free lead is {lead:.2f}%"
    assert "\\gls{sr2} again leads by $1\\%$" in tex


def test_no_superseded_headline_numbers(tex):
    """Numbers from retracted versions of this analysis must not survive."""
    for bad, why in [
        (r"6\.6\\%", "the shrinkage-contaminated 6.6% margin"),
        (r"30\\% lower mean absolute", "the original 30% claim"),
        (r"\$0\.533", "the shrunk Wiener MAE"),
        (r"2\.49\\times", "the pre-rebuild Halpha S/N ratio"),
        (r"25\.8\\%", "the pre-rebuild amplitude recovery"),
        (r"ranks seventh", "SR2's scale-free rank in prism units"),
        (r"sits at \$0\.54\$", "the amplitude ratio forced by separate normalisation"),
        (r"30\\% reduction in mean absolute error", "the separately-normalised MAE lead"),
    ]:
        assert not re.search(bad, tex), f"paper still contains {why}"


# ── Figure 2: the qualitative example ─────────────────────────────────────────
# This figure is built from a single hardcoded spectrum index, and every number
# in its caption is a property of that one spectrum.  Two cache rebuilds moved
# them all while the prose kept quoting the pre-rebuild values.
#
# The selection rule changed on 2026-08-24.  The figure used to be the
# largest-RMSE-gain spectrum, and the guard was that it really was the argmax.
# It is now chosen on a property of the *data* -- a redshift high enough that
# the [OIII] doublet is wider than the line-spread function -- because the
# previous example sat at z=2.81, where the doublet is half an LSF FWHM across
# and no method can resolve it; the figure credited SR2 for splitting a blend
# that carries no two-peak information.  So the guards are now (a) the plotted
# spectrum's doublet really is resolvable in its own low-resolution input, and
# (b) every number the paper quotes is true of whichever index the figure
# module actually plots, including where its gain ranks.


OIII_4959, OIII_5007 = 0.495891, 0.500824


def _doublet_prominence(flux, wave, z):
    """Prominence of the 4959 peak as a fraction of the window maximum.

    Zero means the two components have merged into a single peak.  A Gaussian
    fitted to a blended doublet looks much like one fitted to a resolved pair,
    which is why this is measured from peak structure and not from a fit.
    """
    from scipy.signal import find_peaks

    c49, c07 = OIII_4959 * (1 + z), OIII_5007 * (1 + z)
    sep = c07 - c49
    m = (wave >= c49 - 0.35 * sep) & (wave <= c07 + 0.35 * sep)
    w, f = wave[m], np.nan_to_num(flux[m])
    if f.size < 8 or f.max() <= 0:
        return 0.0
    pk, props = find_peaks(f, prominence=0.0)
    near = [pr for i, pr in zip(pk, props["prominences"])
            if abs(w[i] - c49) < 0.35 * sep]
    return float(max(near) / f.max()) if near else 0.0


FIG2_LINES = {"Halpha": 0.6563, "OIII5007": 0.5007, "Hbeta": 0.4861, "OII3727": 0.3727}


@pytest.fixture(scope="module")
def fig2(cache, x_high, reconstructions, wave, valid):
    """Recompute figure 2's selection and numbers for the spectrum it plots.

    The rule since 2026-11-30 (the z = 6.55 example before it
    was hard to read): among galaxies whose four diagnostic lines all
    lie on valid grating pixels and are detected there at S/N > 10, one where
    SR2 draws H-beta and both [O III] lines as single peaks in the right place
    and adds no other line.  That favours SR2, so the text must also give the
    typical gain over the whole subset.
    """
    from specsrbench.figures.fig2_qualitative import (
        I_SHOW,
        INSET_LINES,
        clean_triplet,
        spurious_peaks,
    )

    fits = np.load(cache / "fit_params_cache.npz")
    z = np.load(cache / "z_test.npy")
    ok = np.ones(len(z), dtype=bool)
    for line, rest in FIG2_LINES.items():
        ok &= fits[f"HR target_{line}_sn"] > 10
        lam = rest * (1.0 + z)
        j = np.searchsorted(wave, lam)
        ok &= np.array([1.02 < lam[i] < 5.28 and valid[i, max(j[i] - 20, 0):j[i] + 21].all()
                        for i in range(len(z))])
    subset = np.where(ok)[0]
    sr2 = reconstructions["ML (SR2)"]
    idxs = np.array([i for i in subset
                     if not spurious_peaks(sr2[i], x_high[i], valid[i], wave)
                     and clean_triplet(sr2[i], x_high[i], wave, z[i])])

    def rmse(a):
        return np.sqrt(np.nanmean(np.where(valid, (a - x_high) ** 2, np.nan), axis=1))

    classical = [k for k in reconstructions if not k.startswith("ML (")]
    best = np.min([rmse(reconstructions[k]) for k in classical], axis=0)
    gain = 1.0 - rmse(reconstructions["ML (SR2)"]) / best
    i = int(I_SHOW)
    heights = []
    for lam in np.array(INSET_LINES) * (1.0 + z[i]):
        m = np.abs(wave / lam - 1.0) * 299792.458 < 700
        heights.append(float(sr2[i][m].max() / x_high[i][m].max()))
    return {"index": i, "clean": [int(j) for j in idxs], "n_subset": len(subset),
            "n_clean": len(idxs), "z": float(z[i]),
            "spurious": spurious_peaks(sr2[i], x_high[i], valid[i], wave),
            "gain_pct": 100.0 * float(gain[i]),
            "typical_gain_pct": 100.0 * float(np.median(gain[subset])),
            "heights": heights}


def test_fig2_follows_its_selection_rule(tex, fig2):
    assert not fig2["spurious"], f"SR2 adds lines the grating lacks at {fig2['spurious']}"
    assert fig2["index"] in fig2["clean"], (
        f"figure 2 plots index {fig2['index']}; candidates are {fig2['clean']}")
    assert f"Of the ${fig2['n_subset']}$ galaxies" in tex
    assert f"we choose from the ${fig2['n_clean']}$ in which" in tex, \
        f"paper does not state the {fig2['n_clean']} galaxies with three clean lines"
    typical = fig2["typical_gain_pct"]
    assert typical < 0, "SR2's RMSE is no longer typically above the best classical"
    assert f"it is typically ${-typical:.0f}\\%$ above" in tex, f"typical gain is {typical:.1f}%"


def test_fig2_redshift(tex, fig2):
    assert f"$z = {fig2['z']:.2f}$" in tex, \
        f"paper does not state the figure 2 redshift z = {fig2['z']:.2f}"


def test_fig2_caption_numbers(tex, fig2):
    better = fig2["gain_pct"]
    assert better > 0, "SR2's RMSE is no longer below the best classical method's here"
    said = f"\\acrshort{{sr2}} \\acrshort{{rmse}} is ${better:.0f}\\%$ below the best classical"
    assert said in tex, \
        f"caption does not state SR2's RMSE {better:.0f}% below the best classical"
    assert 0.75 <= min(fig2["heights"]) and max(fig2["heights"]) <= 1.05, fig2["heights"]
    assert r"at about $80$--$100\%$ of the reference's height" in tex


def test_fig2_superseded_numbers_are_gone(tex):
    for bad, why in [
        (r"\$z = 2\.81\$", "the z=2.81 example's redshift"),
        (r"1\.91\\,\\mu\$m", "the z=2.81 example's inset wavelength"),
        (r"\$0\.365\$", "the index-216 SR2 RMSE"),
        (r"\$0\.834\$", "the index-216 best-classical RMSE"),
        (r"\$521\$", "the index-216 SR2 Halpha S/N"),
        (r"\$231\$", "the index-216 HR Halpha S/N"),
        (r"\$285\$", "the pre-rebuild well-detected subset size"),
        (r"\$1\.148\$", "the index-99 SR2 RMSE"),
        (r"\$1\.131\$", "the index-99 best-classical RMSE"),
        (r"\$z = 6\.55\$", "the z=6.55 example's redshift"),
        (r"\$z = 2\.33\$", "the z=2.33 example, where SR2 adds a line"),
        (r"\$z = 2\.34\$", "the z=2.34 example, where SR2 splits 5007"),
    ]:
        assert not re.search(bad, tex), f"paper still quotes {why}"


# ── Bibliography ──────────────────────────────────────────────────────────────
# The 2026-07-30 citation audit left references.bib and the cite keys matching
# exactly, but nothing enforced it: a methods section removed on 2026-09-07
# took its citations with it and left six entries behind, never checked
# against any record.  Either direction is a defect -- an orphan entry is
# unverified material waiting to be cited, a missing one an undefined citation.
BIB = REPO / "paper" / "references.bib"


def test_bibliography_matches_the_citations(tex):
    if not BIB.exists():
        pytest.skip("references.bib not present")
    body = re.sub(r"(?<!\\)%.*", "", tex)
    cited = {k.strip() for group in re.findall(r"\\cite[a-z]*\*?(?:\[[^\]]*\])*\{([^}]*)\}", body)
             for k in group.split(",")}
    defined = set(re.findall(r"^@[A-Za-z]+\{([^,\s]+),", BIB.read_text(encoding="utf-8"), re.M))
    assert not cited - defined, f"cited but not in references.bib: {sorted(cited - defined)}"
    assert not defined - cited, f"in references.bib but never cited: {sorted(defined - cited)}"


# ── the tuned parameters, as the paper states them ────────────────────────────
# classical_params.json and the cache builder once held separate copies of
# these values and diverged for a day, making every classical number in the
# paper wrong while the suite stayed green.  The manuscript is a third copy,
# and until now nothing checked it against the other two: it described the
# matched filter's fitting window as 3 LSF widths where the tuned value is 4.
PARAMS = REPO / "cache_logR_tuned" / "classical_params.json"


@pytest.fixture(scope="module")
def tuned():
    if not PARAMS.exists():
        pytest.skip("classical_params.json not present")
    import json
    return json.loads(PARAMS.read_text())["tuned"]


def test_paper_states_the_tuned_parameters(tex, tuned):
    flat = " ".join(tex.split())
    checks = [
        (rf"\$\\mathrm{{SNR}} = {tuned['wiener']['snr']:.0f}\$", "Wiener SNR"),
        (rf"\$\\lambda = {tuned['tikhonov']['lam']:.0f}\$", "Tikhonov lambda"),
        (rf"\$\\lambda = {tuned['tv']['lam']}\$", "TV lambda"),
        (rf"\${tuned['tv']['n_iter']}\$~iterations", "TV iterations"),
        (rf"\$\\lambda = {tuned['sparse']['lam']}\$", "FISTA lambda"),
        (rf"\$\\geq {tuned['mf']['detect_snr']:.0f}\\sigma\$", "MF detection threshold"),
    ]
    for pattern, what in checks:
        assert re.search(pattern, flat), \
            f"paper does not state the tuned value for {what} ({pattern})"
    # Both single-iteration methods must be described as such.
    assert tuned["rl"]["n_iter"] == 1 and tuned["sparse"]["n_iter"] == 1, \
        "Richardson-Lucy or FISTA is no longer tuned to a single iteration"
    assert flat.count("a single iteration") >= 2, \
        "paper no longer says both iterative methods run for a single iteration"


def test_abstract_is_under_250_words(tex):
    """ApJ's limit; the abstract grew past it once (264 words, 2026-12-01)."""
    body = tex[tex.index("\\begin{abstract}") + 16:tex.index("\\end{abstract}")]
    n = len(body.split())
    assert n < 250, f"the abstract is {n} words"
