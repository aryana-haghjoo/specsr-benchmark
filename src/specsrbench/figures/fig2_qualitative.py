"""Figure 2 -- one held-out galaxy, every method, with an H-beta + [O III] inset.

The example is chosen to show the three lines of the inset clearly:

1. all four diagnostic lines lie on valid grating pixels and are detected there
   at S/N > 10 (58 galaxies);
2. SR2 draws H-beta, 4959 and 5007 each as a single peak where the grating has
   it (:func:`clean_triplet`) and adds no prominent line the grating does not
   show (:func:`spurious_peaks`); 15 of the 58 pass both.

That selects SR2 at its best, not a typical case, and the paper says so: SR2's
RMSE gain is 11% here against a median of -2% over the 58.  #1 (z = 5.35) is
used because the prism itself separates the three lines and SR2 draws them at
78-102% of the grating's height.  It replaced, on 2026-12-13, #480 (z = 2.34),
whose 5007 SR2 splits in two; before that came #48 (z = 2.33, a spurious line)
and #188 (z = 6.55), which was hard to read.

``tests/test_paper_consistency.py`` recomputes the rule and the caption.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import paths, style
from ..data import load_cache
from ..methods import NON_HR, registry

#: Figure 2 names the prism baseline by what it is (an interpolation of the
#: low-resolution input) and spells out TV's Wiener prefilter.
LABELS = {"LR": "LR (cubic)", "TV": "Wiener + TV"}

#: The held-out spectrum drawn.  See the module docstring for why this one.
I_SHOW = 1

#: Margin of the inset beyond H-beta on the blue side and 5007 on the red, in
#: microns.  The inset spans the three lines whatever the redshift; a fixed
#: window around 5007 lost H-beta above z ~ 3.9.
ZOOM_PAD = 0.035

SHORT_NAMES = {"Halpha": r"H$\alpha$", "OIII5007": "[OIII]",
               "Hbeta": r"H$\beta$", "OII3727": "[OII]"}

PANEL_LABELS = "abcdefgh"


def spurious_peaks(sr2, hr, valid, wave, *, rel: float = 0.3,
                   win_kms: float = 600.0) -> list[float]:
    """Wavelengths of prominent SR2 peaks the grating does not show.

    A peak counts if it stands above both 1 normalized-flux unit and 8x SR2's
    own MAD scatter, with prominence above 0.5 and 5x the scatter.  It is
    spurious if the grating, within +-``win_kms``, never reaches ``rel`` of
    its height, or has invalid pixels there (so it cannot confirm it).
    """
    from scipy.signal import find_peaks

    s, h = np.asarray(sr2, float), np.asarray(hr, float)
    noise = 1.4826 * float(np.median(np.abs(s - np.median(s))))
    pk, _ = find_peaks(s, height=max(1.0, 8 * noise), prominence=max(0.5, 5 * noise))
    bad = []
    for p in pk:
        m = np.abs(wave - wave[p]) / wave[p] * 299792.458 < win_kms
        if not np.asarray(valid)[m].all() or np.nanmax(h[m]) < rel * s[p]:
            bad.append(float(wave[p]))
    return bad


#: Vacuum rest wavelengths (microns) of H-beta and the [O III] doublet.
INSET_LINES = (0.486269, 0.496030, 0.500824)


def clean_triplet(sr2, hr, wave, z, *, win_kms: float = 700.0,
                  max_offset_kms: float = 300.0, max_second: float = 0.2) -> bool:
    """SR2 draws H-beta, 4959 and 5007 each as one peak where the grating has it.

    :func:`spurious_peaks` forgives any peak within 600 km/s of a real line, so
    it passed #480, whose 5007 SR2 splits in two, the taller 520 km/s too blue.
    Here SR2's tallest pixel must lie within ``max_offset_kms`` (about one
    grating resolution element) of the grating's, and no second peak in the
    window may exceed ``max_second`` of the first.
    """
    from scipy.signal import find_peaks

    s, h = np.asarray(sr2, float), np.asarray(hr, float)
    for rest in INSET_LINES:
        lam = rest * (1.0 + z)
        m = np.abs(wave / lam - 1.0) * 299792.458 < win_kms
        x, y = wave[m], s[m] - np.median(s[np.abs(wave - lam) < 0.05])
        if abs(x[y.argmax()] / x[h[m].argmax()] - 1.0) * 299792.458 > max_offset_kms:
            return False
        pk, _ = find_peaks(np.r_[-np.inf, y, -np.inf])
        heights = np.sort(y[pk - 1])[::-1]
        if len(heights) > 1 and heights[1] > max_second * heights[0]:
            return False
    return True


def build(cache=None, outdir: Path | None = None, i_show: int = I_SHOW) -> Path:
    style.use_agg()
    import matplotlib.pyplot as plt

    style.use_paper_style()
    cache = cache or load_cache()
    outdir = Path(outdir) if outdir else paths.figures_dir()
    outdir.mkdir(parents=True, exist_ok=True)
    reg = registry(label_overrides=LABELS, include_hr=False)

    print(cache.summary())
    wl = cache.wl_high
    z_show = float(cache.z[i_show])
    hr = cache.x_high[i_show]
    print(f"Showing test spectrum #{i_show}, z={z_show:.2f}")

    panels = [(k, cache.arrays[k][i_show]) for k in NON_HR]

    # Nothing may be clipped.  A percentile ceiling cut the [O III] core off at
    # 3.0 in normalised flux when its true height here is ~24, hiding both the
    # real line and SR2's recovery of it.  Scale from the tallest trace across
    # the reference and all eight reconstructions, so the panels share a limit.
    traces = [hr] + [a for _, a in panels]
    y_max = float(max(np.nanmax(t) for t in traces)) * 1.5
    y_min = -0.4

    hbeta_obs, oiii_obs = 0.4861 * (1.0 + z_show), 0.5007 * (1.0 + z_show)
    zoom_lo, zoom_hi = hbeta_obs - ZOOM_PAD, oiii_obs + ZOOM_PAD
    mask_zoom = (wl >= zoom_lo) & (wl <= zoom_hi)
    y_ins_max = float(max(np.nanmax(t[mask_zoom]) for t in traces)) * 1.06
    y_ins_min = -0.3

    line_obs = sorted([(SHORT_NAMES[k], lam)
                       for k, _lab, lam in cache.line_positions(i_show)],
                      key=lambda t: t[1])

    fig, axes = plt.subplots(4, 2, figsize=(10, 11), sharex=True, sharey=True)
    for idx, (ax, (key, recon)) in enumerate(zip(axes.flat, panels)):
        rmse = float(np.sqrt(np.mean((recon - hr) ** 2)))
        is_sr2 = key == "SR2"

        # The markers were drawn at 0.62 grey on a hairline: against a dense
        # spectrum a reader could not find them, and the inset band -- 0.14 um
        # of a 4.3 um axis -- was invisible.  Both are darker and heavier here,
        # and the band carries edges, so the zoom region can be located at a
        # glance.  They stay below the data in z-order; only the contrast moved.
        for _lshort, lam_obs in line_obs:
            ax.axvline(lam_obs, color="0.35", lw=1.0, ls="--", alpha=0.95, zorder=1)
        ax.axvspan(zoom_lo, zoom_hi, color="0.55", alpha=0.42, zorder=0, lw=0)
        for edge in (zoom_lo, zoom_hi):
            ax.axvline(edge, color="0.45", lw=0.7, ls="-", alpha=0.85, zorder=1)
        ax.axhline(0, color="0.80", lw=0.4, zorder=0)
        ax.plot(wl, hr, color="0.20", lw=0.55, alpha=0.65, zorder=3)
        ax.plot(wl, recon, color=reg[key].color, lw=0.82, alpha=0.92, zorder=4)

        # symlog keeps the faint continuum readable while showing the line
        # cores at full height: linear below 1.0, logarithmic above.
        ax.set_yscale("symlog", linthresh=1.0, linscale=0.6)
        ax.set_ylim(y_min, y_max)
        ax.set_xlim(wl.min(), wl.max())
        for spine in ax.spines.values():
            spine.set_edgecolor("0.30")
            spine.set_linewidth(0.7)
        if is_sr2:
            ax.set_facecolor((1.00, 0.97, 0.93))

        axins = ax.inset_axes([0.52, 0.54, 0.46, 0.43])
        axins.plot(wl[mask_zoom], hr[mask_zoom], color="0.20", lw=0.80,
                   alpha=0.75, zorder=3)
        axins.plot(wl[mask_zoom], recon[mask_zoom], color=reg[key].color,
                   lw=1.0, alpha=0.95, zorder=4)
        axins.axhline(0, color="0.80", lw=0.4, zorder=0)
        axins.set_xlim(zoom_lo, zoom_hi)
        axins.set_ylim(y_ins_min, y_ins_max)
        axins.set_xticks([hbeta_obs, oiii_obs])
        axins.xaxis.set_major_formatter(plt.matplotlib.ticker.FormatStrFormatter("%.2f"))
        axins.tick_params(labelsize=6.5, pad=1.5, length=2.5)
        # Keep the y ticks: the peak height is the point of the inset.
        axins.set_yticks([0, round(y_ins_max * 0.5), round(y_ins_max * 0.9)])
        axins.tick_params(axis="y", labelsize=6.0, pad=1.0, length=2.0)
        axins.text(0.96, 0.94, r"H$\beta$ + [OIII]", transform=axins.transAxes,
                   fontsize=8, va="top", ha="right", color="0.35")
        for spine in axins.spines.values():
            spine.set_edgecolor("0.40")
            spine.set_linewidth(0.7)
        axins.set_facecolor("white")

        ax.set_title(reg[key].label, color="black", pad=4,
                     fontweight="bold" if is_sr2 else "normal")
        ax.text(0.018, 0.975, f"({PANEL_LABELS[idx]})", transform=ax.transAxes,
                fontweight="bold", va="top", ha="left", color="0.20")
        # Boxed: at low redshift the inset band crosses the label.
        ax.text(0.018, 0.870, f"RMSE = {rmse:.3f}", transform=ax.transAxes,
                va="top", ha="left", color="0.40", zorder=6,
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))

        # Line labels on panel (a) only.  The inset occupies y = 0.54-0.97, so
        # the tags sit at 0.47/0.37 -- below it, above the continuum noise.
        if idx == 0:
            for j, (lshort, lam_obs) in enumerate(line_obs):
                ax.text(lam_obs, [0.47, 0.37][j % 2], lshort,
                        transform=ax.get_xaxis_transform(), fontsize=7,
                        ha="center", va="center", color="0.35",
                        bbox=dict(fc="white", ec="0.75", boxstyle="round,pad=0.4",
                                  linewidth=0.5, alpha=0.95))

    for ax in axes[-1, :]:
        ax.set_xlabel("λ (μm)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Flux (Normalized)")

    fig.tight_layout(h_pad=0.9, w_pad=0.55)
    out = outdir / "fig_jades_qualitative.pdf"
    plt.savefig(out, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"Saved → {out}")
    return out
