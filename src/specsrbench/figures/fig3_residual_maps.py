"""Figure 3 -- residual maps: ``method - reference`` for all eight methods.

Every held-out spectrum, sorted by redshift, with the scatter of the residual
beneath each map against the reference's own noise floor.

The seven classical maps are nearly indistinguishable at this scale.  That is
not a bug: each classical method moves
its cubic input by 2-11% of its residual against the grating.  Figure 4 shows
those changes on a scale 5x tighter.  From 2026-12-01 to 2026-12-14 both were
one figure with only four of the residual maps, which left the reader to take
the other four on trust.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import paths, style
from ..data import load_cache
from ..methods import NON_HR, registry
from ._maps import COLORS, MapDrawer

VMAX = 1.5
N_COLS = 4


def build(cache=None, outdir: Path | None = None) -> Path:
    style.use_agg()
    import matplotlib.pyplot as plt
    from scipy.ndimage import gaussian_filter1d

    style.use_paper_style()
    cache = cache or load_cache()
    outdir = Path(outdir) if outdir else paths.figures_dir()
    outdir.mkdir(parents=True, exist_ok=True)
    reg = registry(color_overrides=COLORS)

    print(cache.summary())
    maps = MapDrawer(cache)
    wl, hr = cache.wl_high, cache.x_high[maps.order]

    # The reference's own high-frequency scatter, as the floor each method's
    # residual is judged against.
    hr_hp = cache.x_high - gaussian_filter1d(cache.x_high, sigma=10, axis=1)
    hr_noise_floor = 1.4826 * np.nanmedian(
        np.abs(hr_hp - np.nanmedian(hr_hp, axis=0)), axis=0)

    n_rows = -(-len(NON_HR) // N_COLS)
    fig = plt.figure(figsize=(14, 5.4 * n_rows))
    outer = fig.add_gridspec(n_rows, 1, hspace=0.2, left=0.06, right=0.92,
                             top=0.97, bottom=0.05)
    for i, key in enumerate(NON_HR):
        row, col = divmod(i, N_COLS)
        if col == 0:
            inner = outer[row].subgridspec(2, N_COLS, height_ratios=[3.2, 1],
                                           hspace=0.05, wspace=0.06)
        ax_map = fig.add_subplot(inner[0, col])
        ax_sct = fig.add_subplot(inner[1, col])
        resid = cache.arrays[key][maps.order] - hr
        rsc = 1.4826 * np.nanmedian(np.abs(resid - np.nanmedian(resid, axis=0)), axis=0)
        maps.draw(ax_map, resid, VMAX, f"({chr(97 + i)}) {reg[key].label}",
                  ylabel=col == 0)
        ax_map.set_xticklabels([])

        ax_sct.plot(wl, rsc, lw=1.0, label=r"$\sigma_\mathrm{resid}$")
        ax_sct.plot(wl, hr_noise_floor, lw=0.9, ls="--", color="gray",
                    label="HR noise floor")
        ax_sct.set_xlim(wl.min(), wl.max())
        ax_sct.set_ylim(0, 1.8)
        if row == n_rows - 1:
            ax_sct.set_xlabel(r"$\lambda$ ($\mu$m)", fontsize=9)
        if col == 0:
            ax_sct.set_ylabel("Scatter", fontsize=8)
            ax_sct.legend(fontsize=7, loc="upper right")
        else:
            ax_sct.set_yticklabels([])

    maps.colorbar(fig, [0.93, 0.05, 0.015, 0.92], VMAX, "Residual (method $-$ HR)")

    out = outdir / "fig_residual_maps.pdf"
    plt.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {out}")
    return out
