"""Figure 4 -- ``method - cubic``: what each method changes in its input.

Figure 3's residuals are dominated by error the classical methods share: the
grating's noise and the blurring already in the prism.  Subtracting the cubic
interpolation instead of the grating removes it.  The seven methods that change
their input are drawn on a scale 5x tighter than figure 3's.
"""
from __future__ import annotations

from pathlib import Path

from .. import paths, style
from ..data import load_cache
from ..methods import NON_HR, registry
from ._maps import COLORS, MapDrawer

VMAX = 0.3
N_COLS = 4
#: Cubic interpolation is the baseline, so it has no panel.
CHANGE_KEYS = tuple(k for k in NON_HR if k != "LR")


def build(cache=None, outdir: Path | None = None) -> Path:
    style.use_agg()
    import matplotlib.pyplot as plt

    style.use_paper_style()
    cache = cache or load_cache()
    outdir = Path(outdir) if outdir else paths.figures_dir()
    outdir.mkdir(parents=True, exist_ok=True)
    reg = registry(color_overrides=COLORS)

    print(cache.summary())
    maps = MapDrawer(cache)
    base = cache.arrays["LR"][maps.order]

    # Half-width columns, so the short last row can be centred.
    n_rows = -(-len(CHANGE_KEYS) // N_COLS)
    fig = plt.figure(figsize=(14, 4.3 * n_rows))
    gs = fig.add_gridspec(n_rows, 2 * N_COLS, hspace=0.2, wspace=0.14,
                          left=0.06, right=0.92, top=0.96, bottom=0.07)
    for i, key in enumerate(CHANGE_KEYS):
        row, col = divmod(i, N_COLS)
        shift = N_COLS - min(N_COLS, len(CHANGE_KEYS) - row * N_COLS)
        ax = fig.add_subplot(gs[row, 2 * col + shift:2 * col + shift + 2])
        maps.draw(ax, cache.arrays[key][maps.order] - base, VMAX,
                  f"({chr(97 + i)}) {reg[key].label}", ylabel=col == 0)
        if row == n_rows - 1:
            ax.set_xlabel(r"$\lambda$ ($\mu$m)", fontsize=9)

    maps.colorbar(fig, [0.93, 0.07, 0.015, 0.89], VMAX, "Change (method $-$ cubic)")

    out = outdir / "fig_method_changes.pdf"
    plt.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {out}")
    return out
