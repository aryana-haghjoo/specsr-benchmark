"""Shared drawing for the two map figures (3: residuals, 4: method changes).

Every map stacks all held-out spectra with redshift running up, on the true
log-spaced pixel edges, with the loci ``lambda_obs = lambda_rest (1 + z)`` of
eight strong lines, following Figure 5 of Paper 1.  The loci are what makes a
map readable: a ridge that follows one is a real line, one that does not is
instrumental.
"""
from __future__ import annotations

import numpy as np

#: The maps draw on a diverging colour map, where deeppink and teal read as
#: data rather than as legend entries.
COLORS = {"LR": "gray", "TV": "mediumseagreen"}

#: Rest wavelengths (um) of the lines traced over each map.
EM_LINE_TRACKS: dict[str, float] = {
    r"Ly$\alpha$": 0.1216, r"[OII]": 0.3727, r"H$\beta$": 0.4861,
    r"[OIII]": 0.5007, r"H$\alpha$": 0.6563, r"HeI": 1.0830,
    r"Pa$\beta$": 1.2818, r"Pa$\alpha$": 1.8751,
}

#: Where along each track its name tag goes, as a fraction of the visible span.
#: Hand-tuned for this panel geometry: Hbeta and [OIII] run ~10 rows apart
#: everywhere, so they can only be separated in wavelength, and [OII] crowds
#: them near the top.
_TRACK_LABEL_FRAC = {
    r"Ly$\alpha$": 0.30, r"[OII]": 0.33, r"H$\beta$": 0.23, r"[OIII]": 0.44,
    r"H$\alpha$": 0.44, r"HeI": 0.50, r"Pa$\beta$": 0.75, r"Pa$\alpha$": 0.65,
}



class MapDrawer:
    """Draws ``(spectrum, wavelength)`` maps sorted by redshift."""

    def __init__(self, cache):
        wl, z = cache.wl_high, np.asarray(cache.z)
        self.wl, self.n = wl, cache.n_spectra
        self.order = np.argsort(z)
        self.z = z[self.order]
        # pcolormesh on the true pixel edges, not imshow with an extent: imshow
        # spaces pixels uniformly, and the grid is logarithmic, so an extent
        # drew every ridge at the wrong wavelength (H-alpha at z=3 landed at
        # 3.5 um instead of 2.6) while the tracks were drawn correctly.
        mid = np.sqrt(wl[:-1] * wl[1:])
        self.wl_edges = np.concatenate([[wl[0] ** 2 / mid[0]], mid, [wl[-1] ** 2 / mid[-1]]])
        # Rows are labelled by redshift, the physical axis, not by row number.
        # The lowest-z spectrum sits at the bottom, so tracks run up and right.
        self.ticks = [(min(int(np.searchsorted(self.z, v)), self.n - 1), str(v))
                      for v in (0, 1, 2, 3, 4, 5, 10) if self.z[0] <= v <= self.z[-1]]

    def draw(self, ax, data, vmax, title, *, ylabel, labels=True):
        import matplotlib.patheffects as pe

        ax.pcolormesh(self.wl_edges, np.arange(self.n + 1), data, vmin=-vmax,
                      vmax=vmax, cmap="RdBu_r", shading="flat", rasterized=True)
        ax.set_title(title, pad=3)
        ax.set_yticks([p for p, _ in self.ticks])
        ax.set_yticklabels([t for _, t in self.ticks] if ylabel else [])
        if ylabel:
            ax.set_ylabel(r"Redshift $z$", fontsize=9)
        wl_track = np.linspace(float(self.wl[0]), float(self.wl[-1]), 300)
        for lname, lam_rest in EM_LINE_TRACKS.items():
            z_track = wl_track / lam_rest - 1.0
            rows = np.interp(z_track, self.z, np.arange(self.n), left=-1, right=self.n + 1)
            vis = (z_track >= self.z[0]) & (z_track <= self.z[-1])
            if vis.sum() < 2:
                continue
            ax.plot(wl_track[vis], rows[vis], color="k", lw=0.6, ls="--",
                    alpha=0.5, zorder=5)
            if not labels:
                continue
            j = int(_TRACK_LABEL_FRAC.get(lname, 0.5) * (vis.sum() - 1))
            # Bold on an opaque white halo: RdBu_r is saturated enough that a
            # plain black tag disappears on the ridge it annotates.
            ax.text(wl_track[vis][j], rows[vis][j], lname, fontsize=7.5,
                    ha="center", va="bottom", color="black", zorder=6,
                    fontweight="bold",
                    path_effects=[pe.withStroke(linewidth=2.2, foreground="w")])
        ax.set_xlim(self.wl.min(), self.wl.max())
        ax.set_ylim(0, self.n)

    @staticmethod
    def colorbar(fig, rect, vmax, label):
        import matplotlib.pyplot as plt

        sm = plt.cm.ScalarMappable(cmap=plt.get_cmap("RdBu_r"),
                                   norm=plt.Normalize(vmin=-vmax, vmax=vmax))
        sm.set_array([])
        fig.colorbar(sm, cax=fig.add_axes(rect)).set_label(label, fontsize=9)
