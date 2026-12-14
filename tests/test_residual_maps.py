"""Figures 3 and 4 must place each pixel at its own wavelength.

The grid is logarithmic.  Until 2026-10-20 the maps were drawn with ``imshow``
and a linear extent, which spaces pixels uniformly: every ridge sat at the
wrong wavelength while the line tracks and scatter panels were correct
(H-alpha at z = 3, 2.63 um, appeared at 3.49 um).  These tests build the figure from a synthetic
log-grid cache, which needs no data, and check where one bright column lands.
"""
from __future__ import annotations

from importlib import import_module

import numpy as np
import pytest

pytest.importorskip("matplotlib")

from matplotlib.collections import QuadMesh  # noqa: E402

from specsrbench.methods import NON_HR  # noqa: E402

#: figure module -> how many maps it draws.  Cubic has no ``method - cubic``.
N_MAPS = {"fig3_residual_maps": len(NON_HR), "fig4_method_changes": len(NON_HR) - 1}

WL = np.geomspace(1.0, 5.3, 400)
N = 16
J = int(np.searchsorted(WL, 2.625))     # H-alpha at z = 3


class _FakeCache:
    wl_high = WL
    z = np.linspace(1.0, 4.0, N)
    n_spectra = N
    x_high = np.zeros((N, WL.size))

    def __init__(self):
        bright = self.x_high.copy()
        bright[:, J] = 1.0
        self.arrays = {"HR": self.x_high, **{k: bright for k in NON_HR}}

    def summary(self) -> str:
        return "synthetic log-grid cache"


@pytest.fixture(params=sorted(N_MAPS))
def figure(request, tmp_path, monkeypatch):
    """Build one map figure and keep it open, since ``build`` closes it."""
    import matplotlib.pyplot as plt

    kept = []
    monkeypatch.setattr(plt, "close", lambda fig=None: kept.append(fig))
    module = import_module(f"specsrbench.figures.{request.param}")
    module.build(cache=_FakeCache(), outdir=tmp_path)
    fig = kept[-1]
    yield fig, N_MAPS[request.param]
    monkeypatch.undo()
    plt.close(fig)


def _map_axes(fig):
    """The map panels; the colorbar carries a mesh too but no title."""
    return [ax for ax in fig.axes if ax.get_title()
            and any(isinstance(c, QuadMesh) for c in ax.collections)]


def test_bright_column_is_drawn_at_its_wavelength(figure):
    fig, n_maps = figure
    axes = _map_axes(fig)
    assert len(axes) == n_maps
    for ax in axes:
        mesh = next(c for c in ax.collections if isinstance(c, QuadMesh))
        x_edges = mesh.get_coordinates()[0, :, 0]
        assert x_edges.size == WL.size + 1
        # The cell straddles its true wavelength, not the uniformly spaced
        # position a linear extent would give it (~3.49 um).
        assert x_edges[J] < WL[J] < x_edges[J + 1]
        assert abs(0.5 * (x_edges[J] + x_edges[J + 1]) - 2.625) < 0.01


def test_maps_span_the_grid(figure):
    fig, n_maps = figure
    axes = _map_axes(fig)
    assert len(axes) == n_maps
    for ax in axes:
        assert ax.get_xlim() == (WL[0], WL[-1])
