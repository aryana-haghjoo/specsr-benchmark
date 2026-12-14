# specsrbench

**Benchmarking deep learning against classical deconvolution for galaxy
spectral super-resolution.**

Seven classical deconvolution methods — cubic interpolation, Wiener, Tikhonov,
Wiener + total variation, Richardson–Lucy, wavelet-sparse FISTA, and a
redshift-informed matched filter — scored against the SR2 deep-learning
pipeline of [`specsr`](https://github.com/aryana-haghjoo/specsr) on 572
held-out JWST/NIRSpec prism spectra from JADES.

```{admonition} The result, stated plainly
:class: important

**At the pixel level, no method meaningfully beats cubic interpolation.**

Scored on one flux scale, all eight methods land within 3% of one another in
mean absolute error, SR2 marginally first. What survives is at the line level,
and it is more interesting than a leaderboard. SR2 recovers line widths and
centres far better than any classical method. It also reports lines at up to
three times the *reference's own* signal to noise while carrying about 80% of
their flux, at false-detection rates of 0.31 (Hβ) and 0.44 ([O II]) against
≤ 0.11 for any classical method.

Line flux ratios fare no better. Measured from integrated Gaussian fluxes, with Hβ and [O III] fitted jointly, no method improves on the interpolated prism spectrum; SR2's ratios are close to the reference's in the median but scatter about twice as widely.

One trap shaped the result more than any other. The prism input and the grating
reference are each z-scored, separately, and the grating's standard deviation is
about three times the prism's. Scored in the prism's own units, every classical
reconstruction is about three times too large against the reference, and SR2,
which was trained in the grating's units, appears to lead by 30%. `specsrbench`
puts every method on the grating's flux scale before scoring it
(`classical.to_reference_scale`).
```

## Quickstart

```bash
specsrbench paths           # where it will look for inputs
specsrbench figures all     # the seven paper figures
specsrbench build all       # the cache they read, from JADES DR4 + the Hub
```

Or from Python:

```python
from specsrbench.data import load_cache
from specsrbench.metrics import mae, mae_scalefree

cache = load_cache()              # every method already on the grating's scale
truth, mask = cache.x_high, cache.valid

for key, recon in cache.arrays.items():
    print(f"{key:9s} MAE {mae(recon, truth, mask):.4f}"
          f"  scale-free {mae_scalefree(recon, truth, mask):.4f}")
```

Reporting `mae` without `mae_scalefree` beside it, or scoring two methods in
different units, is how this project stated conclusions that did not hold. {doc}`guides/guards` is the long
version of why.

```{admonition} Reference
:class: seealso

Paper 2 is in preparation. For the deep-learning models it benchmarks, see

Haghjoo, A., Hemmati, S., Mobasher, B., et al.
*Learning to See Sharper: A Physics-Informed Artificial Intelligence Framework
for Super-Resolving Galaxy Spectra.*
[arXiv:2603.18357](https://arxiv.org/abs/2603.18357)
```

```{toctree}
:maxdepth: 2
:caption: Guides

guides/installation
guides/tutorial
guides/figures
guides/rebuilding
guides/guards
```

```{toctree}
:maxdepth: 2
:caption: Reference

api/index
```
