# Third-party notices

**Status (2026-11-30):** this repository contains no vendored or redistributed third-party code, data, fonts, images or model weights.

Third-party software is *used* but not distributed. Licences are as declared by the upstream packages (PyPI metadata, checked 2026-11-30; the latest release was checked where `pyproject.toml` gives only a lower bound):

| Component | Used by | How | License (per upstream) |
|---|---|---|---|
| [NumPy](https://pypi.org/project/numpy/), [Pillow](https://pypi.org/project/pillow/) | core | installed by the user or CI from PyPI; not vendored | BSD-3-Clause; MIT-CMU (HPND) |
| [PyTorch](https://pypi.org/project/torch/) | optional extra `sr` | installed by the user; not vendored | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib |
| [spandrel](https://pypi.org/project/spandrel/) | optional extra `sr` | installed by the user; not vendored | MIT |
| [safetensors](https://pypi.org/project/safetensors/), [diffusers](https://pypi.org/project/diffusers/), [transformers](https://pypi.org/project/transformers/), [accelerate](https://pypi.org/project/accelerate/) | optional extras `sr`, `diffusion` | installed by the user; not vendored | Apache-2.0 |
| [lpips](https://pypi.org/project/lpips/) | optional extra `metrics` | installed by the user; not vendored | BSD-2-Clause (per this repository's README; PyPI classifier "BSD License") |
| [DISTS_pytorch](https://pypi.org/project/DISTS-pytorch/) | optional extra `metrics` | installed by the user; not vendored | MIT |
| [pytest](https://pypi.org/project/pytest/) 8.4.2, [jsonschema](https://pypi.org/project/jsonschema/) 4.26.0 | tests, CI | installed by the developer or CI; not vendored | MIT |
| [REUSE tool](https://pypi.org/project/reuse/) 5.0.2 | CI licence check | installed by CI; not vendored | Apache-2.0 AND CC0-1.0 AND CC-BY-SA-4.0 AND GPL-3.0-or-later |
| [actions/checkout](https://github.com/actions/checkout), [actions/setup-python](https://github.com/actions/setup-python) | `.github/workflows/` | referenced by pinned commit SHA; executed by GitHub; not vendored | MIT |

All of these licences are compatible with this repository's `GPL-3.0-only` licence ([`LICENSE`](LICENSE)). GPU builds of PyTorch pull in vendor runtime packages under their own terms; they are installed by the user and must never be bundled with an SSTRE distribution.

## User-downloaded models (not redistributed)

Model weights are never bundled or fetched implicitly. Users download weights themselves and register them by SHA-256; the model registry records each weight's licence identifier, source and revision. Weight licences and use restrictions are tracked in SSTRE [RD-007](https://github.com/Handelsonderneming-S-D-Broekhoven/SSTRE/blob/main/docs/research/RD-007-licensing.md) §8 and Q29. Perceptual metrics may download backbone weights through `torchvision` into `TORCH_HOME` on first use; those weights are not redistributed either.

The GNU GPL v3 text in `LICENSE` and `LICENSES/GPL-3.0-only.txt` is the unmodified text published by the Free Software Foundation.

Maintenance follows the SSTRE [notices policy](https://github.com/Handelsonderneming-S-D-Broekhoven/SSTRE/blob/main/docs/policies/notices-policy.md): any change that adds a dependency, or vendors, bundles or redistributes third-party material, updates this file in the same pull request.
