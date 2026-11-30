# SPDX-FileCopyrightText: 2026 Handelsonderneming S.D. Broekhoven, trading as ITEagle Europe
# SPDX-License-Identifier: GPL-3.0-only
"""Ringing clamp for cut-out textures (vegetation, grates, cut-out world textures).

Learned SR and sharp kernels overshoot at colour edges: bright or dark halos
and an over-sharpened ("painterly") look around leaves. For textures that the
renderer alpha-tests, this clamps the enhanced colour to the local range of the
SR input: every output texel's colour stays within the min/max of the source
texels of its footprint (:func:`resample.footprint_minmax`, the window the
halo metric uses). Alpha is never changed.

The clamp is premultiplied on texels that pass the alpha test (alpha >= the
cut-out threshold), so partially transparent source texels bound the visible
colour by what they contribute, and straight on the other texels against the
edge-dilated reference, so hidden colour keeps the dilated fill and is never
forced to black (no dark fringes under straight-alpha filtering).
"""

from __future__ import annotations

import numpy as np

from .resample import footprint_minmax

EPS = 1.0 / 255


def ringing_clamp(out: np.ndarray, reference: np.ndarray, threshold: float = 0.5,
                  mode="clamp") -> np.ndarray:
    """Clamp the colour of ``out`` (HxWx3|4, output size) to the footprint range
    of ``reference`` (source size; the SR input, i.e. the edge-dilated source
    for alpha textures). ``mode`` is the resample edge mode (or a (rows, cols)
    pair). Returns float32; alpha is copied unchanged."""
    oh, ow = out.shape[:2]
    res = out.astype(np.float32).copy()
    ref = reference.astype(np.float32)
    lo, hi = footprint_minmax(ref[:, :, :3], ow, oh, mode)
    straight = np.clip(out[:, :, :3], lo, hi)
    if out.shape[2] < 4 or ref.shape[2] < 4:
        res[:, :, :3] = straight
        return res
    a_ref = ref[:, :, 3:4]
    plo, phi = footprint_minmax(ref[:, :, :3] * a_ref, ow, oh, mode)
    a = out[:, :, 3:4].astype(np.float32)
    pm = np.clip(out[:, :, :3] * a, plo, phi)
    premul = np.clip(pm / np.maximum(a, 1e-6), 0.0, 1.0)
    res[:, :, :3] = np.where(a >= threshold, premul, straight)
    return res


def halo_report(out: np.ndarray, source: np.ndarray, threshold: float = 0.5,
                mode="clamp", tol: float = 2 * EPS) -> dict:
    """Halo fractions of ``out`` against the raw ``source`` (premultiplied
    colour + alpha, as ``effects.qa_metrics`` ``halo-fraction`` with alpha-blend
    semantics), split into colour and alpha parts, plus the colour halo on
    texels that pass the alpha test."""
    oh, ow = out.shape[:2]
    s = source.astype(np.float64)
    o = out.astype(np.float64)
    ss = np.concatenate([s[:, :, :3] * s[:, :, 3:4], s[:, :, 3:4]], axis=2)
    so = np.concatenate([o[:, :, :3] * o[:, :, 3:4], o[:, :, 3:4]], axis=2)
    lo, hi = footprint_minmax(ss, ow, oh, mode)
    oob = (so < lo - tol) | (so > hi + tol)
    rgb = oob[:, :, :3].any(axis=2)
    vis = o[:, :, 3] >= threshold
    return {"halo-fraction": float(oob.any(axis=2).mean()),
            "halo-color": float(rgb.mean()),
            "halo-alpha": float(oob[:, :, 3].mean()),
            "halo-color-visible": float(rgb[vis].mean()) if vis.any() else 0.0}
