# SPDX-FileCopyrightText: 2026 Handelsonderneming S.D. Broekhoven, trading as ITEagle Europe
# SPDX-License-Identifier: GPL-3.0-only
"""Ringing clamp for cut-out textures (cutout.py) and its workflow wiring.
Synthetic, procedurally generated images only (no game data, no weights)."""

import numpy as np

from conftest import FAKE_MODEL, cutout_texture, source_png
from remaster_toolkit import alpha, cutout, imagebuf, ops, workflows
from remaster_toolkit import recipe as R
from remaster_toolkit.executor import Context, build_asset
from remaster_toolkit.resample import resize

SCHEMAS = R.schemas_dir()
HAVE_SCHEMAS = SCHEMAS is not None and (SCHEMAS / R.RECIPE_SCHEMA).exists()
MODELS = {"sr": FAKE_MODEL}


def leaf(n=32, seed=3):
    """Smooth-alpha leaf: soft disk edge, noisy green colour, black under alpha 0."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:n, 0:n]
    r = np.hypot(x - n / 2 + 0.5, y - n / 2 + 0.5) / (n * 0.35)
    a = np.clip((1.0 - r) * 4 + 0.5, 0, 1).astype(np.float32)
    rgb = np.stack([0.15 + 0.3 * rng.random((n, n)), 0.4 + 0.4 * rng.random((n, n)),
                    0.05 + 0.1 * rng.random((n, n))], axis=2).astype(np.float32)
    rgb[a <= 0] = 0.0
    return np.concatenate([rgb, a[:, :, None]], axis=2)


def ringing_up(img, s=2):
    """Sharpening stand-in for learned SR: Lanczos x s plus unsharp overshoot (halos)."""
    up = resize(img, img.shape[1] * s, img.shape[0] * s, "lanczos3", "clamp", clip=False)
    blur = resize(resize(up, img.shape[1], img.shape[0], "area"), up.shape[1], up.shape[0], "bilinear")
    out = up.copy()
    out[:, :, :3] = np.clip(up[:, :, :3] + 1.5 * (up[:, :, :3] - blur[:, :, :3]), 0, 1)
    out[:, :, 3] = np.clip(up[:, :, 3], 0, 1)
    return out.astype(np.float32)


def test_clamp_removes_colour_halo_and_keeps_alpha():
    src = leaf()
    dil = alpha.edge_dilate(src, 0.5)
    out = ringing_up(dil)
    before = cutout.halo_report(out, src)
    res = cutout.ringing_clamp(out, dil)
    after = cutout.halo_report(res, src)
    assert before["halo-color-visible"] > 0.05
    assert after["halo-color-visible"] < 0.02  # residual: partial-alpha source texels under the dilated fill
    assert after["halo-color"] < before["halo-color"]
    np.testing.assert_array_equal(res[:, :, 3], out[:, :, 3])  # alpha unchanged
    assert res.dtype == np.float32


def test_clamp_keeps_hidden_fill_not_black():
    src = leaf()
    dil = alpha.edge_dilate(src, 0.5)
    out = ringing_up(dil)
    res = cutout.ringing_clamp(out, dil)
    hidden = out[:, :, 3] < 0.5
    near_black = lambda x: (x[:, :, :3].max(axis=2) <= 2 / 255) & hidden  # noqa: E731
    assert near_black(res).sum() <= near_black(out).sum()
    assert res[:, :, 1][hidden].mean() > 0.3  # dilated green fill survives


def test_clamp_is_identity_inside_range_and_rgb_only():
    rng = np.random.default_rng(0)
    src = rng.random((8, 8, 3)).astype(np.float32)
    out = resize(src, 16, 16, "bilinear")  # bilinear never leaves the footprint range
    np.testing.assert_allclose(cutout.ringing_clamp(out, src), out, atol=1e-6)


def test_clamp_wraps_for_tileable():
    src = np.zeros((8, 8, 3), np.float32)
    src[:, 0] = 1.0  # bright column at the left edge: its wrapped neighbour is the right edge
    out = np.full((16, 16, 3), 0.5, np.float32)
    clamp = cutout.ringing_clamp(out, src, mode="clamp")
    wrap = cutout.ringing_clamp(out, src, mode="wrap")
    assert clamp[:, -1].max() == 0.0 and wrap[:, -1].min() == 0.5


def test_workflow_default_unchanged_and_opt_in():
    img = leaf(16)
    meta = {"hash": "sha256:" + "1" * 64, "kind": "classic", "width": 16, "height": 16,
            "colorSpace": "srgb", "alpha": {"present": True, "kind": "smooth", "premultiplied": False},
            "tileable": {"wrapU": False, "wrapV": False, "source": "curated"}}
    plain = workflows.build("synthetic:leaf", meta, "vegetation-cutout", MODELS, scale=2)
    merge = [s for s in plain["steps"] if s["op"] == "alpha-merge"][0]
    assert "ringingClamp" not in merge["params"] and len(merge["inputs"]) == 2
    body = workflows.build("synthetic:leaf", meta, "vegetation-cutout", MODELS, scale=2, ringing_clamp=True)
    merge = [s for s in body["steps"] if s["op"] == "alpha-merge"][0]
    assert merge["params"]["ringingClamp"] is True and merge["inputs"][2] == "dilate"
    if HAVE_SCHEMAS:
        assert R.validate(R.resolve([("material-profile", "synthetic/p.json", body)]), R.RECIPE_SCHEMA) == []
    assert workflows.ringing_clamp_default("vegetation-cutout", "smooth")
    assert workflows.ringing_clamp_default("architecture", "binary-cutout")
    assert not workflows.ringing_clamp_default("architecture", "none")
    assert not workflows.ringing_clamp_default("character-skin", "smooth")
    assert not workflows.ringing_clamp_default("sky", "smooth")


def test_cutout_workflow_end_to_end_with_clamp(tmp_path, monkeypatch):
    def sharp_sr(step, inputs, ctx):
        img = inputs[0]
        s = int(step.get("scale", 2))
        rgba = np.concatenate([img, np.ones(img.shape[:2] + (1,), np.float32)], axis=2)
        return ringing_up(rgba, s)[:, :, :3], {}
    monkeypatch.setitem(ops.OPS, "sr", (sharp_sr, ["tiling"]))
    img = cutout_texture(32)
    data, h = source_png(img)
    meta = {"hash": h, "kind": "classic", "width": 32, "height": 32, "colorSpace": "srgb",
            "alpha": {"present": True, "kind": "binary-cutout", "premultiplied": False, "cutoutThreshold": 0.5},
            "tileable": {"wrapU": False, "wrapV": False, "source": "curated"}}
    outs = {}
    for rc in (False, True):
        body = workflows.build("synthetic:leaf", meta, "vegetation-cutout", MODELS, scale=2, ringing_clamp=rc)
        res = build_asset(R.resolve([("material-profile", "synthetic/p.json", body)]), data,
                          Context(tmp_path / str(rc), device="cpu"))
        assert res["provenance"]["status"] == "succeeded", res["provenance"]["fallback"]
        outs[rc] = imagebuf.png_decode(res["files"]["albedo"])
    np.testing.assert_array_equal(outs[True][:, :, 3], outs[False][:, :, 3])  # alpha identical
    hb = cutout.halo_report(outs[False], img)["halo-color-visible"]
    ha = cutout.halo_report(outs[True], img)["halo-color-visible"]
    assert ha < hb and ha <= 0.01
