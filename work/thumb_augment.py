"""Photometric draws shared by thumbnail training and prior fitting."""

import numpy as np


def colour_matrix(hue, hused, sat, sused):
    """Per-sample 3x3 hue-and-saturation map, saturation @ hue, flattened to (n, 9).

    Tint and gain are NOT part of this matrix: they are applied to the pixels and to the thumbnail
    separately, as scalar multiplies, exactly as before the thumbnail existed. Folding them in here as well
    applied each of them twice (tint up to 1.44, gain up to 2.25 of the intended range), which
    `work/check_thumb_aug.py` caught as rows whose thumbnail moved although no op had been drawn.

    Hue: rotation about the grey axis, H = c I + (1-c) J + s K with J = 1/3 and K = (1/sqrt3) [[0,1,-1],
    [-1,0,1], [1,-1,0]], which preserves the channel average. Saturation mixes toward weighted grey.
    """
    n = hue.shape[0]
    eye = np.eye(3, dtype=np.float32)
    c, s = np.cos(hue), np.sin(hue)
    J = np.full((3, 3), 1.0 / 3.0, np.float32)
    K = np.array([[0.0, 1.0, -1.0], [-1.0, 0.0, 1.0], [1.0, -1.0, 0.0]], np.float32) / np.sqrt(3.0)
    H = c[:, None, None] * eye[None] + (1.0 - c)[:, None, None] * J[None] + s[:, None, None] * K[None]
    w = np.array([0.299, 0.587, 0.114], np.float32)
    S = sat[:, None, None] * eye[None] + (1.0 - sat)[:, None, None] * w[None, None, :]
    H = np.where(hused[:, None, None] > 0, H, eye[None])
    S = np.where(sused[:, None, None] > 0, S, eye[None])
    return (S @ H).reshape(n, 9).astype(np.float32)


def picks(n, rng, perms, tint_p, hint_p, expo, exact_photo=False, colour_aug=True,
          dc=0.0, dc_p=0.5):
    """Draw the per-sample augmentation.

    Photometric family: per-channel tint, then a global gain, then an angular hue rotation about the
    grey axis, then a saturation scale, then a gamma - all clipped to [0, 1] at each step, because the
    input at inference is an 8-bit image. Hue and saturation compose into one 3x3 matrix `amix`.
    Apply the resulting draw to both sampled colours and thumbnail values.

    Ranges: tint U(0.8, 1.2), gain U(0.55, 1.5), gamma U(0.4, 2.5), hue U(-25, 25)
    degrees, saturation U(0.4, 1.6). Gain followed by a clip plus a gamma is how a contrast curve is
    produced from these primitives, which is what the AM_BP canary pair needs.

    `exact_photo` restricts the jitter to ops the 54-number summary can follow exactly (tint and gain
    at most 1, no gamma, no hue, no saturation change). Its measured 0.00 z mismatch is what makes it
    useful as a *consistency control*, not as a recipe: it costs the augmentation.
    """
    k = int(rng.integers(0, len(perms)))
    m = rng.random(n) < tint_p
    tint = np.ones((n, 3), np.float32)
    if m.any():
        hi = 1.0 if exact_photo else 1.2
        tint[m] = rng.uniform(0.8, hi, size=(int(m.sum()), 3)).astype(np.float32)
    rng.random(n)                                        # blur mask, drawn but unused
    gain = np.ones(n, np.float32)
    gmask = np.zeros(n, np.float32)
    gam = np.ones(n, np.float32)
    hue = np.zeros(n, np.float32)
    sat = np.ones(n, np.float32)
    hused = np.zeros(n, np.float32)
    sused = np.zeros(n, np.float32)
    if expo:
        gm = rng.random(n) < 0.5
        if gm.any():
            hi = 1.0 if exact_photo else 1.5
            gain[gm] = rng.uniform(0.55, hi, size=(int(gm.sum()), 1, 1)).astype(np.float32)[:, 0, 0]
        mm = rng.random(n) < 0.5
        if mm.any():
            gam[mm] = rng.uniform(0.4, 2.5, size=(int(mm.sum()), 1, 1)).astype(np.float32)[:, 0, 0]
            if exact_photo:
                gam[:] = 1.0                   # drawn to keep the RNG in step; not applied
                gmask[:] = 0.0
            else:
                gmask[mm] = 1.0
        if colour_aug and not exact_photo:
            hm = rng.random(n) < 0.5
            if hm.any():
                hue[hm] = np.deg2rad(rng.uniform(-25.0, 25.0, size=int(hm.sum()))).astype(np.float32)
                hused[hm] = 1.0
            sm = rng.random(n) < 0.5
            if sm.any():
                sat[sm] = rng.uniform(0.4, 1.6, size=int(sm.sum())).astype(np.float32)
                sused[sm] = 1.0
        else:
            rng.random(n)                      # keep the draw count identical
            rng.random(n)
    hmask = (rng.random(n) < hint_p).astype(np.float32)
    # DC offset: a per-channel additive pedestal, independently drawn per channel. Every other op in
    # this chain fixes zero, so exact black stayed black and the model was never asked to tolerate a
    # near-black floor; textures whose background is deliberately not black exposed that.
    dcoff = np.zeros((n, 3), np.float32)
    if dc:
        m = rng.random(n) < dc_p
        if m.any():
            dcoff[m] = rng.uniform(0.0, dc, size=(int(m.sum()), 3)).astype(np.float32)
    amix = colour_matrix(hue, hused, sat, sused)
    return k, tint, gain, gmask, gam, hmask, amix, dcoff


def apply_photo(rgb, tint, gain, gmask, gam, amix, dcoff=None):
    """Apply one draw to (rows, samples, RGB) values."""
    rgb = np.clip(rgb * tint[:, None, :], 0, 1)
    rgb = np.clip(rgb * gain[:, None, None], 0, 1)
    if amix is not None:
        rgb = np.clip(np.einsum("bij,bnj->bni", amix.reshape(-1, 3, 3), rgb), 0, 1)
    selected = gmask.astype(bool)
    rgb[selected] **= gam[selected, None, None]
    if dcoff is not None:
        rgb = np.clip(rgb + dcoff[:, None, :], 0, 1)   # additive pedestal, applied last
    return rgb

