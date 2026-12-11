"""Post-hoc control: does the whisker-stim hotspot land in the barrel field (SSp-bfd)?

Not used for fitting. For each candidate (roll, pitch, A), warp the projected atlas label map into
widefield space and measure where the baseline-corrected stim response falls.
"""
import os
import sys
import json
import numpy as np
import cv2
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import config as C  # noqa: E402
import register as R  # noqa: E402
import enhance  # noqa: E402
import surface as S  # noqa: E402

ATLAS = json.load(open(f"{HERE}/atlas_ids.json"))
BFD = np.array(ATLAS["bfd"])
NAMES = {int(k): v for k, v in ATLAS["names"].items()}
PATH = {int(k): v for k, v in ATLAS["path"].items()}
WIN = slice(100, 116)       # 1.00-1.15 s, early response (100 Hz; stimulus at frame 100 = 1.00 s)
BASELINE = slice(50, 100)   # 0.50-1.00 s, before the stimulus (the first frames of a trial carry an onset artifact)
VOX_UM = S.VOX_UM             # projection px (atlas grid)


def area_id(label):
    """Collapse layer-level IDs to their cortical area (parent of layers), e.g. SSp-bfd4 -> SSp-bfd."""
    p = PATH.get(int(label))
    if not p:
        return int(label)
    if 315 in p and len(p) > p.index(315) + 2:
        # isocortex path: ..., 315, <region group>, <area>, <layer>  -> stop at area (one above layer)
        nm = NAMES.get(p[-1], "")
        return p[-2] if any(ch.isdigit() for ch in nm[-3:]) else p[-1]
    return int(label)


def hotspot(brain):
    s = np.load(f"{C.DATA}/{brain}/wf_data/stim_trial_avg.npy")
    d = ndi.gaussian_filter(s[WIN].mean(0) - s[BASELINE].mean(0), 3)     # baseline-corrected stim response
    return d


def activity_clim():
    """Common colour range (dF/F) of every activity image: config.ACTIVITY_CLIM, or the lowest 2nd / highest 99.8th
    percentile of the stim response inside the window over all brains in config.HEMISPHERE that have data."""
    if C.ACTIVITY_CLIM is not None:
        return tuple(float(v) for v in C.ACTIVITY_CLIM)
    lo, hi = [], []
    for b in sorted(C.HEMISPHERE):
        if not os.path.exists(f"{C.DATA}/{b}/wf_data/stim_trial_avg.npy"):
            continue
        d = hotspot(b)
        v = d[enhance.window_mask(b, d.shape, display=True)]
        lo.append(np.percentile(v, 2))
        hi.append(np.percentile(v, 99.8))
    if not lo:
        raise SystemExit("no brain with stim_trial_avg.npy in config.HEMISPHERE: add the brain there, "
                         "or set config.ACTIVITY_CLIM")
    return float(min(lo)), float(max(hi))


def evaluate(brain, roll, pitch, A):
    proj, _ = R.moving_for_view(brain, roll, pitch)
    lab = proj["label"].astype(np.float32)   # ids fit in float32 exactly? use index map instead
    ids, inv = np.unique(proj["label"], return_inverse=True)
    idx = inv.reshape(proj["label"].shape).astype(np.float32)
    L = ids[R.warp(idx, np.array(A), interp=cv2.INTER_NEAREST).astype(int)]
    d = hotspot(brain)
    win = enhance.window_mask(brain, d.shape, display=True)      # response measured in the window only (edge artifacts)
    py, px = np.unravel_index(np.argmax(np.where(win, d, -np.inf)), d.shape)
    bfd = np.isin(L, BFD)
    top = win & (d >= np.percentile(d[win], 99))
    half = win & (d >= 0.5 * d[win].max())
    # Distance peak -> barrel field, measured in iDISCO voxels (um), via inverse transform
    Ai = cv2.invertAffineTransform(np.array(A, np.float32))
    pm = Ai[:, :2] @ np.array([px, py]) + Ai[:, 2]
    bfd_mov = np.isin(proj["label"], BFD)
    dist_px = ndi.distance_transform_edt(~bfd_mov)
    inside_d = ndi.distance_transform_edt(bfd_mov)
    yy, xx = int(round(pm[1])), int(round(pm[0]))
    ok = 0 <= yy < dist_px.shape[0] and 0 <= xx < dist_px.shape[1]
    dist_um = float(dist_px[yy, xx] * VOX_UM) if ok else float("nan")
    depth_um = float(inside_d[yy, xx] * VOX_UM) if ok else float("nan")
    # centroid offset hotspot(half-max) vs bfd, in moving frame
    hy, hx = np.nonzero(half)
    hm = (Ai[:, :2] @ np.vstack([hx, hy])).T + Ai[:, 2]
    by, bx = np.nonzero(bfd_mov)
    off = (hm.mean(0) - np.array([bx.mean(), by.mean()])) * VOX_UM
    peak_label = int(L[py, px])
    return dict(peak_xy=[int(px), int(py)], peak_region=NAMES.get(area_id(peak_label), str(peak_label)),
                peak_in_bfd=bool(bfd[py, px]), peak_dist_to_bfd_um=dist_um, peak_depth_inside_bfd_um=depth_um,
                top1pct_in_bfd=float(bfd[top].mean()), halfmax_in_bfd=float(bfd[half].mean()),
                halfmax_centroid_minus_bfd_centroid_um=[float(off[0]), float(off[1])], L=L)
