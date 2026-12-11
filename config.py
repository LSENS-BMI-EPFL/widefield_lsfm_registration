"""Paths and per-brain settings. Edit this file before the first run; nothing else holds a path.

Inputs per brain (under DATA/<brain>/):
  registration/            brainreg output for the LSFM vessel channel (downsampled.tiff,
                           registered_atlas_original_orientation.tiff, deformation_field_{0,1,2}.tiff, brainreg.json)
  <brain>_wf_image.tif     widefield reference image of the cranial window (vessels dark)
  wf_data/{stim,no_stim}_trial_avg.npy   trial-averaged dF/F movies (frames x H x W), validation only
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))

DATA = os.environ.get("WLR_DATA", "/path/to/data")                          # one folder per brain (see above)
PERENS_ATLAS = os.environ.get("WLR_ATLAS", "/path/to/perens_lsfm_mouse_20um")  # BrainGlobe atlas folder as installed (see atlas_space.load_atlas)
CACHE = os.environ.get("WLR_CACHE", os.path.join(HERE, "cache"))             # ~2 GB per brain
RESULTS = os.environ.get("WLR_RESULTS", os.path.join(HERE, "results"))
FIGURES = os.path.join(HERE, "figures")

# Window masks. "auto": detected from the widefield image and trial averages (enhance.auto_window); the fitting mask is
# the detected window shrunk by WINDOW_FIT_MARGIN_PX. "manual": the hand-drawn polygons below.
WINDOW_MODE = "auto"
WINDOW_FIT_MARGIN_PX = 3
# Manual mode only: hand-drawn polygons (x, y) on the widefield image, one entry per brain.
# WINDOW: the cranial window without bone, cement and window edges (used for fitting).
# WINDOW_DISPLAY: the full visible window (display and atlas mapping); falls back to WINDOW if missing.
# Example: WINDOW = {"brain1": [(30, 72), (80, 56), (150, 50), (205, 60), (238, 82), (266, 118), ...]}
WINDOW = {}
WINDOW_DISPLAY = {}
# Imaging priors (same rig for every brain). Command-line flags of initialize.py / refine_local.py override them.
PRIORS = dict(
    lat=30.0, ap=0.0,             # expected anatomical tilt of the camera (deg): lateral (window side toward camera), AP
    sigma_lat=5.0, sigma_ap=5.0,  # each view pays weight * (deviation / sigma)^2
    weight=0.01,                  # NCC units, so a 1-sigma deviation costs 0.01 NCC
)
# Imaged hemisphere ("left" / "right", the animal's own side; None = search both). Read against brainreg's
# registered_hemispheres.tiff, so the orientation given to brainreg must be correct (not mirrored).
# One entry per brain; the common activity colour range (ACTIVITY_CLIM = None) is taken over these brains.
# Example: HEMISPHERE = {"brain1": "left", "brain2": "right"}
HEMISPHERE = {}
# Widefield pixel size at the sample (um): camera pixel x binning / magnification. None = not calibrated, then the
# fitted scale is bounded by WF_PIXEL_UM_CLEARED_UNCALIBRATED. The LSFM side is the atlas grid (20 um, see surface.py).
WF_PIXEL_UM = None
# Linear size of the cleared brain relative to in vivo; with WF_PIXEL_UM it sets the scale bound (initialize.py).
CLEARING_SCALE = (0.75, 1.05)
# Uncalibrated: the size of one widefield pixel in the cleared brain (um), as a range.
WF_PIXEL_UM_CLEARED_UNCALIBRATED = (21.1, 31.7)

# Cortical layer at which area borders are taken (layer_boundaries.py, atlas_space.py): "surface", "l2/3", "l4", "l5"
# or "l6". For a deeper layer, each widefield pixel takes the area where its camera ray first reaches that layer
# (areas without the layer, e.g. no L4 in motor cortex, take the next deeper layer). Override: --layer.
LAYER = "l5"

# Colour scale of every activity image (widefield panels f/h, atlas-space maps; all brains): (lo, hi) in dF/F
# (fraction), colormap inferno. None = one common range from the data of all brains in HEMISPHERE
# (lowest 2nd / highest 99.8th percentile inside the window).
ACTIVITY_CLIM = None

# Rotated atlas view (atlas_space.py): the atlas seen at the expected camera tilt instead of straight from above, so
# lateral cortex is not foreshortened. (lateral tilt toward the imaged hemisphere, AP tilt; deg)
ATLAS_VIEW_TILT = (PRIORS["lat"], PRIORS["ap"])

