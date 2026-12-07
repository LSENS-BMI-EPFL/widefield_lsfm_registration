# How the widefield ↔ LSFM registration works

## Surface projection (`surface.py`)

- **Mask and normalization.** The brain mask comes from the smoothed volume, thresholded halfway between the median
  intensity inside and outside the registered atlas, then cleaned morphologically. Intensities are divided by the local
  tissue level (Gaussian, σ = 152 µm).
- **Grid.** The volume stays on brainreg's atlas grid (20 µm for the Perens atlas), the same grid as the registered
  atlas. All lengths of the projection and the vessel maps are set in µm.
- **Projection.** For a given view, the first surface along each ray is found and smoothed. The image is the mean
  intensity 13–76 µm below it; surface vessels fade below ~100 µm.
- **Labels.** Each pixel takes the shallowest atlas label 50–300 µm below the surface.

Views are given as lateral and AP tilt relative to the brain's own axes:
- **ML:** mean left→right vector between centroids of bilateral atlas structures.
- **AP:** principal axis, pointing to the olfactory bulb.
- **DV:** their cross product.

## Window masks (`enhance.auto_window`)

1. **Cortex signal.** Each pixel's trial-averaged ΔF/F is correlated with the cortex's shared time course (first the
   image centre, then the best-correlated 10% of pixels). Cortex under the window shares it; bone, cement and the
   window rim do not. Cortex = correlation > 0.3.
2. **Cut lines.** Wide dark valleys of the widefield image (black top-hat, 31 px; narrow vessels removed by opening)
   mark the sagittal sinus and the window rim. A watershed on the valley depth splits the cortex along them; the part
   holding the best-correlated pixels is the window.
3. **Outline.** Notches cut by large vessels are closed (disk, 16 px) and the outline is smoothed along its length
   (Gaussian, σ 8 px).
4. **Masks.** Shrunk by 3 px, the region is the fitting mask. Its convex outline (hull, smoothed) is the window used
   for atlas mapping.

## Vessel maps (`enhance.py`)

**LSFM:**
1. **Mask.** Isocortex surface only, without steep edges or fissures.
2. **Artifacts.** Log image, flat-fielded. Debris blobs, bubbles and holes are set to the neutral tissue level.
3. **Vesselness.** Frangi filter, vessel widths 25–100 µm.
4. **Network.** Hysteresis threshold (0.06 / 0.2). Small pieces and pieces running along the mask edge are removed.

**Widefield.** Log image, flat-fielded inside the fitting mask, then Frangi-filtered (σ 2–4 px). Only long, large pial
vessels are kept: the top 12% of the response, in segments at least 25 px long.

## Starting transform (`initialize.py`)

The fit is local, so it needs a start. The start comes from the vessels alone, without manual alignment or another
brain.

1. **Views.** The imaged hemisphere × lateral tilt 15–45° × AP tilt −15…+15°, in 5° steps.
2. **Coarse search.** For each view, every in-plane rotation (full circle, 6° steps) × overall scale (bounded, below).
   The translation comes from masked template matching, 5 peaks each.
3. **Refinement.** The 4 best distinct placements of each view are refined (Powell, 2D affine) on the same objective as
   the fit.

The scale bound is needed: the camera magnification is fixed, so the bound only allows for tissue shrinkage and
calibration error. Without it, the fit can inflate the LSFM map until a few large vessels of the opposite hemisphere
line up.

## Fit (`refine_local.py`)

The transform from projection to widefield is a 2D affine.

**Objective:**
- Masked normalized cross-correlation (NCC) of the vessel maps inside the fitting mask.
- Transforms where the LSFM cortex covers less than 85% of the window are penalized.
- Scale anisotropy and shear are softly limited to 0.15.
- **Imaging-angle prior.** 0.01 × [((lat − 30°)/5°)² + (AP/5°)²], so a 5° deviation costs 0.01 NCC.

**Search** over a grid of views (lateral tilt 24–36°, AP tilt −20…+20°, 2° steps):
1. **Start.** The starting transform is carried to every view in 3D.
2. **First pass.** Local search: ±8° rotation, scale ±8%, translation ±25 px; then Powell refinement, coarse to fine.
3. **Second pass.** Every view is re-fitted from the best first-pass solution, keeping the better result.
4. **Choice.** The view with the best objective averaged over its 3 × 3 grid neighbourhood is chosen, so a single
   lucky fit does not decide it.

## Atlas mapping (`finalize.py`, `atlas_space.py`)

**Widefield labels.** The projected labels are warped into the widefield image (nearest neighbour). For display, they
are collapsed to cortical areas with a 7 × 7 mode filter.

**Layer borders (`layers.py`, `layer_boundaries.py`).** For a deeper layer, each pixel follows its camera ray from the
surface and takes the area of the first isocortex voxel at that layer or deeper, in the imaged hemisphere (at the
medial edge, tilted rays would otherwise cross the fissure into the other hemisphere). Areas
without the layer (no L4 in motor or frontal cortex) thus give the area of their next deeper layer; `stats.json`
reports the share of such pixels (`from_deeper_layer_frac`). Pixels whose ray never meets the layer take the nearest label.

**Standard space.** The region inside the outline of the widefield figures (panel e: the imaged hemisphere's cortex,
also where it extends beyond the window) is mapped, not only the window:
each pixel goes to an LSFM point (inverse affine + view), 50 µm below the surface or, for a layer, the point where its
camera ray reaches that layer in the imaged hemisphere; then through the brainreg deformation fields into Perens
coordinates. The data are shown on two views of the atlas: the dorsal view, and a rotated view in which the atlas brain
is turned by the imaging-angle prior (`ATLAS_VIEW_TILT`, 30° lateral, the head tilt of the widefield imaging), so the
map looks like the widefield image. Atlas borders are taken at the same layer along each view ray, and the brain's
outline is drawn. The window is used for the checks and the half-max contours (the image edges carry artifacts).

**Figures.** The outline in the widefield figures is the imaged hemisphere's cortex (isocortex labels of the
projection, cut at the midline with brainreg's hemisphere labels), mapped into the widefield image. It can extend
beyond the window. Area borders are smooth vector lines (1.1 pt): each area's mask is smoothed (Gaussian, 1.5 px) and
its contour traced, so a shared border is drawn once. Every activity image (panels f and h, atlas space, every brain
and layer) uses one colour scale and the atlas-space scheme: inferno, grey area borders, SSp-bfd in green.
