# Widefield ↔ LSFM registration

Maps in vivo widefield imaging of mouse dorsal cortex onto a brain atlas, using the same animal's brain after
clearing and light-sheet imaging (iDISCO + LSFM). The surface blood vessels are visible in both modalities and serve as
landmarks. For every widefield pixel, the result gives an atlas area label and a position in a standard atlas space:
the Perens LSFM mouse atlas, which shares area IDs with the Allen CCF.

```
LSFM volume ──(brainreg)──► atlas registered to this brain
     │
     └─ surface vessels ──(this code: 3D view + 2D affine)──► widefield image
                                                                 │
             atlas labels per widefield pixel  ◄─────────────────┘
             widefield pixel → Perens atlas coordinates (mm)
```

Only vessels are used for the fit. A sensory response (here whisker stimulation) is used afterwards as a check: it
should fall in the matching area (here the barrel field, SSp-bfd).

## Installation

Python 3.9 and the packages in `requirements.txt`:

```bash
git clone https://github.com/LSENS-BMI-EPFL/widefield_lsfm_registration.git
cd widefield_lsfm_registration
conda create -n widefield_reg -c conda-forge python=3.9 pip -y
conda activate widefield_reg
pip install -r requirements.txt
```

The Perens LSFM atlas (`perens_lsfm_mouse_20um`) comes from [BrainGlobe](https://brainglobe.info)
(`brainglobe install -a perens_lsfm_mouse_20um`). Set `PERENS_ATLAS` to the installed folder
(`~/.brainglobe/perens_lsfm_mouse_20um_v<version>/`); the code reads its `annotation.tiff`, `structures.json` and
`metadata.json`. A folder with `annotation.npy` and `hemispheres.npy` (and the structures in `metadata.json`) also
works and loads faster.

## Configuration

All paths and settings are in `config.py`. Edit it before the first run:

| Setting | What |
|---|---|
| `DATA` | Input folder, one subfolder per brain (see Inputs) |
| `PERENS_ATLAS` | Perens atlas folder (above) |
| `CACHE` | Working cache, about 2 GB per brain (default: `cache/` next to the code) |
| `RESULTS`, `FIGURES` | Output folders (default: `results/`, `figures/` next to the code) |
| `HEMISPHERE` | Imaged hemisphere per brain (`"left"` / `"right"`, the animal's own side); `None` searches both |
| `PRIORS` | Expected imaging tilt of the camera relative to the brain (default 30° lateral / 0° AP, σ 5°) and its weight |
| `WF_PIXEL_UM` | Widefield pixel size at the sample (µm). Bounds the fitted scale together with `CLEARING_SCALE`; `None` bounds the size of a widefield pixel in the cleared brain to `WF_PIXEL_UM_CLEARED_UNCALIBRATED` (21.1–31.7 µm) |
| `LAYER` | Layer at which area borders are taken for the layer figures and the layer atlas-space maps: `"surface"`, `"l2/3"`, `"l4"`, `"l5"` (default) or `"l6"` |
| `ACTIVITY_CLIM` | Colour range (ΔF/F) shared by every activity image; `None` = one common range from the data of all brains |
| `ATLAS_VIEW_TILT` | Camera tilt (lateral, AP; deg) of the rotated atlas view; default = the imaging prior (30°, 0°) |
| `WINDOW_MODE` | `"auto"` (default): cranial-window masks detected from the data; `"manual"`: hand-drawn polygons `WINDOW` (fitting) and `WINDOW_DISPLAY` (display, atlas mapping) |
| `WINDOW_FIT_MARGIN_PX` | Auto mode: the fitting mask is the detected window shrunk by this margin |

`DATA`, `PERENS_ATLAS`, `CACHE` and `RESULTS` can also be set with the environment variables `WLR_DATA`, `WLR_ATLAS`,
`WLR_CACHE` and `WLR_RESULTS`. A new brain needs only an entry in `HEMISPHERE` (and polygons in manual mode). Set
`WF_PIXEL_UM` for your microscope: it bounds the fitted scale.

## Inputs (per brain, in `DATA/<brain>/`)

| File | Content |
|---|---|
| `registration/` | brainreg output for the LSFM vessel channel, run with `--save-original-orientation`: `downsampled.tiff`, `registered_atlas_original_orientation.tiff`, `registered_hemispheres.tiff`, `deformation_field_{0,1,2}.tiff`, `brainreg.json` |
| `<brain>_wf_image.tif` | Widefield reference image of the cranial window (vessels dark), in the same pixel frame as the functional data |
| `wf_data/{stim,no_stim}_trial_avg.npy` | Trial-averaged ΔF/F movies (frames × H × W, 100 Hz). Used for the window masks and the validation, not for the fit |

`atlas_ids.json` holds the atlas structure names, hierarchy paths, and the isocortex and SSp-bfd IDs.

## Running

```bash
./run_wf_registration.sh <brain>                         # e.g. ./run_wf_registration.sh brain1
PYTHON=/path/to/python ./run_wf_registration.sh <brain>  # with a specific interpreter
```

The view searches run 100–150 fits in parallel (one process per CPU core). A brain takes about 6 min on 112 cores.

| Step | Script | What it does |
|---|---|---|
| 1. Cache | `load_cache.py` | Loads the vessel channel (brainreg `downsampled.tiff`, kept on the atlas grid, 20 µm, not resampled) and the registered atlas; builds the brain mask and the normalized volume. Skipped if the cache exists. |
| 2. Start | `initialize.py` | Global search for a starting transform, from the data alone |
| 3. Brain axes | `brain_axes.py` | The brain's left–right, anterior–posterior and dorsal axes inside the scan |
| 4. Fit | `refine_local.py` | Fits a 2D affine for each view on a grid of anatomical tilts and picks the view |
| 5. Final outputs | `finalize.py` | Transform, atlas label per widefield pixel, sensory-response check |
| 6. Figure panels | `make_figure.py` | Figure panels (300 dpi PNG + PDF) and `overview.png` |
| 7. Layer borders | `layer_boundaries.py` | Area borders at the layer set by `LAYER` (or `--layer`) instead of the surface |
| 8. Standard space | `atlas_space.py` | Each widefield pixel → Perens atlas coordinates; data on the atlas dorsal view and on a rotated view (atlas turned to the camera tilt). Run for the surface and for `LAYER` |

`atlas_space.py` accepts several brains (`python atlas_space.py brain1 brain2 --layer l5`) and then also overlays all of
them on the standard views.

Supporting modules: `surface.py` (surface projection for any view), `enhance.py` (vessel maps and window masks),
`register.py` (score and affine helpers), `validate.py` (sensory-response check, common activity scale), `layers.py`
(layer selection and the layer projection along the camera rays).

## Outputs

| File | Content |
|---|---|
| `results/<brain>_transform.json` | Fitted view (volume angles and anatomical tilts), 2×3 affine (projection → widefield), vessel score, sensory-response check |
| `results/<brain>_atlas_labels_widefield.{npy,tif}` | Atlas structure ID (layer level) for every widefield pixel |
| `results/<brain>_widefield_to_perens_mm.npy` | (H, W, 3) Perens coordinates (mm, axes a/s/r) for every widefield pixel inside the figure outline (panel e), 50 µm below the surface; NaN outside. Maps any widefield frame into standard space. `_<L>`: the point where the pixel's camera ray reaches layer L |
| `results/<brain>_perens_{dorsal,rotated}[_<L>].npz` | Sensory response and vessel image resampled onto the atlas dorsal / rotated view, with the view geometry and the atlas labels (surface, or at layer L) |
| `results/<brain>_atlas_labels_widefield_<L>.npy` | Structure ID at layer L for every widefield pixel (0 = layer not found) |
| `results/<brain>/init.json` | Starting transform and every candidate of the global search |
| `results/<brain>/local.json` | Fit for every view of the grid |
| `results/<brain>/brain_axes.json` | Brain axes |
| `figures/<brain>/` | a1 LSFM dorsal projection, a2 surface layer, a3 LSFM vessel network, b1–b3 widefield raw / vesselness / vessel mask, c vessel overlay, d loss landscape, e atlas on widefield, f response with atlas (+ colorbar), g/h atlas on vessels / activity in a reference orientation; `stats.json` |
| `figures/<brain>_<L>/` | Panels e–h with the borders at layer L (same crop, outline and size as the surface panels), surface vs layer borders (e2), `<L>_depth_um.npy`, `stats.json` |
| `figures/atlas_space[_<L>]/` | Response and vessel maps on the Perens dorsal and rotated views, with surface borders (or the borders at layer L); response half-max contours of all brains; one colorbar |

Coordinates are in the Perens atlas, not the Allen CCF. The area IDs are shared with the CCF; comparing coordinates
with CCF data needs a Perens → CCF transform.

## Checking the result

Look at `figures/<brain>/overview.png` for every brain:

- **Window outline.** The automatic window detection should follow the cranial window. If it does not, draw the
  window by hand (`WINDOW_MODE = "manual"`, polygons in `config.py`).
- **Vessel overlay** (panel c). LSFM and widefield vessels should line up across the window.
- **Sensory response** (panel f). It should fall in the expected area (for whisker stimulation, SSp-bfd); `stats.json`
  reports the share of the response inside it.

## How it works

1. The LSFM brain's surface is projected as the camera would see it, for a given viewing angle, and the surface blood
   vessels are extracted (Frangi filter). The vessels of the widefield image are extracted the same way.
2. A global search over viewing angles, in-plane rotation, scale and position gives a starting alignment from the
   vessels alone.
3. For each view on a grid of camera tilts, a 2D affine is fitted between the two vessel maps (masked normalized
   cross-correlation, with a weak prior on the imaging angle); the best view is kept.
4. The atlas labels registered to the LSFM brain are carried through the fitted view and affine into the widefield
   image, and every widefield pixel is mapped into Perens atlas coordinates.

The details are in [docs/how_it_works.md](docs/how_it_works.md).

## Acknowledgements

This pipeline builds on an earlier one by Pol Bech, Clara Delandre, Paola Biocchi and Zhiyan Liao.
