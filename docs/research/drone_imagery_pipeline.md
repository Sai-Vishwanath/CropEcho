# Drone & Aerial Imagery Pipeline — Engineering Brief

> Scope: Realistic aerial-imagery support for **CropEcho** (Windows, Flask 3.0, SQLite, PyTorch `disease_resnet50.pth` & `grain_yolov5_best.pt`, private `instance/uploads/user_<id>/`).
> Current caps in [`app.py`](file:///d:/CROP%20PROJECT/app.py#L45-L53): `MAX_CONTENT_LENGTH = 10 MB`, `Image.MAX_IMAGE_PIXELS = 25_000_000`, extensions `.png/.jpg/.jpeg/.webp`. Installed CV deps: `numpy`, `pillow`, `opencv-python`, `matplotlib`, `scipy`, `torch`, `ultralytics`.

---

## 1. RGB Consumer Drones vs. Multispectral Drones

| Tier | Typical Hardware | Bands Available | Practical Indices | What It Measures |
|---|---|---|---|---|
| **RGB Consumer** | Standard 12–20 MP UAV camera (JPEG/PNG/DNG) | Broadband R, G, B | **ExG**, **VARI**, **GLI** | Green cover fraction, soil/residue separation, visible yellowing/chlorosis. **Cannot** detect pre-visual stress reliably. |
| **Multispectral** | **DJI Mavic 3M** (G `560±16 nm`, R `650±16 nm`, RE `730±16 nm`, NIR `860±26 nm`, no Blue); **MicaSense RedEdge-MX/P** (B `475 nm`, G `560 nm`, R `668 nm`, RE `717 nm`, NIR `842 nm`) | Narrowband + DLS sunlight sensor | **NDVI**, **NDRE** (+ GNDVI) | Chlorophyll density, canopy vigor, mid/late-season N/water stress. Requires radiometric calibration for cross-flight comparison. |

### Formulas & Primary Citations

- **ExG (Excess Green)** — Woebbecke et al. (1995), *Trans. ASAE*:
  `ExG = 2g - r - b` (using chromatic coordinates $r, g, b$ summing to 1; unnormalized: `2G - R - B`).
- **VARI (Visible Atmospherically Resistant Index)** — Gitelson et al. (2002), *Remote Sens. Environ.*:
  `VARI = (G - R) / (G + R - B)` — guard denominator with epsilon (`abs(denom) < 1e-6` → NaN/mask) to prevent blow-up on dark shadows/blue pixels.
- **GLI (Green Leaf Index)** — Louhaichi et al. (2001), *Geocarto Int.*:
  `GLI = (2G - R - B) / (2G + R + B)` — bounded to `[-1, 1]`, useful for canopy vs. bare soil masking.
- **NDVI** — Rouse et al. (1974), *NASA SP-351*:
  `NDVI = (NIR - Red) / (NIR + Red)` — saturates in dense closed canopies.
- **NDRE** — Barnes et al. (2000), *Proc. 5th Int. Conf. Precision Agriculture*:
  `NDRE = (NIR - RE) / (NIR + RE)` — penetrates denser canopies better for chlorophyll/disease stress.

**Takeaway for CropEcho:** RGB indices (ExG/VARI/GLI) are **zero-hardware-barrier** proxies, not calibrated NDVI. Label UI outputs clearly as *"RGB Vegetation / Greenness Stress Index (non-NIR)"*. Note that DJI Mavic 3M lacks a Blue band, so RGB-only VARI/ExG/GLI must run on its 20 MP RGB camera, not its multispectral bands.

---

## 2. Large Aerial Images, GeoTIFF Handling & Patch Tiling

High-res orthomosaics or 20 MP+ stills easily exceed the current `25 MP` Pillow cap and blow RAM if decoded eagerly into `np.ndarray`.

- **Windowed reads (`rasterio`)**: Read fixed chunks via `rasterio.windows.Window(col_off, row_off, width, height)` instead of loading the entire GeoTIFF. Note GDAL still fetches intersecting storage blocks (e.g., 512×512).
- **Overviews & decimated previews**: Inspect `src.overviews(1)`; generate pyramids (`dst.build_overviews([2,4,8,16], Resampling.average)`) when authoring GeoTIFFs, and fetch thumbnails with `src.read(out_shape=(bands, H//k, W//k))` so GDAL reads precomputed overviews instead of full-resolution pixels.
- **Windows install caveat**: `rasterio` is **not** currently in `requirements.txt` and bundles `libgdal`. Standard `pip install rasterio` ships binary wheels, though optional format drivers are omitted and Python 3.14 wheel timing should be verified; `conda-forge` is the official fallback when wheels lag or clash with system DLLs. Keep `rasterio` an **optional** dependency behind an import check if V1 targets JPEG/PNG first.
- **Overlapping patch tiling (detection/classification)**: Do **not** resize a full drone frame to 640×640 — small lesions vanish into sub-pixel noise. Slice into overlapping tiles (e.g., **512×512** or **640×640**, **20% overlap**) at native ground sampling distance (GSD), run inference per tile, project boxes back to global coordinates, and merge border duplicates with **NMS / NMM** (e.g., [obss/sahi](https://github.com/obss/sahi) `get_sliced_prediction`).
- **Heatmap overlay in Leaflet**:
  - **Georeferenced GeoTIFF** → reproject bounding box to WGS84 (`EPSG:4326`), serve a downsampled transparent RGBA PNG, and mount via `L.imageOverlay(url, [[south, west], [north, east]], {opacity: 0.65})` on default `L.CRS.EPSG3857`.
  - **Non-georeferenced drone JPEG/PNG** → use `L.map('map', {crs: L.CRS.Simple})` with pixel bounds `[[0, 0], [height, width]]` and `L.imageOverlay`.
  - For orthomosaics too large for a single PNG overlay, serve XYZ raster tiles via `L.tileLayer` (out of scope for V1).

---

## 3. Open-Source Photogrammetry (Raw Flight Uploads)

If users ever upload **raw overlapping drone flights** (hundreds of stills) to stitch an orthomosaic, **OpenDroneMap (ODM) / WebODM** exposes a REST wrapper (**NodeODM**):

- Multi-step API: `POST /task/new/init` (accepts `name`, JSON-encoded `options` array, optional `set-uuid`/`token`), upload images, commit, poll progress, fetch orthomosaic output.
- **Hardware scaling** (ODM/WebODM docs — CPU/RAM-bound, SSD required, GPU optional):
  - ~100 images → **8 GB RAM** (minimum; 20 GB+ free disk)
  - ~250 images → **16 GB RAM**
  - ~500 images → **32 GB RAM**
  - ~1,500+ images → **64–128 GB+ RAM** (or `--split` / ClusterODM)

**Rule:** Never run photogrammetry inside Flask's request thread or same host process as CropEcho. Treat ODM as an **external async microservice** (NodeODM / Docker container) invoked from a background worker queue. Defer entirely past V1.

---

## 4. Domain Gap Warning: Why `disease_resnet50.pth` Will Fail on Drone Photos

CropEcho's [`predict_disease.py`](file:///d:/CROP%20PROJECT/inference/predict_disease.py#L10-L15) runs a ResNet-50 classifier resized to **`224×224`** across 15 close-up wheat classes (`yellow_rust`, `septoria`, `aphid`, etc.).

- **Close-up vs. top-down gap:** Leaf-level classifiers (like PlantVillage-style datasets) assume a centered single leaf, uniform background, and large lesion-to-frame ratio. Drone imagery contains soil, weeds, shadows, canopy overlap, glare, and tiny lesions across wide FoV.
- **Failure mode:** Running `disease_resnet50.pth` on a whole aerial image (or naive high-altitude crop) yields confident false positives on soil/shadows rather than usable disease diagnosis.
- **What works instead (post-V1 ML roadmap):**
  1. **Patch-level canopy classifier** trained on labeled field-captured UAV tiles (`healthy / chlorotic / lodged / bare soil`).
  2. **Object detection (YOLO + SAHI slicing)** fine-tuned on annotated aerial/in-field datasets (recalculated anchors for small objects; avoid PlantVillage-only training).
  3. **Semantic segmentation (U-Net / DeepLab / SegFormer)** for canopy cover, weed pressure, or disease-patch area percentage.

**Policy:** Do **not** auto-route drone uploads into `disease_resnet50.pth` or `grain_yolov5_best.pt` in V1.

---

## 5. Minimal V1 MVP Design Inside CropEcho

Goal: Support **single RGB aerial JPEG/PNG** (and optionally **small single-band/RGB GeoTIFF** once `rasterio` wheel is confirmed) → **ExG / VARI stress heatmap + tile preview** processed asynchronously, with **zero photogrammetry** and **no false leaf-disease claims**.

### Pipeline Flow

1. **Upload endpoint** (`POST /aerial/upload`, `@login_required`):
   - Enforce dedicated caps (separate from leaf route): **≤ 20 MB** file size (configurable), **≤ 32 MP** decoded pixels for JPEG/PNG (`PIL` decompression-bomb guard), GeoTIFF band/size cap (`count in (3, 4)`, `dtype in (uint8, uint16)`).
   - Magic-byte header + format validation matching [`_save_validated_image`](file:///d:/CROP%20PROJECT/app.py#L84-L111); store UUID-named input & outputs strictly inside `instance/uploads/user_<id>/aerial_<job_id>/` (served only via auth-checked route verifying ownership).
   - Return `202 Accepted` with `job_id` immediately.
2. **DB model (`AerialJob`)**: `id`, `user_id`, `status` (`queued|processing|done|failed`), `index_type` (`ExG|VARI|GLI`), `width`, `height`, `bbox_wgs84` (nullable JSON), `veg_cover_pct`, `stress_pct`, `created_at`, `error_msg`.
3. **Async worker** (V1: single bounded `ThreadPoolExecutor(max_workers=1)` or subprocess worker — **not** Flask request thread; avoid spawning unbounded threads on Windows):
   - **RGB path (no new native deps):** Open via `PIL`/`cv2` (for JPEG/PNG) or `rasterio` windowed read (for optional GeoTIFF); downcast to `float32` on a working copy capped at e.g. `2048 px` max edge for the preview heatmap.
   - Compute `ExG`, `VARI`, or `GLI` on masked pixels (safe zero-denominator guard); compute simple vegetation-cover & low-vigor-zone percentages (flagged as heuristic thresholds, e.g., Otsu or configurable quantile).
   - Render downsampled RGBA PNG heatmap (`RdYlGn` / amber-red colormap via `matplotlib`, transparent on masked/nodata pixels).
   - Generate up to `N` (e.g., 4–9) **512×512** hotspot tile crops (lowest-index vegetation tiles) for farmer ground-scouting ("walk here first") — **not** passed to `disease_resnet50.pth`.
   - Update `AerialJob` status atomically and unlink temp scratch files on failure.
4. **UI view** (`GET /aerial/<job_id>` polling `GET /api/aerial/<job_id>/status`):
   - Display original preview + toggleable **Leaflet `L.imageOverlay`** heatmap (`L.CRS.Simple` for JPEG/PNG, `EPSG:3857` if GeoTIFF has CRS bounds).
   - Show hotspot scouting tile thumbnails + explicit banner: *"RGB greenness indicator only — verify hotspots with a close-up leaf photo in Disease Check."*
5. **Security & cleanup**: Preserve `X-Content-Type-Options: nosniff`, per-user path authorization, no shell-outs with user filenames, and cap retained aerial artifacts (e.g., prune oldest jobs or enforce per-user quota).

---

## Primary Sources

- Woebbecke et al. (1995), *Color Indices for Weed Identification Under Various Soil, Residue, and Lighting Conditions*, Trans. ASAE 38(1):259–269.
- Gitelson et al. (2002), *Novel Algorithms for Remote Estimation of Vegetation Fraction*, Remote Sens. Environ. 80(1):76–87.
- Louhaichi et al. (2001), *Spatially Located Platform and Aerial Photography for Documentation of Grazing Impacts on Wheat*, Geocarto Int. 16(1):65–70.
- Rouse et al. (1974), *Monitoring Vegetation Systems in the Great Plains with ERTS*, NASA SP-351, pp. 309–317.
- Barnes et al. (2000), *Coincident Detection of Crop Water Stress, Nitrogen Status and Canopy Density Using Ground Based Multispectral Data*, Proc. 5th Int. Conf. Precision Agriculture.
- DJI Mavic 3 Multispectral Specs: <https://www.dji.com/mavic-3-m/specs> · MicaSense RedEdge docs: <https://support.micasense.com/>
- Rasterio Docs (Windowed Reading, Overviews, Installation): <https://rasterio.readthedocs.io/en/stable/topics/windowed-rw.html> · <https://rasterio.readthedocs.io/en/stable/topics/overviews.html> · <https://rasterio.readthedocs.io/en/stable/installation.html>
- SAHI (Slicing Aided Hyper Inference): <https://github.com/obss/sahi>
- OpenDroneMap / WebODM Requirements & NodeODM API: <https://docs.opendronemap.org/installation/> · <https://github.com/OpenDroneMap/NodeODM/blob/master/docs/index.adoc>
- Leaflet Reference (`L.imageOverlay`, `L.CRS.Simple`, `L.tileLayer`): <https://leafletjs.com/reference.html>
