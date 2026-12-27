# Open CV Datasets: Paddy (Rice), Cotton & Aerial/UAV (CropEcho Expansion)

Scope: Open, downloadable, labeled computer-vision datasets to expand CropEcho beyond its current Wheat-only `disease_resnet50.pth` model. Prioritizes **Indian and South Asian field-captured imagery** over pure lab/white-background shots. Counts, URLs, and licenses marked **Unverified** require checking the live repository page before downloading.

> **Important correction on PlantVillage:** Canonical PlantVillage (54,303 images, 14 crops, 38 classes) contains **neither Rice nor Cotton**—do not plan pipelines around "PlantVillage Cotton/Rice." Community "PlantVillage-extended" forks mix third-party data with inconsistent licenses.

---

## 1. Paddy (Rice) Diseases & Pests

### 1.1 Paddy Doctor (Full & Kaggle Subset) — *Tamil Nadu, India*
- **Source URL:** https://paddydoc.github.io/ | Kaggle: https://www.kaggle.com/c/paddy-disease-classification/ (also archived on IEEE DataPort)
- **Images:** **16,225** labeled RGB images (full dataset; extended pest releases cited >21k, **Unverified**); Kaggle competition subset has **10,407** training images. Includes smartphone metadata (variety, age) and paired IR on select captures.
- **Classes (13 full / 10 Kaggle):** Bacterial Leaf Blight, Bacterial Leaf Streak, Bacterial Panicle Blight, Black Stem Borer, Blast, Brown Spot, Downy Mildew, Hispa, Leaf Roller, Tungro, White Stem Borer, Yellow Stem Borer, Normal.
- **Background:** **Field** (real paddy fields near Tirunelveli, Tamil Nadu, captured on CAT S62 Pro).
- **License:** Kaggle release lists **CC0: Public Domain**; IEEE DataPort/paper release permits open academic/non-commercial use — **verify commercial terms** on IEEE DataPort before production shipping.
- **Suitability:** **ResNet-50 (High)** — image-level class labels, ideal drop-in for CropEcho's current architecture. **YOLO (Low)** — no native bounding boxes.

### 1.2 RiceLeafDiseaseBD (Mendeley Data) — *Bangladesh*
- **Source URL:** https://data.mendeley.com/datasets/86s4jzj2m4/3 (`10.17632/86s4jzj2m4.3`)
- **Images:** **9,769** RGB smartphone images (`1024×1024`).
- **Classes (6):** Healthy, Blast, Brown Spot, Leaf Smut, Rice Tungro, Sheath Blight (on BRRI dhan28 & BRRI dhan29 cultivars).
- **Background:** **Field** (Gazipur, Bangladesh; natural field conditions).
- **License:** **CC BY 4.0** (attribution required).
- **Suitability:** **YOLO (High)** — expert-validated YOLO bounding boxes included. **ResNet-50 (High)** — crop-by-box or whole-image fine-tuning works cleanly.

### 1.3 Rice Leaf Disease Image Samples — Sethy et al. (Mendeley Data)
- **Source URL:** https://data.mendeley.com/datasets/fwcj7stb8r/1 (`10.17632/fwcj7stb8r.1`)
- **Images:** **5,932** images.
- **Classes (4):** Bacterial Blight, Blast, Brown Spot, Tungro.
- **Background:** Mixed/field-acquired (**verify** exact lab-vs-field ratio in download; paper is *Comput. Electron. Agric.* 2020, 175:105527).
- **License:** **CC BY 4.0**.
- **Suitability:** **ResNet-50 (High)** — clean folder classification. **YOLO (Low)** — no bounding boxes.

### 1.4 Dhan-Shomadhan (Mendeley Data) — *Bangladesh*
- **Source URL:** https://data.mendeley.com/datasets/znsxdctwtt/1 (`10.17632/znsxdctwtt.1`)
- **Images:** **1,106** images.
- **Classes (5):** Brown Spot, Leaf Scald, Rice Blast, Rice Tungro, Sheath Blight.
- **Background:** **Dual** — both **field background** and **white background** captures per condition (filter to field folder for production).
- **License:** **CC BY 4.0**.
- **Suitability:** **ResNet-50 (Medium)** — small, good for Sheath Blight/Leaf Scald augmentation or external hold-out testing. **YOLO (Low)** — no boxes.

### 1.5 IP102 — Rice Pest Subset (CVPR 2019)
- **Source URL:** https://github.com/xpwu95/IP102
- **Images:** **8,417** images in the Rice super-class (out of 75,000+ total; ~18,976–18,981 total images across all 102 classes have bounding boxes — **exact rice-only bbox count Unverified**).
- **Classes (14 rice pest sub-classes):** Rice leaf roller, Rice leaf caterpillar, Paddy stem maggot, Asiatic rice borer, Yellow rice borer, Rice gall midge, Rice stemfly, Brown plant hopper, White backed plant hopper, Small brown plant hopper, Rice water weevil, Rice leafhopper, Grain spreader thrips, Rice shell pest.
- **Background:** **Field / web-scraped natural scenes** (varying scale, complex foliage, heavy long-tail imbalance).
- **License:** **Restricted / Academic & non-commercial** (images belong to original web owners; annotations by CVPR 2019 authors — **flag before commercial use**).
- **Suitability:** **YOLO (High on bbox subset)** for insect localization. **ResNet-50 (Medium)** — noisy web labels & long-tail classes require careful curation.

### 1.6 Other Notable Rice Sources (Cautions)
- **Kaggle Mirrors (`minhhuy2810` / `shayanriyaz`):**
  - https://www.kaggle.com/datasets/minhhuy2810/rice-diseases-image-dataset (~3,216 images, 4 classes: Brown Spot, Healthy, Hispa, Leaf Blast; **MIT**).
  - https://www.kaggle.com/datasets/shayanriyaz/riceleafs (~3,355 images, same 4 classes; **CC0**).
  - *Warning:* High probability of cross-dataset overlap between these two 4-class sets — **do not** use one for train and the other for val.
- **UCI Rice Leaf Diseases (Prajapati et al. 2017):** Only **120** images (3 classes: BLB, Brown Spot, Leaf Smut; **white background**, formal open-license tag **Unverified/unclear**). Too small for deep training; skip except as a sanity check.

---

## 2. Cotton Diseases & Pests

### 2.1 SAR-CLD-2024 (Mendeley Data) — *South Asia (Gazipur, Bangladesh)*
- **Source URL:** https://doi.org/10.17632/b3jy2p6k8w
- **Images:** **2,137 original** `.jpg` images + **7,000 augmented** variants (use **originals only** for splitting).
- **Classes (7 core named; metadata cites 7–8 depending on version — verify folder list):** Bacterial Blight, Curl Virus (CLCuV), Herbicide Growth Damage, Leaf Hopper / Jassids (*Amrasca devastans*), Leaf Reddening, Leaf Variegation, Healthy Leaves.
- **Background:** **Field** (National Cotton Research Institute surveys, Oct 2023–Jan 2024).
- **License:** **CC BY 4.0**.
- **Suitability:** **ResNet-50 (High)** — covers Indian-relevant CLCuV, jassids, bacterial blight, and reddening stress. **YOLO (Low)** — classification folders only.

### 2.2 Cotton Leaf Image Dataset — Ripon et al. (2025, Mendeley Data)
- **Source URL:** https://data.mendeley.com/datasets/t9hgvk2h9p/1 (`10.17632/t9hgvk2h9p.1`) (also mirrored on Kaggle under **Apache 2.0** — verify mirror vs. Mendeley license).
- **Images:** **~1,373 original** high-resolution images + **~4,963+ augmented** images (split on originals only).
- **Classes (5):** Healthy Leaf, Bacterial Blight, Alternaria Leaf Spot, Fusarium Wilt, Verticillium Wilt.
- **Background:** **Field** (multi-device capture, Sher-e-Bangla Agricultural University, Bangladesh).
- **License:** **Apache 2.0** (on Kaggle mirror; **verify exact Mendeley license header** before redistribution).
- **Suitability:** **ResNet-50 (High)** — strong fungal/wilt complement to SAR-CLD-2024. **YOLO (Low)** — classification only.

### 2.3 Cotton Leaf Disease Dataset — Serosh Karim / Noon et al. (Kaggle)
- **Source URL:** Search `seroshkarim/cotton-leaf-disease-dataset` on Kaggle (**exact slug URL Unverified** from search snippet).
- **Images:** **~1,710** images.
- **Classes (4):** Bacterial Blight, Curl Virus (CLCuV), Fusarium Wilt, Healthy.
- **Background:** **Mixed field + web-scraped** ("real-world conditions and from the internet").
- **License:** **Unknown / Unspecified** on Kaggle — **flag; do not ship commercially without clearance.**
- **Suitability:** **ResNet-50 (Medium)** — good CLCuV coverage for experiments, weaker provenance than SAR-CLD-2024. **YOLO (Low)**.

### 2.4 Cotton Plant Disease — Dhamodharan R (Kaggle)
- **Source URL:** https://www.kaggle.com/datasets/dhamur/cotton-plant-disease
- **Images:** Several thousand raw images (~4 GB archive; **exact total count Unverified** — no pre-built train/test split).
- **Classes (6):** Aphids, Army worm, Bacterial Blight, Powdery Mildew, Target Spot, Healthy.
- **Background:** **Mixed/field** (**verify** exact lab-vs-web mix upon download).
- **License:** **Database: Open Database (ODbL-style) / Contents: © Original Authors** — **ambiguous commercial rights; flag.**
- **Suitability:** **ResNet-50 (Medium)** — useful pest-damage breadth (aphids, armyworm, powdery mildew). **YOLO (Low)** — no boxes.

### 2.5 Cotton Disease Dataset — Janmejay Bhoi (Kaggle)
- **Source URL:** https://www.kaggle.com/datasets/janmejaybhoi/cotton-disease-dataset
- **Images:** **~2,300+** images (train/test folders).
- **Classes (4 coarse):** Diseased Cotton Leaf, Diseased Cotton Plant, Fresh Cotton Leaf, Fresh Cotton Plant.
- **Background:** **Field / real-world**.
- **License:** **CC0: Public Domain**.
- **Suitability:** **ResNet-50 (Low–Medium)** — useful only for binary healthy-vs-diseased screening (no specific disease/pest diagnosis). **YOLO (Low)**.

### 2.6 CoSEV & Boll/Pest Dataset Gaps
- **CoSEV (Mendeley Data, Pakistan):** Severity-staged CLCuV + co-occurrence dataset (**496 original**, 1,186 augmented; 5 classes / 7 categories; **CC BY 4.0**; **exact Mendeley URL/DOI Unverified**). Too small alone, great as a hard **out-of-distribution validation set** for Indian Punjab/Haryana CLCuV.
- **Pink Bollworm / Boll Rot Gap:** High-value **Indian field imagery datasets** for Pink Bollworm and Boll Rot are sparse in open repositories. Note: Mendeley `10.17632/2xp6xvct2x.1` (Fand et al.) is **tabular yield-loss survey data, NOT images**. Standard **IP102** does **not** include a dedicated Cotton super-class (its 8 super-classes are Rice, Corn, Wheat, Beet, Alfalfa, Vitis, Citrus, Mango).
- **Roboflow Universe (detection fallback):** Community YOLOv8/v5 exports for cotton pests (`bollworm`, `boll rot`, `bacterial blight`) exist at https://universe.roboflow.com/ — mostly **CC BY 4.0**, **verify per-project** source lineage and duplicate/augmentation leakage before use.

---

## 3. Drone / Aerial Disease, Panicle & Weed Datasets

| Dataset | Source / DOI | Images & Spec | Classes | License | ResNet-50 vs. YOLO |
|---|---|---|---|---|---|
| **CoFly-WeedDB** (Cotton UAV) | https://doi.org/10.5281/zenodo.6697342 | **201 annotated** (366 total) RGB, `1280×720`, DJI Phantom 4 Pro @ 5m, Greece | 4 (Background, Johnson grass, Purslane, Field bindweed) | **CC BY 4.0** | **Segmentation / YOLO-seg (High)**; ResNet-50 (Low) |
| **UAV Paddy Rice Panicle** | https://doi.org/10.5281/zenodo.4444741 | **400** RGB, `4096×2160`, DJI Mavic Pro; >50k polygon annotations | 1 (Rice panicle: heading/flowering/ripening) | **CC BY 4.0** | **YOLO-seg / Instance Seg (High)** for yield/phenology, not disease |
| **UAVWeedSegmentation** (Grimm Lab, Sorghum UAV) | https://github.com/grimmlab/UAVWeedSegmentation (Mendeley `10.17632/4hh45vkp38`) | Motion-blurred UAV RGB (**exact image count Unverified**) | 3 (Background, Sorghum crop, Weed) | Code: **MIT**; Data: **CC BY 4.0** (verify Mendeley header) | **Segmentation (High)** — useful robustness test for wind/blur in UAV feeds |

*(Note: **CottonWeedDet12** — https://doi.org/10.5281/zenodo.7535814, 5,648 RGB, 9,370 boxes, 12 US weed classes, **CC BY 4.0** — is **handheld/ground-level**, not UAV, but strong for YOLO weed detection if ground-level weeding is added later.)*

---

## 4. Top Recommendations & Critical Engineering Warnings

### Top Recommendation per Crop
- **Paddy / Rice:** Start with **Paddy Doctor (16,225 field images, Tamil Nadu, India)** to train CropEcho's next `ResNet-50` classifier directly on Indian field conditions, then add **RiceLeafDiseaseBD (9,769 YOLO-annotated images, CC BY 4.0)** as the primary benchmark/training set when moving to **YOLO** lesion detection and Sheath Blight/Leaf Smut coverage. Add **IP102 Rice subset** only for pest-insect detection (non-commercial research unless cleared).
- **Cotton:** Merge the **original (non-augmented)** splits of **SAR-CLD-2024 (2,137 field images, CC BY 4.0)** + **Ripon et al. 2025 (~1,373 field images, Apache 2.0)** for a South Asian **ResNet-50** classifier covering CLCuV, jassids, bacterial blight, reddening, Alternaria, and wilts. Do **not** claim Pink Bollworm or Boll Rot accuracy until you curate/license custom Indian boll imagery (or verify a Roboflow Universe dataset manually).
- **Aerial / UAV:** Open UAV **crop-disease** datasets for Indian paddy/cotton remain scarce; use **CoFly-WeedDB** and **UAV Paddy Rice Panicle** (both **CC BY 4.0**) for segmentation/pipeline validation only—not for leaf-disease classification claims.

### 4-Bullet Validation Warnings (Read Before Training)
1. **Severe Class Imbalance:** Paddy Doctor, IP102 (long-tailed), and SAR-CLD-2024 have heavily skewed class counts. Report **macro-F1 and per-class recall** (not top-1 accuracy alone), and use class-weighted loss / focal loss or stratified sampling.
2. **Duplicate & Pre-Augmented Data Leakage:** Several Mendeley/Kaggle uploads ship **pre-augmented images** (e.g., SAR-CLD-2024's 7,000, Ripon's 4,963) or cross-mirrored folders (`minhhuy2810` vs. `shayanriyaz`, Roboflow auto-augmented exports). Always **discard pre-augmented copies**, deduplicate with perceptual hashing (`imagehash`/pHash), and split by **raw image / field session** *before* augmenting.
3. **Shortcut Learning on Backgrounds:** White-background or single-device captures (UCI, Dhan-Shomadhan white folder, mixed web scrapes) let ResNet-50 memorize lighting/soil/camera signatures instead of lesions, causing sharp accuracy drops in the wild.
4. **Indian Field Validation Required Before Accuracy Claims:** Bangladesh/Pakistan datasets share many agro-climatic traits, but Indian cotton/paddy cultivars (Bt cotton hybrids, regional paddy lines), lighting, and symptom co-occurrences differ. Hold out a **geographically separate Indian field test set** (e.g., state agricultural university/KVK-verified photos) before publishing any CropEcho accuracy metric to farmers.
