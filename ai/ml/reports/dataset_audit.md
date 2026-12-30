# Go-24 Dataset Audit Report

**Dataset Audited:** `Go-24 dataset/` (placed at repository root; `ml/data/raw/` was empty/absent and `Go-24 dataset/` was specified as the active raw source)  
**Audit Date:** 2026-12-07  
**Contact Sheets Generated (git-ignored):** `ml/contact_sheets/` (`contact_sheet_broken_road.png`, `contact_sheet_garbage_dump.png`, `contact_sheet_pothole.png`, `contact_sheet_road_crack.png`, `contact_sheet_suspected_mislabels.png`)  
**Policy Note:** Zero files in `Go-24 dataset/` were modified, copied, deleted, relabeled, or uploaded to any external service.

---

## 1. Folder Layout, File Formats & Label Inventory

### Folder Structure
```text
Go-24 dataset/
├── train/
│   ├── broken road/     (156 images)
│   ├── garbage dump/    (160 images)
│   ├── pothole/         (156 images)
│   └── road crack/      (177 images)
└── validation/
    ├── broken road/     (39 images)
    ├── garbage dump/    (40 images)
    ├── pothole/         (39 images)
    └── road crack/      (45 images)
```

### Labels Available
- **Category folder labels only:** 4 classes (`broken road`, `garbage dump`, `pothole`, `road crack`).
- **Severity labels:** **None** (0 labels).
- **Bounding boxes / segmentation masks / object annotations:** **None** (0 `.txt`, `.xml`, `.json`, `.csv`, `.yaml`, or README files exist in `Go-24 dataset/`).
- **`other` (negative / unrelated) class:** **Absent (0 images)**.

### File Extensions vs. Actual Decoded Formats & Color Modes
- **Total files scanned:** `812` (`train`: `649`, `validation`: `163`, nominal 80/20 split).
- **Corrupt / unreadable files (`Image.open().load()`):** `0` (though 1 file is a `1×1` px blank dot — see Section 2).
- **Filename extensions:** `.jpg` (`744`), `.png` (`67`), `.jpeg` (`1`).
- **Actual container formats (`Pillow.Image.format`):** `JPEG` (`743`), `PNG` (`54`), **`WEBP` (`15`)** — 15 files carry `.jpg` or `.png` extensions while actually encoded as WebP streams (standard web-scraper behavior).
- **Color modes:** `RGB` (`777`), `RGBA` (`20`), `P` palette (`9`), `L` grayscale (`5`), `CMYK` (`1`). Backend/training preprocessing must normalize all inputs via `ImageOps.exif_transpose(...).convert("RGB")`.

---

## 2. Image Counts, Resolution & File Size Distribution

| Class | `train` | `validation` | Total | Share |
|---|---:|---:|---:|---:|
| `road crack` | 177 | 45 | 222 | 27.34% |
| `garbage dump` | 160 | 40 | 200 | 24.63% |
| `broken road` | 156 | 39 | 195 | 24.01% |
| `pothole` | 156 | 39 | 195 | 24.01% |
| **Total** | **649** | **163** | **812** | **100.0%** |

### Dimensions & File Sizes (across all 812 valid images)

| Metric | Min | P10 | P25 | Median | P75 | P90 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|
| Width (px) | 1 | 600 | 735.8 | 1200 | 1600 | 2000 | 6016 |
| Height (px) | 1 | 417 | 550.0 | 940 | 1157 | 1690 | 5568 |
| Min(width, height) (px) | 1 | 417 | 534.0 | 866.5 | 1120 | 1440 | 4000 |
| File size (KB) | 0.11 | 68.6 | 122.1 | 270.9 | 457.4 | 1145.9 | 33723.5 |

### EvidenceService Compatibility Warning (`< 400 px` shortest dimension)
- **`60` images (`7.39%`)** have `min(width, height) < 400 px`, which Go-24's live upload gate (`EvidenceService._process_image_cpu_bound`) rejects with `IMAGE_TOO_SMALL`.
- **1 empty/tracking pixel:** `Go-24 dataset/train/broken road/000068.png` is **`1 × 1` pixel** (`108` bytes).
- Other tiny images `< 250 px`: `train/pothole/000009.jpg` (`280×186`), `validation/pothole/000010.jpg` (`280×186`), `train/pothole/000021.jpg` (`300×200`), `train/pothole/000057.png` (`396×222`), `train/garbage dump/000052.jpg` (`500×197`), `validation/garbage dump/000062.jpg` (`500×197`), `validation/road crack/000096.jpg` (`400×225`).

---

## 3. Exact & Near-Duplicate Analysis (Train/Val Leakage)

Duplicates were measured across all 812 images using full-payload **SHA-256** and **64-bit perceptual hash (`imagehash.phash`)**.

### Summary Metrics
- **Exact SHA-256 duplicate groups (`size >= 2`):** **`43` groups** (`47` redundant copies total)
  - Within `train` only: `33` redundant copies
  - Across `train` ↔ `validation`: **`14` validation images** are byte-for-byte identical to images in `train`
  - **Exact cross-class label conflicts (`3` pairs):**
    - `train/broken road/000001.jpg` == `train/road crack/000029.jpg`
    - `train/broken road/000027.png` == `train/road crack/000078.png`
    - `train/road crack/000248.jpg` == `validation/broken road/000132.jpg` *(cross-split + cross-class!)*
- **Near-duplicates (`phash` Hamming distance):**
  - Pairs with Hamming `<= 4`: **`66`**
  - Pairs with Hamming `<= 6` (Go-24 production duplicate threshold): **`68`** pairs forming **`58` duplicate clusters**
  - Pairs with Hamming `<= 8`: **`70`**
  - Distinct validation images leaked via near-duplicate (non-identical SHA-256, `phash <= 6`): **`7` images**
  - **Near-duplicate cross-class label conflicts (`phash == 0`, different SHA-256):**
    - `train/broken road/000123.jpg` ↔ `train/road crack/000230.jpg` (`hamming = 0`)
    - `train/pothole/000044.jpg` ↔ `validation/broken road/000219.jpg` (`hamming = 0`, cross-split + cross-class!)
- **Total Validation Split Leakage (`train` ↔ `validation` exact OR `phash <= 6`):**
  - **`21 / 163` validation images (`12.88%`)** appear in `train` either identically or at Hamming distance `<= 6`.
  - Evaluating on the existing `validation/` folder therefore **overstates true accuracy** and violates independent validation hygiene. Before any training, we must deduplicate by `sha256` + `phash <= 6` clusters and re-split cleanly with `StratifiedGroupKFold`.

---

## 4. Provenance, Licensing & Capture Conditions

### Provenance & Licence Findings (**CRITICAL BLOCKER FOR COMMERCIAL/MUNICIPAL USE**)
- **No licence file or attribution metadata** accompanies `Go-24 dataset/`.
- **Filenames (`000001.jpg`–`000251.jpg`)** with parallel `.jpg`/`.png` stems match automated image-search scraper downloads (e.g., `icrawler` / web image search queries `"broken road"`, `"garbage dump"`, `"pothole"`, `"road crack"`).
- **Copyrighted stock agency & commercial IP hits:**
  - EXIF keyword scan across all 812 files found **`153` images tagged `Dreamstime.com`**, **`4` tagged `Science Photo Library`** (with location captions such as *"Photographed in Toronto, Canada"* and *"Photographed in England"*), **`1` `Alamy`**, **`1` `Shutterstock`**, and **`23` `Adobe Photoshop`** signatures.
  - Visual inspection of the `100`-image contact sheets reveals heavy watermarked stock imagery (`Alamy`, `Shutterstock`, `Dreamstime`, `iStock`) across all four folders, plus copyrighted book covers (*"The Forgotten Road"* by Richard Paul Evans), album covers (*"Bless the Broken Road"* / Vevo music video screenshot), and video game promotional art (*"Days Gone Broken Road"*, *"Broken Roads"*).
- **Licence Conclusion:** This dataset is **unsuitable for redistribution or unreviewed production model deployment** without replacing watermarked/copyrighted web scrapes with either user-captured original photos, permissively licensed open datasets (CC-BY / CC0 / Apache-2.0 / MIT), or officer-consented civic photos. It can still be audited and used strictly as an initial offline experiment subject to your decision.

### Geographic & Capture Conditions
- **EXIF presence:** Only **`256 / 812` (`31.5%`)** contain any EXIF metadata, **`45` (`5.5%`)** contain timestamps, and **`3` (`0.37%`)** contain GPS coordinates.
- **Camera hardware seen in EXIF:** Primarily older compact/DSLR cameras (`OLYMPUS C765UZ`, `SONY ILCE-6000`, `NIKON COOLPIX L110`, `Canon EOS 700D/550D/350D/70D`) and `1` `Apple iPhone SE (2nd generation)` — **not representative of modern Android/iOS citizen phone cameras in Mysuru** or WhatsApp-recompressed uploads.
- **Geography:** Visible scenes span North America and Europe (yellow double centerlines, US/UK road markings, winter snow around potholes in e.g. `train/pothole/000053.jpg`, `train/pothole/000058.jpg`, `train/pothole/000034.png`, landfills in England/Canada). Very few scenes resemble Karnataka/Mysuru urban roads, red-soil verges, concrete drains, or street-corner bin dumps.
- **Lighting & Sharpness (computed across all 812 images on 256×256 grayscale):**
  - Dark / night-like scenes (`mean luma < 70`): **`25` (`3.08%`)**
  - Dim / overcast (`70 <= luma < 110`): **`197` (`24.26%`)**
  - Daylight / bright (`luma >= 110`): **`590` (`72.66%`)**
  - Severe blur (`Laplacian variance < 100`): **`1` (`0.12%`)** — stock photos are artificially sharp compared to citizen hand-held captures.

---

## 5. PII Sample Audit (Faces & Vehicle Number Plates)

OpenCV's Haar cascade classifier is unavailable in this environment's stripped `cv2` build (`pii_haar_candidates_count: 0` cannot be trusted automatically), so **manual visual inspection was performed on all 4 `100`-image contact sheets (`400` images = `49.3%` of dataset)**:

- **`garbage dump` (`100` sampled):** Multiple recognizable **human faces** (including close-up/medium shots of children and waste workers, e.g., `train/garbage dump/000050.jpg`, `000053.jpg`, `000229.jpg`, `000005.jpg`, `000003.jpg`, `000063.jpg`, `validation/garbage dump/000142.jpg` — ~`7–10%` of sample) plus occasional garbage trucks/vehicles (`000024.jpg`, `validation/000191.jpg`, `validation/000073.jpg`).
- **`pothole` (`100` sampled):** Road-repair workers (`train/pothole/000070.png`), multi-panel street scenes with pedestrians (`train/pothole/000075.jpg`), and close vehicle rear/front bumper shots showing **visible licence plates** (e.g., `validation/pothole/000118.jpg`, `train/pothole/000060.jpg`, `validation/pothole/000027.jpg` — ~`3–5%` of sample).
- **`broken road` (`100` sampled):** Human faces in book/album/music-video/game artwork (`train/broken road/000114.jpg`, `000043.png`, album/music screenshots in mislabel sheet), plus vehicles on highways (`~3%`).
- **`road crack` (`100` sampled):** Mostly road-surface close-ups; occasional roadside vehicles (`validation/road crack/000153.jpg`, `validation/road crack/000188.jpg`, `~2%`).

> Contact sheets (`ml/contact_sheets/`) remain strictly git-ignored locally for your manual review.

---

## 6. Class Imbalance & Missing Negative (`other`) Class

- **Class balance across the 4 scraped folders:** Nearly uniform (`195`, `195`, `200`, `222` images).
- **After semantic mapping to Go-24 categories (`pothole`, `garbage`, `other`):**
  - If `pothole` + `broken road` + `road crack` map to Go-24 `pothole` (subject to cleaning out non-road noise), raw imbalance becomes **`612` road-damage candidates (`75.4%`) vs. `200` `garbage` (`24.6%`)**, **3.06 : 1**.
  - **`other` ("neither pothole nor garbage"):** **`0` images (`0.0%`)** — a model trained on this dataset alone **cannot learn to reject unrelated uploads** (selfies, food, documents, screenshots, clean roads, speed bumps, manholes, leaves, shadows, empty bins). Note: paradoxically, ~20+ mis-scraped non-road images currently polluting `broken road` (bikes, book covers, brick walls, park walkways, cartoons) are *actually* `other` if relocated rather than deleted!

---

## 7. Label Quality, Visual Findings & Suspected Mislabels

### Key Visual Findings from Contact Sheets
1. **`broken road` (`195` images) is heavily contaminated (~25–35% non-civic / non-photo content):**
   - `train/broken road/000068.png` is a `1×1` white pixel.
   - Bicycles (`validation/broken road/000031.jpg`, `train/broken road/000061.jpg`), purple brick wall (`train/broken road/000208.jpg`), clean park walkway (`train/broken road/000220.jpg`), road warning sign (`train/broken road/000190.jpg`).
   - Text quotes / book covers / album covers / music video stills / video game covers (`000019.jpg`, `000030.jpg`, `000041.jpg`, `000043.png`, `000070.jpg`, `000113.jpg`, `000114.jpg`, `000129.jpg`).
   - Cartoons, vector clipart, 3D renders, and AI-generated desert/cliff chasms (`000091.jpg`, `000110.jpg`, `000137.jpg`, `000151.jpg`, `000152.jpg`, `000175.jpg`, `000192.jpg`, `000203.jpg`, `000228.jpg`).
2. **`pothole` vs. `broken road` vs. `road crack` boundaries are inconsistent:**
   - Identical SHA-256 and pHash-0 images appear in *different* folders (e.g., `broken road/000001.jpg` == `road crack/000029.jpg`; `pothole/000044.jpg` ↔ `broken road/000219.jpg`).
   - Also contains diagrams/overlays (`pothole/000022.jpg` *"How to create a pothole"*, `pothole/000155.png` state silhouette overlay, `road crack/000064.jpg` infographic).
3. **`garbage dump` is skewed toward large industrial landfills:**
   - Over half depict bulldozers, dump trucks, and mountain-scale landfills rather than street-corner trash bags, overflowing municipal bins, or roadside waste typical of Mysuru wards; includes isolated cutout PNGs (`000008.png` camouflage figure, `000033.jpg` vector graphic, `000214.jpg`, `000226.jpg`, `000232.jpg`).

### Confident-Learning Baseline Disagreements (5-Fold Group-Stratified OOF)
An in-memory 5-fold `StratifiedGroupKFold` (grouped by `phash <= 6` cluster) lightweight visual feature + `LogisticRegression` baseline scored **`49.38%` OOF 4-way accuracy** (reflecting heavy overlap among `pothole`/`broken road`/`road crack` and high web-scrape noise) and flagged **`272` candidates** where `pred_label != given_label` with confidence margin `>= 0.35` and `pred_conf >= 0.55`.

Below are the highest-confidence **non-road / mislabeled** examples confirmed visually across `ml/contact_sheets/contact_sheet_suspected_mislabels.png` (nothing in `Go-24 dataset/` was deleted or modified):

| Dataset Path | Split | Folder Label | Model Pred | Pred Conf | Visual Issue / Note |
|---|---|---|---|---:|---|
| `Go-24 dataset/train/broken road/000068.png` | `train` | `broken road` | `pothole` | 100.0% | `1×1` px blank image |
| `Go-24 dataset/train/broken road/000208.jpg` | `train` | `broken road` | `road crack` | 99.9% | Red/purple brick wall texture (not a road) |
| `Go-24 dataset/train/broken road/000071.png` | `train` | `broken road` | `garbage dump` | 99.4% | Verify — top disagreements include singer/music & quote graphics |
| `Go-24 dataset/train/broken road/000072.jpg` | `train` | `broken road` | `garbage dump` | 99.5% | Non-civic / mismatched content (see contact sheet row 1) |
| `Go-24 dataset/validation/pothole/000125.jpg` | `validation` | `pothole` | `garbage dump` | 99.7% | Verify — wet/dark waterlogged patch |
| `Go-24 dataset/train/broken road/000226.jpg` | `train` | `broken road` | `garbage dump` | 98.3% | Heavy construction excavators in trench |
| `Go-24 dataset/train/broken road/000223.jpg` | `train` | `broken road` | `garbage dump` | 97.2% | Clean grass-grid paving blocks |
| `Go-24 dataset/train/broken road/000140.jpg` | `train` | `broken road` | `garbage dump` | 95.5% | Dirt/mud forest track |
| `Go-24 dataset/train/broken road/000133.jpg` | `train` | `broken road` | `garbage dump` | 88.5% | Aerial/car crash/unrelated graphic (per sheet inspection) |
| `Go-24 dataset/validation/broken road/000129.jpg` | `validation` | `broken road` | `garbage dump` | 88.4% | Sunrise text quote image (`"God blessed the broken road"`) |
| `Go-24 dataset/validation/broken road/000073.jpg` | `validation` | `broken road` | `garbage dump` | 90.1% | Unrelated / off-domain image |
| `Go-24 dataset/train/road crack/000248.jpg` | `train` | `road crack` | `pothole` | 98.2% | Exact duplicate of `validation/broken road/000132.jpg` (plant sprout in pavement) |
| `Go-24 dataset/validation/broken road/000132.jpg` | `validation` | `broken road` | `pothole` | 98.2% | Exact cross-split/cross-class duplicate of `road crack/000248.jpg` |
| `Go-24 dataset/train/broken road/000001.jpg` | `train` | `broken road` | `road crack` | 89.0% | Exact duplicate of `train/road crack/000029.jpg` |
| `Go-24 dataset/train/broken road/000044.jpg` | `train` | `broken road` | `pothole` | 88.4% | Severe multi-pothole asphalt surface |
| `Go-24 dataset/validation/broken road/000197.jpg` | `validation` | `broken road` | `pothole` | 93.3% | Check whether pothole or washout |
| `Go-24 dataset/train/pothole/000048.jpg` | `train` | `pothole` | `road crack` | 99.7% | Fine surface cracking vs. pothole |
| `Go-24 dataset/train/pothole/000053.jpg` | `train` | `pothole` | `road crack` | 99.7% | Snowy winter rural road (not Indian road) |
| `Go-24 dataset/validation/pothole/000056.jpg` | `validation` | `pothole` | `road crack` | 91.6% | Aerial road-patching crew |
| `Go-24 dataset/train/pothole/000106.jpg` | `train` | `pothole` | `road crack` | 91.9% | Dusk sunset waterlogged road reflection |

Additional visually identified non-road items from `contact_sheet_broken_road.png` / `pothole` / `road_crack` / `garbage_dump` that should be removed or moved to `other` upon your approval:
- **Cartoons/Quotes/Art/Bikes in `broken road`:** `000019.jpg`, `000030.jpg`, `000041.jpg` (val), `000043.png`, `000061.jpg`, `000068.png`, `000070.jpg`, `000091.jpg` (val), `000110.jpg`, `000113.jpg`, `000114.jpg`, `000137.jpg` (val), `000151.jpg`, `000152.jpg`, `000175.jpg`, `000190.jpg`, `000192.jpg`, `000203.jpg` (val), `000220.jpg`, `000228.jpg` (val), `000031.jpg` (val), `000118.jpg` (val).
- **Diagrams/Infographics:** `train/pothole/000022.jpg`, `train/pothole/000155.png`, `validation/road crack/000064.jpg`, `train/garbage dump/000008.png`, `train/garbage dump/000033.jpg`, `train/garbage dump/000049.png`, `train/garbage dump/000214.jpg`, `train/garbage dump/000226.jpg`, `train/garbage dump/000232.jpg`.

---

## 8. Gap Analysis: What Is Missing for Real Mysuru Citizen Photos

| Gap Area | Current State in `Go-24 dataset/` | Requirement for Production Mysuru Model |
|---|---|---|
| **`other` (Negative) Class** | **0 images** (except accidental noise in `broken road`) | Need diverse `other` set covering selfies, food, documents, screenshots, indoor rooms, clean Mysuru roads/streets, speed bumps, manholes, puddles, shadows, hairline cracks, dry leaves, empty bins, and construction material so unrelated uploads are rejected at `>= 95%`. |
| **Indian / Mysuru Visual Domain** | Heavily North American/European snowy/highway scenes + industrial landfills | Need local Indian urban road asphalt/concrete potholes, open/overflowing street garbage heaps & green/blue municipal bins, two-wheeler/auto street backgrounds, monsoon puddles, and red-soil road shoulders. |
| **Severity Labels** | **0 labels** | Severity classifier cannot be trained unless reliable Low/Medium/High labels exist (~150+ labeled images per severity level per class). Severity must stay `"pending"` for officers in Phase 1. |
| **Mobile Phone & WhatsApp Compression Domain** | Mostly DSLR/stock photos (`median 1200×940`), zero EXIF GPS matches | Citizens upload hand-held Android/iOS photos and gallery/WhatsApp-recompressed images; training must apply matching `<= 1600px` resize + JPEG quality `50–85` / WhatsApp recompression augmentations. |
| **Low-Light, Night & Motion Blur Coverage** | Only `25` dark images (`3.08%`), `1` blurry image (`0.12%`) | Need genuine night/streetlight, rain-glare, oblique angle, partial occlusion, and motion-blurred phone shots (and dedicated slice evaluation sets). |
| **Clean Deduplicated Train/Val/Test + Held-out Mysuru Check Set** | `12.88%` validation leakage + cross-class identical duplicates | Clean deduped splits grouped by `phash <= 6` + separate **real-world check set** of real citizen-style Mysuru phone photos kept untouched until final approval. |
| **Licensing & Attribution Clarity** | `153+` Dreamstime/Alamy/Shutterstock/Science Photo Library images with no open licence | Must confirm whether this scraped dataset is restricted to prototyping only while sourcing CC-BY/CC0 public datasets + original Mysuru phone captures for production weights. |
