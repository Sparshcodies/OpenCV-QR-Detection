# QR Code Detection with OpenCV

## 1. Environment Setup & Running the Script

### Prerequisites

* Python 3.8+
* OpenCV (`opencv-contrib-python`)
* NumPy

### Setup

```bash
# Create a virtual environment
python -m venv venv
source venv/bin/activate   # On Linux/Mac
venv\Scripts\activate      # On Windows

# Install dependencies
pip install -r requirements.txt
```

### Running

```bash
python detect_qr.py --input_dir images --out_dir outputs
```

Optional:

* Use `--debug` to save intermediate processing steps into the `debug/` folder.

---

## 2. Pipeline & Key OpenCV Choices

The script implements a **robust multi-step QR detection pipeline** using OpenCV only:

1. **Aruco marker detection**

   * Uses `cv2.aruco.ArucoDetector` to detect markers 43, 44, 101, 102.
   * From their corners, computes the bounding box for the QR region.

2. **Perspective warping**

   * Applies `cv2.getPerspectiveTransform` and `cv2.warpPerspective` to normalize the QR region into a fixed square (default 300×300).

3. **Multi-stage QR decoding attempts** (using `cv2.QRCodeDetector`):

   * Direct grayscale decoding.
   * Normalization, CLAHE (contrast-limited adaptive histogram equalization), histogram equalization.
   * Sharpening + denoising (`cv2.fastNlMeansDenoising`, Gaussian blur, weighted sharpening).
   * Adaptive thresholding (Gaussian/Mean), Otsu thresholding, morphological filtering.
   * Gamma correction and upscaling.
   * Channel-wise thresholding for RGB channels.

4. **Fallback strategy**

   * If one decoding attempt fails, the pipeline continues trying progressively stronger transforms until successful.

This layered approach increases robustness to noise, lighting variations, and low-contrast cases.

---

## 3. Use of Aruco Markers (43, 44, 101, 102)

* Markers **43, 44, 101, 102** are assumed to form a bounding box around the QR code.
* The script:

  * Extracts their corner points.
  * Handles missing markers by estimating positions using vector relationships (so decoding still works if 1–2 markers are occluded).
  * Shifts the bounding box vertically to crop the QR region **above** the marker box (since in the provided dataset, QR codes sit on top, not inside).
* This enables precise localization and perspective correction before attempting QR decoding.

---

## 4. Handling Hard Cases

The pipeline was designed to cope with:

* **Low contrast** → Adaptive histogram equalization (CLAHE), gamma correction, thresholding.
* **Noise** → Non-local means denoising before sharpening.
* **Rotation & perspective** → Warping via Aruco markers.
* **Partial occlusion of markers** → Missing corners are reconstructed using geometric relations if at least 2 markers are visible.
* **Blurry or faint QR codes** → Multi-scale sharpening, threshold variants, and upscaling.

---

## 5. Limitations

* Requires at least **2 Aruco markers** (out of 43, 44, 101, 102) to estimate the bounding box; fails if fewer are visible.
* Extremely blurred or heavily damaged QR codes may not decode even after all processing attempts.
* The pipeline is tuned for the given dataset (QR above marker box) — it may need adjustment if QR placement differs.
* Performance may be slower on large batches since many decoding variants are attempted sequentially.

---

## 6. Output Format

For each input image, the script prints:

```bash
<filename>, detected=<True|False>, decoded_text="<text or empty>", bbox=[[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
```

It also saves an annotated result image to `outputs/<filename>_result.jpg` with:

* A green polygon around the detected QR region.
* The decoded text (if any) drawn near the QR code.
