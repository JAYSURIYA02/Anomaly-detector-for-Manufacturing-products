# Anomaly Detector for Manufacturing Products (MVTec AD — ConvAE)

Unsupervised image-level anomaly detection and pixel-level defect segmentation across all **15 categories** of the **MVTec Anomaly Detection (MVTec AD)** dataset using per-category **Convolutional Autoencoders (`ConvAE`)** trained exclusively on normal (`good`) images.

---

## Highlights

- **15 separate `ConvAE` models** trained only on normal samples (no defect labels during training) using an 80/20 train/validation split (`random_state=42`).
- **Image-level anomaly detection** evaluated across validation error percentiles (`90, 95, 97, 98, 99`).
- **Pixel-level anomaly localization & segmentation** for all 1,258 defective test images across 15 categories, with separate per-category thresholds calibrated on normal validation images (95th percentile).
- **Post-processing enhancement** via Gaussian anomaly map smoothing ($\sigma = 4$), improving mean Pixel ROC-AUC from **0.7033 → 0.7530**, mean IoU from **0.0772 → 0.0993 (+28.6%)**, and mean F1-score from **0.1382 → 0.1730 (+25.2%)** with zero retraining.
- **Complete deliverables** included: main notebook, experimental notebooks, evaluation CSVs, IEEE paper, final report, slide deck, and presentation script.

---

## Repository Structure

```text
.
├── MVTec_AD_All_Categories_ConvAE.ipynb        # Main end-to-end notebook (training, image-level & pixel-level eval)
├── MVTec_AD_All_Categories_ConvAE_backup.ipynb
├── MVTec_AD_All_Categories_ConvAE_before_removing_comments.ipynb
├── Conv_AE.ipynb                               # Earlier ConvAE experiments
├── Conv_AE256X256_3.ipynb
├── Conv_AE256x256_3_10k.ipynb
├── Conv_AE_validation.ipynb
├── linear_AE.ipynb                             # Baseline linear autoencoder
├── testdataset.py                              # Dataset inspection helper script
│
├── all_categories_pixel_evaluation_results.csv # Pixel-level metrics for all 15 categories (sigma=4, p=95)
├── mvtec_all_categories_pixel_results.csv      # Identical copy of all_categories_pixel_evaluation_results.csv
├── mvtec_all_categories_results.csv            # Image-level metrics for all 15 categories (p=99)
├── all_categories_threshold_comparison.csv     # Image-level threshold sweep (p=90, 95, 97, 98, 99)
├── bottle_pixel_segmentation_results.csv       # Per-image pixel segmentation results (bottle)
├── bottle_threshold_comparison.csv             # Threshold sweep (bottle)
│
├── MVTec_AD_ConvAE_Final_Report.pdf / .docx    # Final evaluation report
├── MVTec_AD_ConvAE_IEEE_Paper.pdf / .docx      # IEEE-format paper
├── MVTec_AD_ConvAE_IEEE_Paper_LaTeX.pdf        # LaTeX-compiled IEEE paper
├── MVTec_AD_ConvAE_Final_Evaluation.pptx       # Presentation slides
├── Presentation_Script_15min.docx              # 15-minute presentation script
└── papers/                                     # Reference MVTec AD papers
```

> **Note:** `Dataset/`, `models/*.pth`, root `*.pth` checkpoints, `mvtec_ad_evaluation/`, generated `*.png` files, and `*.zip` archives are excluded via `.gitignore`.
> `MVTec_AD_All_Categories_ConvAE.ipynb` is **81.87 MB** due to embedded visualizations.

---

## Methodology

### Model & Training (`ConvAE`)
- **Input:** `256 × 256` RGB images scaled to `[0, 1]`.
- **Architecture:** Symmetric convolutional encoder–decoder (`Conv2d` / `ConvTranspose2d` with `LeakyReLU(0.2)`) compressing inputs into a 128-channel bottleneck.
- **Data split:** 80% train / 20% validation from `train/good` (`random_state=42`, `shuffle=True`).
- **Augmentation (train only):** Random horizontal & vertical flips (`p=0.5`), rotation (`±10°`), affine translation (`0.1`) and scale (`0.9–1.1`).
- **Training setup:** MSE loss, Adam (`lr=0.0002`), gradient clipping (`max_norm=1.0`), `batch_size=16`, `20` epochs, `2000` sampled images per epoch.
- **Checkpoints:** Saved per category as `models/{category}_ConvAE.pth`.

### Image-Level Anomaly Detection
- Anomaly score per image is the mean pixel-wise MSE over `(C, H, W)`.
- Thresholds are calibrated solely from normal validation images using the `90th`, `95th`, `97th`, `98th`, and `99th` percentiles.

### Pixel-Level Anomaly Localization & Segmentation
Implemented in `evaluate_category_pixel_level(category, percentile=95, sigma=4, num_visualizations=2)` inside [MVTec_AD_All_Categories_ConvAE.ipynb](MVTec_AD_All_Categories_ConvAE.ipynb):
1. Loads the pre-trained checkpoint `models/{category}_ConvAE.pth` (no retraining).
2. Computes channel-averaged MSE anomaly maps on the held-out normal validation images (`train/good`), applies Gaussian smoothing (`scipy.ndimage.gaussian_filter`, `sigma=4`), and sets a per-category threshold at the **95th percentile**.
3. Runs inference on all defective test images, smooths each anomaly map with `sigma=4`, and resizes ground-truth masks with nearest-neighbor interpolation to `256 × 256`.
4. Computes **Pixel ROC-AUC**, **Precision**, **Recall**, **F1-score**, and **IoU**, and renders 5-panel visualizations (*Original Image, Ground-Truth Mask, Anomaly Map, Predicted Mask, Segmentation Overlay*).

---

## Results

### Pixel-Level Evaluation — All 15 Categories (`sigma=4`, `p=95`)

Source: [all_categories_pixel_evaluation_results.csv](all_categories_pixel_evaluation_results.csv)

| Category | Threshold | Pixel ROC-AUC | Precision | Recall | F1-score | IoU | Defect Images |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| bottle | 0.0241 | 0.6146 | 0.1950 | 0.1812 | 0.1878 | 0.1036 | 63 |
| cable | 0.0382 | 0.7619 | 0.2083 | 0.2558 | 0.2296 | 0.1297 | 92 |
| capsule | 0.0079 | 0.8237 | 0.0664 | 0.3600 | 0.1121 | 0.0594 | 109 |
| carpet | 0.0182 | 0.5378 | 0.0543 | 0.1480 | 0.0794 | 0.0414 | 89 |
| grid | 0.0478 | 0.5394 | 0.0044 | 0.0052 | 0.0048 | 0.0024 | 57 |
| hazelnut | 0.0036 | 0.9652 | 0.3154 | 0.8455 | 0.4594 | 0.2982 | 70 |
| leather | 0.0011 | 0.9753 | 0.0167 | 0.9977 | 0.0328 | 0.0167 | 92 |
| metal_nut | 0.0206 | 0.8131 | 0.4023 | 0.1460 | 0.2143 | 0.1200 | 93 |
| pill | 0.0050 | 0.8368 | 0.2526 | 0.4194 | 0.3153 | 0.1872 | 141 |
| screw | 0.0125 | 0.9346 | 0.0344 | 0.5390 | 0.0648 | 0.0335 | 119 |
| tile | 0.0244 | 0.4594 | 0.2456 | 0.1311 | 0.1709 | 0.0935 | 84 |
| toothbrush | 0.0171 | 0.8954 | 0.1375 | 0.3495 | 0.1974 | 0.1095 | 30 |
| transistor | 0.0199 | 0.6376 | 0.2786 | 0.1871 | 0.2239 | 0.1260 | 40 |
| wood | 0.0057 | 0.7397 | 0.1656 | 0.4354 | 0.2399 | 0.1363 | 60 |
| zipper | 0.0115 | 0.7611 | 0.0442 | 0.1094 | 0.0629 | 0.0325 | 119 |
| **Mean** | — | **0.7530** | **0.1614** | **0.3407** | **0.1730** | **0.0993** | **Total: 1,258** |

### Effect of Gaussian Smoothing on Mean Pixel-Level Metrics (`p=95`)

| Setting | Pixel ROC-AUC | Precision | Recall | F1-score | IoU |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Raw MSE (`sigma=0`) | 0.7033 | 0.1346 | 0.2446 | 0.1382 | 0.0772 |
| Smoothed MSE (`sigma=4`) | **0.7530** | **0.1614** | **0.3407** | **0.1730** | **0.0993** |

### Image-Level Mean Metrics Across Threshold Percentiles

Source: [all_categories_threshold_comparison.csv](all_categories_threshold_comparison.csv) (Mean Image ROC-AUC across all 15 categories: **0.6649**)

| Percentile | Mean Accuracy | Mean Precision | Mean Recall | Mean F1 | Mean ROC-AUC |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 90 | 0.4331 | 0.8044 | 0.2804 | 0.3643 | 0.6649 |
| 95 | 0.4117 | 0.7859 | 0.2313 | 0.3076 | 0.6649 |
| 97 | 0.3931 | 0.7353 | 0.1975 | 0.2670 | 0.6649 |
| 98 | 0.3826 | 0.6043 | 0.1817 | 0.2448 | 0.6649 |
| 99 | 0.3751 | 0.5820 | 0.1709 | 0.2291 | 0.6649 |

Per-category image-level counts and confusion matrices (`p=99`, 2,900 train / 729 validation / 1,725 test images total) are recorded in [mvtec_all_categories_results.csv](mvtec_all_categories_results.csv).

---

## Getting Started

### 1. Environment
Python 3.10+ with PyTorch (CUDA recommended) and the following packages:
```bash
pip install torch torchvision numpy pandas pillow scikit-learn scipy matplotlib
```

### 2. Dataset
Download the [MVTec AD dataset](https://www.mvtec.com/company/research/datasets/mvtec-ad) and extract it under `Dataset/` so each category follows:
```text
Dataset/<category>/
├── train/good/*.png
├── test/good/*.png
├── test/<defect_type>/*.png
└── ground_truth/<defect_type>/*_mask.png
```
Verify dataset layout:
```bash
python testdataset.py
```

### 3. Run the Notebook
Open [MVTec_AD_All_Categories_ConvAE.ipynb](MVTec_AD_All_Categories_ConvAE.ipynb) in Jupyter / VS Code:
- Run cells for data loading, `ConvAE` definition, and training (if generating `models/{category}_ConvAE.pth` from scratch).
- If pre-trained checkpoints already exist in `models/`, run the setup cells plus the image-level threshold evaluation and pixel-level evaluation cells (`evaluate_category_pixel_level`).

---

## References

- Bergmann, P., Fauser, M., Sattlegger, D., & Steger, C. (2019). *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection.* CVPR 2019. ([papers/mvtec_ad.pdf](papers/mvtec_ad.pdf))
- Bergmann, P., Batzner, K., Fauser, M., Sattlegger, D., & Steger, C. (2021). *The MVTec Anomaly Detection Dataset: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection.* IJCV. ([papers/s11263-020-01400-4.pdf](papers/s11263-020-01400-4.pdf))
