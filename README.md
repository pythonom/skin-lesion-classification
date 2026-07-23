# SkinScan AI Pro — Dermoscopic Skin Lesion Classification

A deep learning system that classifies dermoscopic skin lesion images into 7 diagnostic categories using a CNN baseline and MobileNetV2 transfer learning, with class-imbalance-aware training and Grad-CAM explainability. Includes an interactive Streamlit app for real-time predictions.

> ⚠️ **Medical Disclaimer:** This project is for educational and research purposes only. It is not an FDA-approved diagnostic device and must not be used as a substitute for professional medical advice.

## Overview

Manual dermoscopic diagnosis is time-consuming and subject to inter-observer variability even among trained dermatologists. This project builds and rigorously compares three models on the [HAM10000 dataset](https://doi.org/10.1038/sdata.2018.161) (10,015 dermoscopic images, 7 classes), specifically addressing two problems often overlooked in introductory CNN projects:

- **Severe class imbalance** — the most common class (melanocytic nevi) has 58x more images than the rarest (dermatofibroma).
- **Lack of interpretability** — predictions are explained visually using Grad-CAM, not just returned as a label.

## Results

| Model | Test Accuracy | Macro F1 | Melanoma Recall |
|---|---|---|---|
| Baseline CNN (from scratch) | 61% | 0.43 | 0.46 |
| MobileNetV2 (frozen feature extraction) | 67% | 0.48 | **0.51** |
| MobileNetV2 (fine-tuned) | 70% | 0.48 | 0.40 |

**Key finding:** the highest-accuracy model (fine-tuned) is *not* the best model for this task — it has the lowest melanoma recall of the three, meaning it misses more real melanoma cases despite a higher overall score. The frozen feature-extraction model offers the better trade-off for a clinically sensitive use case, since a missed melanoma is far costlier than a false alarm. Model selection here is based on melanoma recall rather than accuracy alone.

Grad-CAM analysis further identified two distinct failure modes: predictions distracted by non-lesion artifacts (e.g. hair), and predictions with correctly-localized attention that were still wrong due to genuine visual similarity between melanoma and nevus.

## Project Structure

```
.
├── app.py                              # Streamlit inference app
├── mobilenet_feature_extract.keras     # Trained model (frozen MobileNetV2, best melanoma recall)
├── requirements.txt
├── notebooks/
│   └── Bootcamp_project.ipynb          # Full training & evaluation pipeline
└── samples/                            # Example dermoscopic images for demo mode
    ├── sample_mole.jpg
    ├── sample_keratosis.jpg
    └── sample_melanoma.jpg
```

## Running the App Locally

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
pip install -r requirements.txt
streamlit run app.py
```

The app loads the pretrained model shipped in this repo — no training required to try it out. Use the sidebar to upload your own dermoscopic image or load one of the bundled demo samples.

## Methodology

1. **Preprocessing** — resize to 224×224, model-specific normalization, augmentation (rotation/flip/zoom), stratified train/val/test split.
2. **Baseline CNN** — trained from scratch (Conv + BatchNorm + MaxPool blocks, dense head with dropout).
3. **Transfer Learning** — MobileNetV2 pretrained on ImageNet, evaluated both frozen and fine-tuned (top layers unfrozen at a reduced learning rate).
4. **Imbalance handling** — class-weighted categorical cross-entropy loss.
5. **Evaluation** — accuracy, per-class precision/recall/F1, confusion matrices, with melanoma recall as the primary model-selection metric.
6. **Explainability** — Grad-CAM heatmaps generated from the final convolutional layer.

Full experimental detail, including a documented training-instability failure and fix, is in [`notebooks/Bootcamp_project.ipynb`](notebooks/Bootcamp_project.ipynb).

## Dataset & Attribution

This project uses the **HAM10000** dataset, licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The dataset itself is not redistributed in this repository (see Kaggle link below); only 3 example images are included for app demo purposes.

> Tschandl, P., Rosendahl, C. & Kittler, H. The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. *Sci. Data* 5, 180161 (2018). https://doi.org/10.1038/sdata.2018.161

Dataset source: [Kaggle — Skin Cancer MNIST: HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000)

## Tech Stack

Python · TensorFlow / Keras · scikit-learn · Streamlit · Plotly · MobileNetV2 (ImageNet pretrained)

## License

Code in this repository is released under the MIT License (see `LICENSE`). This does not extend to the HAM10000 dataset, which retains its own CC BY-NC 4.0 license.
