# Facial Emotion Detection

A modular facial emotion recognition system built with TensorFlow/Keras and OpenCV, trained around the FER-2013 benchmark and designed for real-time webcam inference.

> **Important:** This project predicts visual expression patterns from faces. It does not reliably determine a person's internal emotional state, intent, or mental health.

## Streamlit demo

Install the web dependencies and run the app from the repository root.

```bash
python -m pip install -r web/requirements.txt
python -m streamlit run web/streamlit_app.py
```

For Community Cloud, select `main` and `web/streamlit_app.py`. Choose **Try sample**, **Open photo**, or **Start camera**. Camera access requires HTTPS or localhost. Photos and video frames stay in the browser.

The browser uses BlazeFace and preserves the aspect ratio of the frame. It searches a closer view if the first pass fails. The green box shows which face is being classified. The camera preview runs independently of the prediction loop.

The web classifier combines the project's original 48×48 CNN (10%) with pretrained [mini-XCEPTION](https://github.com/oarriaga/face_classification) (90%). It averages mini-XCEPTION scores from a 64×64 crop and its mirror. The mixture was chosen on FER-2013 PublicTest using log loss. Both models follow the same seven-label order. The desktop training and evaluation scripts below use a separate CNN architecture.

### Expression benchmark

Measured on the 3,589 already-cropped FER-2013 PrivateTest images, using a 45% threshold in both versions.

| Web classifier | Top-1 accuracy | Predictions marked uncertain | Accuracy among accepted predictions |
| --- | ---: | ---: | ---: |
| Original CNN | 43.5% | 54.5% | 59.4% |
| Combined models | 67.2% | 20.5% | 74.8% |

Top-1 accuracy counts the highest-scoring label on every image before thresholding. These results exclude face detection, camera quality and temporal smoothing. The external checkpoint's training data may overlap FER-2013. Real-world performance can differ.

Run `node --test tests/vision.test.js` with Node.js 20+ to check crop coordinates, model loading and tensor cleanup.

## Desktop pipeline

- Regularized CNN with global average pooling
- Label smoothing for noisy FER-2013 labels
- Class-balanced training for uneven emotion frequencies
- Stronger image augmentation
- Lighting normalization during live detection
- Temporal probability smoothing to reduce flicker
- Explicit `Uncertain` output for low-confidence predictions
- Evaluation with accuracy, macro F1, weighted F1 and balanced accuracy
- Normalized confusion matrix generation
- Modular detector → preprocessing → inference → smoothing pipeline

## Architecture

```text
Webcam
  ↓
Face detection
  ↓
Grayscale + lighting normalization
  ↓
48 × 48 preprocessing
  ↓
CNN emotion classifier
  ↓
Emotion probabilities
  ↓
Confidence threshold
  ↓
Temporal smoothing
  ↓
Stable emotion / Uncertain
```

## Project structure

```text
facial-emotion-detection/
├── data/
│   └── .gitkeep                  # FER-2013 CSV is not committed
├── models/
│   └── .gitkeep                  # trained weights are not committed
├── outputs/
│   └── .gitkeep                  # generated evaluation artifacts
├── src/
│   ├── config.py                 # paths and shared configuration
│   ├── evaluate.py               # test-set metrics and confusion matrix
│   ├── face_detector.py          # face detection
│   ├── inference.py              # model loading and prediction
│   ├── live_detection.py         # webcam application
│   ├── model.py                  # CNN architecture
│   ├── smoothing.py              # temporal prediction smoothing
│   ├── train.py                  # training pipeline
│   └── utils.py                  # dataset and preprocessing helpers
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Place the FER-2013 CSV at:

```text
data/fer2013.csv
```

The dataset is intentionally excluded from Git.

## Train

Full training:

```bash
python src/train.py
```

Quick smoke test:

```bash
python src/train.py --sample_size 2000 --epochs 2
```

The best checkpoint is written to `models/emotion_model.keras`.

### Training improvements

The training pipeline uses class-balanced weights, label smoothing, early stopping, learning-rate reduction, and stronger geometric augmentation. These choices are intended to improve robustness rather than simply maximize training accuracy.

## Evaluate

```bash
python src/evaluate.py
```

Evaluation uses FER-2013's `PrivateTest` split and reports:

- accuracy
- macro F1
- weighted F1
- balanced accuracy
- per-emotion precision, recall and F1
- normalized confusion matrix

The confusion matrix is saved to:

```text
outputs/confusion_matrix_normalized.png
```

## Live webcam detection

```bash
python src/live_detection.py
```

Optional controls:

```bash
python src/live_detection.py --min_confidence 0.50 --smoothing_window 7
```

Press **Q** to quit.

The live pipeline uses a lightweight Haar cascade detector, histogram equalization, confidence filtering and temporal probability smoothing. Haar detection remains the main practical limitation for difficult poses, occlusion and poor lighting.

## Model limitations

FER-2013 contains noisy, crowd-sourced expression labels and seven broad expression categories. Real-world performance can vary substantially with lighting, camera quality, face angle, occlusion, demographics and dataset shift.

A future accuracy-focused version should benchmark a modern face detector, face alignment, stronger CNN/transfer-learning backbones and calibration on a held-out validation set.

## Reproducibility

The FER-2013 dataset, training checkpoints and optimizer state are excluded from Git. The web demo includes inference weights in `web/component`. The original Sequential Keras 2 checkpoint can be exported with `python tools/export_web.py models/emotion_model.h5`.

The additional [mini-XCEPTION checkpoint](https://github.com/oarriaga/face_classification/blob/master/trained_models/emotion_models/fer2013_mini_XCEPTION.102-0.66.hdf5) was converted to TensorFlow.js format with its float32 weights preserved. Its [MIT license](web/component/mini/LICENSE) is included. TensorFlow.js and its WebAssembly backend (4.22.0), BlazeFace (0.1.0) and the [BlazeFace model](https://www.kaggle.com/models/tensorflow/blazeface/tfJs/default/1) are bundled under [Apache 2.0](web/component/vendor/LICENSE). The [sample portrait](https://flic.kr/p/r9qvLn) is from NASA via scikit-image.

## License

MIT License. See `LICENSE`.

The MIT license applies to the code in this repository. FER-2013 is a separate dataset with its own terms.
