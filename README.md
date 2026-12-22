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

The web classifier combines a 48×48 custom CNN (10%) with pretrained [mini-XCEPTION](https://github.com/oarriaga/face_classification) (90%). It averages mini-XCEPTION scores from a 64×64 crop and its mirror. The original mixture was chosen on FER-2013 PublicTest using log loss. Both models follow the same seven-label order. The bundled custom checkpoint is the older Sequential CNN; training now produces a regularized Functional CNN. Use the export command below to replace the web custom checkpoint after training. The pretrained model and its 90% weight stay unchanged.

### Historical expression benchmark

Previously reported results for the bundled checkpoints, not a new or independently reproduced measurement. Measured on the 3,589 already-cropped FER-2013 PrivateTest images, using a 45% threshold in both versions.

| Web classifier | Top-1 accuracy | Predictions marked uncertain | Accuracy among accepted predictions |
| --- | ---: | ---: | ---: |
| Original CNN | 43.5% | 54.5% | 59.4% |
| Combined models | 67.2% | 20.5% | 74.8% |

Top-1 accuracy counts the highest-scoring label on every image before thresholding. These results exclude face detection, camera quality and temporal smoothing. The external checkpoint's training data may overlap FER-2013; its exact training split has not been verified. The test numbers are not evidence of fully independent generalization. Real-world performance can differ. The threshold is a score cutoff, not a calibrated probability of correctness.

To reproduce measurements for the currently installed web checkpoints, put the FER-2013 CSV in `data/fer2013.csv` and run (Node.js 20+):

```bash
node tools/benchmark_web.js data/fer2013.csv PublicTest 0.45
node tools/benchmark_web.js data/fer2013.csv PrivateTest 0.45
```

The script uses the same TensorFlow.js model files, preprocessing functions, flip averaging and 10/90 mixture as the web classifier. It reports the custom model, mini-XCEPTION and ensemble separately, including accuracy, macro F1, log loss, uncertainty rate, accepted-prediction accuracy and a confusion matrix. It also records SHA-256 fingerprints of the dataset and model files. It uses the already-cropped 48×48 images directly; camera detection, crop quality and live smoothing are not included. Exact values may differ from the historical measurement because its full procedure was not recorded.

Use PublicTest to compare confidence thresholds or model choices, select them before looking at PrivateTest, and then run PrivateTest once for the fixed configuration. A separate independently sourced test set would be needed to rule out overlap with external checkpoint training data. Rerun the benchmark after replacing either model; do not reuse historical numbers.

## Desktop pipeline

- Regularized CNN with global average pooling
- Label smoothing for noisy FER-2013 labels
- Class-balanced training for uneven emotion frequencies
- Stronger image augmentation
- Histogram equalization for Haar face detection only; raw grayscale for classifier input
- One-to-one bounding-box matching and temporal probability smoothing to reduce flicker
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
Raw grayscale face crop
  ↓
48 × 48 resize and [0, 1] scaling
  ↓
CNN emotion classifier
  ↓
Emotion probabilities
  ↓
Temporal smoothing
  ↓
Confidence threshold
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
├── tools/                        # model export and web benchmark
├── web/                          # browser-only Streamlit demo
├── tests/                        # Python and JavaScript checks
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
│   ├── tracking.py               # bounding-box matching
│   ├── train.py                  # training pipeline
│   └── utils.py                  # dataset and preprocessing helpers
├── requirements.txt
└── README.md
```

## Setup

Use Python 3.11 for the pinned TensorFlow 2.15 desktop environment. The web benchmark and JavaScript tests require Node.js 20+.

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

The best validation-loss checkpoint is written to `models/emotion_model.keras`. Training uses a fixed seed (default 42), deterministic TensorFlow operations, and reproducible random smoke-test sampling. Exact reproducibility across hardware and library versions is not guaranteed. Set `--seed`, `--data_path` and `--model_path` to override defaults. A smoke-test subset must include all seven classes.

### Training improvements

The training pipeline uses class-balanced weights, label smoothing, early stopping, learning-rate reduction, and stronger geometric augmentation. These choices are intended to improve robustness rather than simply maximize training accuracy.

## Deploy a newly trained custom model

```bash
python tools/export_web.py models/emotion_model.keras
node --test tests/vision.test.js
node tools/benchmark_web.js data/fer2013.csv PublicTest 0.45
```

The exporter supports this project's Functional Keras checkpoint and the older Sequential Keras 2 checkpoint, including legacy HDF5. The output replaces `web/component/expression/model.json` and `weights.bin`; save a copy of your current web checkpoint first if needed. Use `--output path/to/staging` to export without replacing the bundled model. The mini-XCEPTION component is not overwritten. This updates the 10% custom contribution to the web ensemble; it does not train mini-XCEPTION or establish improved accuracy.

## Verify the pipeline

```bash
python -m unittest discover -s tests -v
node --test tests/vision.test.js
python tests/export_parity.py
```

The parity test trains one synthetic batch using the real CNN, saves a native Keras checkpoint, exports it, loads it in the bundled TensorFlow.js runtime and checks that predictions match within numerical tolerance. It does not measure expression accuracy. CI runs these checks automatically.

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

The live pipeline uses a lightweight Haar cascade detector with equalized detection input, consistent raw grayscale classifier input, short-lived IoU face tracks, confidence filtering and temporal probability smoothing. Tracking is approximate and can still switch identities during occlusions or crossings. Haar detection remains the main practical limitation for difficult poses, occlusion and poor lighting.

## Model limitations

FER-2013 contains noisy, crowd-sourced expression labels and seven broad expression categories. Real-world performance can vary substantially with lighting, camera quality, face angle, occlusion, demographics and dataset shift.

A future accuracy-focused version should benchmark a modern face detector, face alignment, stronger CNN/transfer-learning backbones and calibration on a held-out validation set.

## Reproducibility

The FER-2013 dataset, training checkpoints and optimizer state are excluded from Git. The web demo includes inference weights in `web/component`. Native Keras 2 checkpoints and older compatible HDF5 checkpoints can be exported with `python tools/export_web.py path/to/checkpoint`.

The additional [mini-XCEPTION checkpoint](https://github.com/oarriaga/face_classification/blob/master/trained_models/emotion_models/fer2013_mini_XCEPTION.102-0.66.hdf5) was converted to TensorFlow.js format with its float32 weights preserved. Its [MIT license](web/component/mini/LICENSE) is included. TensorFlow.js and its WebAssembly backend (4.22.0), BlazeFace (0.1.0) and the [BlazeFace model](https://www.kaggle.com/models/tensorflow/blazeface/tfJs/default/1) are bundled under [Apache 2.0](web/component/vendor/LICENSE). The [sample portrait](https://flic.kr/p/r9qvLn) is from NASA via scikit-image.

## License

MIT License. See `LICENSE`.

The MIT license applies to the code in this repository. FER-2013 is a separate dataset with its own terms.
