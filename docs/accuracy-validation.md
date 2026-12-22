# FER-2013 validation and deployment comparison

## Data and methodology

The supplied CSV's MD5 was `f8428a1edbd21e88f42c73edd2a14f95` (original FER-2013). Training: 28,709 rows; PublicTest and PrivateTest: 3,589 each. The dataset is not committed. See [aggregated metrics and SHA-256 fingerprints](fer2013_metrics.json).

- Previous inference: 10% original CNN on a single view, 90% mini-XCEPTION averaged over a face crop and its mirror; acceptance cutoff 0.45.
- Validation sweep: compared mini-XCEPTION on the normal crop, mild central crops (2, 4, 6 pixels per edge at FER resolution), and neutral padding (2 or 4 pixels), averaged with mirrored views. Tested custom-model weights 0–0.30 and original/averaged mirror predictions. Ranked candidates by PublicTest top-1 accuracy, then log loss, then fewer mini views.
- Also experimented with a regularized final-layer fit using frozen mini-XCEPTION features on all Training images and their mirrors. The best head (Adam learning rate 0.00015, one epoch) classified only one additional PublicTest image correctly over the best unchanged-weight inference rule. It was not selected: this was too small a gain to justify replacing model weights.
- Selected: 10% flip-averaged original CNN and 90% mini-XCEPTION, averaging normal and 4%-cropped input and both mirrors. Temperature 1.0, threshold 0.44 chosen on PublicTest while retaining previous coverage within one percentage point.
- Locked this choice before scoring PrivateTest. No test-based tuning was performed. Neither model checkpoint was replaced.

## Results

| Split / metric | Previous | Selected |
| --- | ---: | ---: |
| PublicTest accuracy | 66.45% (2385/3589) | 67.01% (2405/3589) |
| PublicTest macro F1 | 63.62% | 64.19% |
| PrivateTest accuracy | 67.23% (2413/3589) | 67.90% (2437/3589) |
| PrivateTest macro F1 | 65.12% | 66.04% |
| PrivateTest log loss | 0.90143 | 0.88951 |
| PrivateTest accepted-label accuracy | 74.77% | 75.32% |
| PrivateTest coverage | 79.52% | 79.72% |

PrivateTest counts: 98 predictions corrected and 74 newly incorrect, net +24. Paired exact McNemar p = 0.07917. This modest gain is not statistically significant at 5%; do not extrapolate it to real-world accuracy. Accepted-label accuracy is conditional on not returning Uncertain and is not overall accuracy.

### Per-class test recall

| Expression | Test images | Previous recall | Updated recall |
| --- | ---: | ---: | ---: |
| Angry | 491 | 59.9% | 59.1% |
| Disgust | 55 | 61.8% | 63.6% |
| Fear | 528 | 42.0% | 43.9% |
| Happy | 879 | 89.1% | 90.4% |
| Sad | 594 | 52.5% | 54.7% |
| Surprise | 416 | 77.6% | 79.6% |
| Neutral | 626 | 71.1% | 68.5% |

Neutral and Angry recall decreased even though overall accuracy and macro F1 increased. Fear and Sad remain difficult categories. The labels refer to visible facial expressions, not a person's internal feelings.

## Reproduction

```bash
python tools/tune_web.py --split PublicTest --report outputs/web_validation.json
python tools/tune_web.py --split PrivateTest --report outputs/web_test.json
node tools/benchmark_web.js data/fer2013.csv PrivateTest
```

The Python sweep reconstructs the existing weights from the manifests for CPU acceleration. Direct browser/Node inference uses the same crop, resize, normalization and averaging rules. The model and data fingerprints are recorded with results. The pretrained checkpoint's original data membership is not proved independent of FER-2013; this is a controlled before/after benchmark on cropped faces, not independent external validation.

The browser subsequently added eye-landmark roll correction and adaptive smoothing for video/photo crops. These changes preserve the cropped-image classifier benchmark but are not a new independently measured real-world accuracy result.

### Camera lighting quality

The camera/photo interface now checks local contrast in the inner face box and
the proportion of bright pixels outside it. It suspends expression inference
when a low-contrast face appears against a bright background, or when local
contrast is extremely low, and resumes automatically when the input improves.
No probability or class label is reweighted. The thresholds are conservative
heuristics (not measured end-to-end accuracy or calibrated image-quality
scores); the crop-only FER-2013 benchmark is unchanged. They may reject usable
frames or miss other lighting problems. The browser does not upload the image.
