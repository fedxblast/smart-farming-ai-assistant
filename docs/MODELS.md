# How the models fit together

## Models, inputs, outputs and reason for inclusion

| Model | Input → output | Role |
|---|---|---|
| SmallCNN | RGB 224×224 → ten tomato health probabilities | A transparent baseline trained from scratch; establishes what transfer learning improves. |
| EfficientNet-B0 | RGB 224×224 → tomato health probabilities | Pretrained visual features are fine-tuned for leaf textures and symptoms. Its final layer is replaced with the project label count. |
| MobileNetV3-Small | The same leaf → the same health probabilities | A smaller comparison model and optional second disease predictor. It can improve or worsen a mixture; selection is measured on validation data. |
| Temperature scaling | Logits divided by a learned positive scalar → softmax | Adjusts probability sharpness on validation data without changing the top class of a single model. |
| Disease probability mixture | Two aligned probability vectors → one vector | `p = w*p_efficientnet + (1-w)*p_mobilenet`; choose `w` using validation log loss. This combination is valid because class meanings and order match. |
| Nutrient EfficientNet-B0 | RGB leaf → magnesium-like, healthy, other stress | A separate screening classifier with labels supported by the selected dataset. Visual symptoms alone do not prove a chemical deficiency. |
| YOLO11n | Pest photograph → class, score, bounding box | Object detection identifies where a candidate pest is located. Train on actual boxes. Classification folders alone cannot train this detection task. |
| Random Forest classifier | Soil sensor, air temperature, humidity → pump-on probability | Learns nonlinear tabular relationships with little preprocessing and a useful baseline for boosting. |
| XGBoost classifier | Same inputs and target → pump-on probability | A boosted-tree comparison. Validation F1 and threshold selection determine whether it is retained. |
| Persistence | Latest completed day's quantity → next day's same quantity | A strong, simple weather baseline that a learned model must beat. |
| Random Forest regressor | Seven-day weather history + seasonal date encoding → next-day quantity | Three regressors for temperature, precipitation and wind, each compared against persistence. |
| Combined decision policy | Valid module outputs → screening priority, flags, actions | Integrates heterogeneous tasks without pretending their probabilities describe the same event. It is a documented policy, not a trained neural fusion layer. |

## SmallCNN architecture

Three blocks each apply 3×3 convolution, batch normalization, ReLU, and 2×2 max pooling. Channel widths are 32, 64 and 128. Global average pooling produces a 128-value vector. Dropout precedes a linear classification layer. Cross-entropy trains the logits. Inference applies the saved temperature and softmax.

The transfer models fine-tune all layers using AdamW with a lower learning rate. Class weights are computed only from training labels. All training images receive resizing, geometric augmentation and ImageNet normalization; validation/test/inference share the deterministic transform. No augmentation occurs before splitting.

## Data separation

PlantVillage leaf groups stay together; the author test list is retained by the downloader. The manual folder importer uses 70/15/15 group proportions. Exact image duplicates are rejected across splits. If source plant/session IDs are unavailable, exact-file grouping is not a complete defense against similar leaves or near-duplicates; that limitation is recorded.

Sensor data uses chronological splits where timestamps are available. With no timestamp, it uses stratified groups of identical feature records. This supports a reproducible baseline but cannot establish time-series generalization.

Weather input at day t contains days t through t−6, and the target is day t+1. A seven-row embargo separates train, validation and test target periods. No observed future rain is used as an input to predict that same future period.

## Evaluation vocabulary

- **Accuracy:** the proportion of correct class predictions.
- **Precision:** among predicted examples of a class, how many belong to it.
- **Recall:** among actual examples of a class, how many are found.
- **F1:** harmonic mean of precision and recall. Macro-F1 gives each class equal weight.
- **Confusion matrix:** rows are actual classes and columns are predicted classes; it shows which labels get confused.
- **ROC AUC:** ranking performance across probability thresholds; unavailable if required classes are absent.
- **Log loss:** penalizes wrong and overly confident probabilities.
- **ECE:** a binned calibration-error estimate; useful as a diagnostic, not proof of reliability.
- **mAP50 / mAP50–95:** detection metrics that assess class predictions and bounding-box overlap at specified IoU thresholds.
- **MAE:** average absolute regression error in the original quantity's unit.
- **RMSE:** a regression error measure that gives larger mistakes more weight.

Calibration is fitted using validation data, not the test set. Weather and irrigation outputs have different targets from disease labels, so their task metrics are reported separately. Generated test-fixture scores verify software execution only.

## Libraries and responsibilities

| Library | Responsibility |
|---|---|
| PyTorch | Tensors, CUDA, automatic differentiation, CNN training, mixed precision and model loading |
| torchvision | EfficientNet/MobileNet architectures and deterministic/train transforms |
| Pillow | Image decoding, EXIF orientation, image validation and annotation |
| Ultralytics | YOLO11n training, validation and detector inference |
| pandas / NumPy | CSV schemas, data preparation, numerical arrays and checks |
| scikit-learn | Forest models, imputation, evaluation metrics and tabular pipelines |
| XGBoost | Boosted-tree irrigation candidate |
| SciPy | Scalar temperature optimization and softmax |
| joblib | Trusted tabular-model persistence |
| Matplotlib | Confusion matrices and attribution color mapping |
| Streamlit | Uploads, controls, probability charts, status, downloads and report history interface |
| Plotly | Available for richer experiment plots; the current dashboard uses Streamlit's chart helper |
| sqlite3 | Local report history with parameterized writes |
| urllib | Public source and Open-Meteo HTTP downloads |
| PyYAML / XML parser | YOLO dataset configuration and VOC annotation import |
| unittest | Leakage, model round-trip and combined-policy checks |

OpenCV is not required by our preprocessing path. The optional Ultralytics package may install it as a dependency. MySQL can replace SQLite later if multi-user deployment warrants it. An LLM is not necessary for the documented first version; recommendations are inspectable templates tied to evidence.

## What changes for genuinely learned multimodal fusion?

Collect records with a stable farm/plot ID, capture time, image, sensor units and readings, weather available at the decision time, crop stage, and independently assessed outcomes. Images and sensor rows from unrelated datasets are not valid pairs. Split by farm and time. Compare a tabular baseline, image-only model, this decision policy, and a learned joint classifier on the same held-out outcomes. Only then can a single combined prediction have a measured accuracy and calibrated probability.
