# Machine Learning, Deep Learning & Production AI Engineering Reference Guide

A master laboratory handbook, theoretical reference, MCQ preparation guide, and end-to-end deployment suite for Machine Learning, Deep Learning, **Intel® OpenVINO™** inference optimization, and **Flask** production serving using **Scikit-Learn**, **MLxtend**, **XGBoost**, **CatBoost**, **PyTorch**, **TensorFlow / Keras**, **OpenVINO / NNCF**, and **Flask / Waitress**.

Aligned with the official C-DAC teaching curriculum ([`ACC_HPC_ML_DL_OpenVino_Syllabus.pdf`](./ACC_HPC_ML_DL_OpenVino_Syllabus.pdf)), this repository includes:
- **6 Core Practical Implementation Notebooks** following a uniform **8-Step Pedagogical Workflow** (plus framework fundamentals and tabular neural network starters in PyTorch & TensorFlow).
- **2 Comprehensive 12-Module Learning & MCQ Preparation Notebooks** for **Intel OpenVINO™** and **Flask ML/DL Deployment**, each featuring `LEARN → UNDERSTAND → IMPLEMENT → ASSESS & REVISE` sections, interactive `ipywidgets` quizzes (`QuizEngine`), Top-15 exam trap cheat sheets, and a 30-question Final Mock Examination.
- **100-Question MCQ Bank** covering Deep Learning, OpenVINO, and Flask, available as a quiz-ready JSON array (`question`, `options`, zero-based `correct` index) and readable Markdown ([JSON](./Question_Bank_DeepLearning_OpenVINO_Flask.json) · [Markdown](./Question_Bank_DeepLearning_OpenVINO_Flask.md)).
- **Production Flask Inference Service ([`app.py`](./app.py))** with an Application Factory, SHA-256 artifact verification, embedded HTML interactive console (`/ui`), REST/async job endpoints across 5 Blueprints (18 routes), live PSI/KS drift checks, Prometheus `/metrics`, and Waitress/Gunicorn WSGI entrypoints.
- **Modular 34-Model Training & Bundle Pipeline ([`model_training/`](./model_training/))** providing standalone scripts across 5 categories (`supervised`, `unsupervised`, `ensemble`, `pytorch_dl`, `tensorflow_dl`) that export native checkpoints, ONNX, OpenVINO IR (`.xml`/`.bin`), `metadata.json`, `examples.json`, `catalog.json`, and portable `_bundle.zip` archives served directly by `app.py`.
- **Lecture Notes, Slide Decks & Historical Archives** inside [`Notes/`](./Notes/), [`OldPPTs/`](./OldPPTs/), and [`ACC-HPC2025/`](./ACC-HPC2025/).

---

## 📑 Table of Contents
1. [Repository Architecture & Syllabus Alignment](#-repository-architecture--syllabus-alignment)
2. [Core Notebooks Overview](#-core-notebooks-overview)
   - [6 Core Implementation & Laboratory Notebooks](#1-core-implementation--laboratory-notebooks-6-notebooks)
   - [2 Comprehensive Learning & MCQ Preparation Notebooks](#2-12-module-learning--mcq-preparation-notebooks-2-notebooks)
3. [Lecture Notes, Slides & Archive Materials](#-lecture-notes-slides--archive-materials)
4. [Production Serving & Modular Model Pipeline (`app.py` & `model_training/`)](#-production-serving--modular-model-pipeline-apppy--model_training)
   - [Flask Inference Service Routes (`app.py`)](#1-flask-inference-service-routes-apppy--18-routes)
   - [Modular 34-Algorithm Training & Export Registry (`model_training/`)](#2-modular-34-algorithm-training--export-registry-model_training)
5. [The 8-Step Pedagogical Template](#-the-8-step-pedagogical-template)
   - [🍋 The 8-Step Recipe in Plain English (The Master Chef Analogy)](#-the-8-step-recipe-in-plain-english-the-master-chef-analogy)
6. [Algorithmic Concepts, Logics & Formulations](#-algorithmic-concepts-logics--formulations)
   - [Part I: Supervised Learning](#part-i-supervised-learning)
   - [Part II: Unsupervised Learning](#part-ii-unsupervised-learning)
   - [Part III: Ensemble Learning](#part-iii-ensemble-learning)
   - [Part IV: Deep Learning & Neural Networks](#part-iv-deep-learning--neural-networks)
   - [Part V: High-Performance Inference & Edge Deployment (OpenVINO)](#part-v-high-performance-inference--edge-deployment-openvino)
   - [Part VI: Production ML & DL Model Serving (Flask, WSGI & Observability)](#part-vi-production-ml--dl-model-serving-flask-wsgi--observability)
7. [Exhaustive API, Function & Module Reference](#-exhaustive-api-function--module-reference)
8. [Evaluation Metrics & Interpretation Guide](#-evaluation-metrics--interpretation-guide)
   - [🍋 Precision vs. Recall: The Boy Who Cried Wolf Analogy](#-precision-vs-recall-the-boy-who-cried-wolf-analogy)
9. [Curated Online Resources & Interactive Visualizers](#-curated-online-resources--interactive-visualizers)
10. [Environment Setup & Execution](#-environment-setup--execution)

---

## 🗂️ Repository Architecture & Syllabus Alignment

```text
ACC-HPC2026-AIML/
├── Readme.md                                                    # Master engineering & reference handbook
├── requirements.txt                                             # Core scientific, ML, DL, and OpenVINO dependencies
├── .gitignore                                                   # Ignores .venv, data/, exported_models/, catboost_info*, __pycache__
├── ACC_HPC_ML_DL_OpenVino_Syllabus.pdf                          # Official C-DAC ACC-HPC July 2026 Syllabus (Sessions 1–12)
│
├── Supervised.ipynb                                             # Supervised ML notebook (Regression, Logistic, Trees, Naïve Bayes)
├── Unsupervised.ipynb                                           # Unsupervised ML notebook (Clustering, Apriori, SVD/t-SNE, PCA)
├── Ensemble.ipynb                                               # Ensemble ML notebook (Bagging, AdaBoost, Stacking, RF, GBDT, CatBoost, XGBoost)
├── NeuralNetworks_PyTorch.ipynb                                 # PyTorch basics, Tabular NN, MLP, CNN, RNN, BiLSTM
├── NeuralNetworks_TensorFlow.ipynb                              # TF/Keras basics, Tabular NN, GradientTape, MLP, CNN, RNN, BiLSTM
├── OpenVINO_Inference_Deployment.ipynb                          # End-to-end CIFAR-10 CNN OpenVINO IR, NNCF INT8 & AsyncInferQueue lab
├── OpenVINO_Learning_and_MCQ_Preparation.ipynb                  # 12-module OpenVINO curriculum + interactive QuizEngine + 30-Q mock exam
├── Flask_ML_DL_Deployment_Learning_and_MCQ_Preparation.ipynb    # 12-module Flask deployment curriculum + QuizEngine + 30-Q mock exam
├── Question_Bank_DeepLearning_OpenVINO_Flask.md                 # 100 MCQs across deep learning, OpenVINO, and Flask
├── Question_Bank_DeepLearning_OpenVINO_Flask.json               # 100 MCQs as question/options/correct-index JSON objects
│
├── app.py                                                       # Production Flask ML/DL inference server (18 routes, /ui console, Waitress/Gunicorn)
├── model_training/                                              # Standardized 34-algorithm training, conversion & verification suite
│   ├── __init__.py                                              # Cache-safe runtime init & exported adapter/bundle helpers
│   ├── datasets.py                                              # Shared offline dataset loaders (tabular, SMS, basket, MNIST, sentiment)
│   ├── model_template.py                                        # export_model_bundle(), load_model_bundle(), SHA-256, zip share & adapters
│   ├── train_all.py                                             # Batch trainer generating exported_models/ & catalog.json
│   ├── test_exported_models.py                                  # Verification harness for all 34 bundles, zips, OpenVINO/ONNX & Flask API
│   ├── supervised/                                              # 9 scripts (Linear/Poly, Logistic, Decision Trees, Naïve Bayes)
│   ├── unsupervised/                                            # 7 scripts (K-Means, Agglomerative, DBSCAN, Apriori, PCA, SVD, t-SNE)
│   ├── ensemble/                                                # 8 scripts (Bagging, AdaBoost, Stacking, RF, GBDT, XGBoost, CatBoost)
│   ├── pytorch_dl/                                              # 6 scripts (Tabular MLP, MNIST Perceptron/Deep MLP/CNN, Sentiment RNN/BiLSTM)
│   └── tensorflow_dl/                                           # 4 scripts (Keras Tabular MLP, MNIST MLP/CNN, Sentiment LSTM)
│
├── Notes/                                                       # Printable PDF student notes & lecture slide decks (9 PDFs)
├── OldPPTs/                                                     # Archived Day 1–4 presentation PDFs
├── ACC-HPC2025/                                                 # Prior cohort Day 1–5 notebooks, CSV datasets & lab READMEs
├── data/                                                        # (Git-ignored) Local offline dataset cache (MNIST, CIFAR-10)
└── exported_models/                                             # (Git-ignored) Generated 34-model bundles, catalog.json & bundles/*.zip
```

### Syllabus Coverage (`ACC_HPC_ML_DL_OpenVino_Syllabus.pdf`)
The official syllabus outlines **24 classroom hours + 24 lab hours** (evaluation weightage: **CCEE 40%**, **Lab 40%**, **Internal 20%**):

| Syllabus Sessions | Core Curriculum Topics | Primary Notebooks, Notes & Code |
|:---|:---|:---|
| **Sessions 1 & 2** | Intro to ML (Scikit-Learn), ML Applications, Evaluation, Types of ML, ML Steps, Feature Engineering, Data Preprocessing | [`Supervised.ipynb`](./Supervised.ipynb), [`Notes/SupervisedLearning.pdf`](./Notes/SupervisedLearning.pdf), [`Notes/SupervisedSlides.pdf`](./Notes/SupervisedSlides.pdf) |
| **Sessions 3 & 4** | Supervised Learning: Classification & Regression, Linear Regression, Logistic Regression, Decision Tree, Naïve Bayes | [`Supervised.ipynb`](./Supervised.ipynb), [`model_training/supervised/`](./model_training/supervised/) |
| **Sessions 5 & 6** | Unsupervised Learning: Clustering, K-Means, Association Rules, Dimensionality Reduction, PCA | [`Unsupervised.ipynb`](./Unsupervised.ipynb), [`Notes/UnsupervisedLearning.pdf`](./Notes/UnsupervisedLearning.pdf), [`Notes/UnsupervisedSlides.pdf`](./Notes/UnsupervisedSlides.pdf), [`model_training/unsupervised/`](./model_training/unsupervised/) |
| **Session 7** | Ensemble Learning: Bagging, Boosting, Stacking, Random Forest, Gradient Boosting, CatBoost, XGBoost | [`Ensemble.ipynb`](./Ensemble.ipynb), [`Notes/EnsembleLearning.pdf`](./Notes/EnsembleLearning.pdf), [`Notes/EnsembleSlides.pdf`](./Notes/EnsembleSlides.pdf), [`model_training/ensemble/`](./model_training/ensemble/) |
| **Sessions 8 & 9** | Deep Learning: Basics of Neural Networks, CNN, RNN, LSTM, Practical Applications | [`NeuralNetworks_PyTorch.ipynb`](./NeuralNetworks_PyTorch.ipynb), [`NeuralNetworks_TensorFlow.ipynb`](./NeuralNetworks_TensorFlow.ipynb), [`Notes/DeepLearning.pdf`](./Notes/DeepLearning.pdf), [`model_training/pytorch_dl/`](./model_training/pytorch_dl/), [`model_training/tensorflow_dl/`](./model_training/tensorflow_dl/) |
| **Session 10** | OpenVINO: High-Performance Deep Learning Inference & Edge Deployment | [`OpenVINO_Inference_Deployment.ipynb`](./OpenVINO_Inference_Deployment.ipynb), [`OpenVINO_Learning_and_MCQ_Preparation.ipynb`](./OpenVINO_Learning_and_MCQ_Preparation.ipynb), [`Notes/OpenVINOInference.pdf`](./Notes/OpenVINOInference.pdf) |
| **Session 11** | Deployment of ML/DL Models using Flask (Export, App Setup, Model Loading, REST APIs, I/O Validation, Testing, WSGI/Docker, Scaling, Monitoring) | [`Flask_ML_DL_Deployment_Learning_and_MCQ_Preparation.ipynb`](./Flask_ML_DL_Deployment_Learning_and_MCQ_Preparation.ipynb), [`app.py`](./app.py), [`Notes/FlaskDeployment.pdf`](./Notes/FlaskDeployment.pdf) |
| **Session 12** | ML/DL Framework Synthesis (TensorFlow, Scikit-Learn, Keras) | [`NeuralNetworks_TensorFlow.ipynb`](./NeuralNetworks_TensorFlow.ipynb), [`Supervised.ipynb`](./Supervised.ipynb), [`model_training/`](./model_training/) |

---

## 📂 Core Notebooks Overview

All practical implementations, interactive self-study labs, and exam preparation modules reside in **8 master notebooks** at the root of this repository:

### 1. Core Implementation & Laboratory Notebooks (6 Notebooks)

| Notebook | Focus Area | Paradigms & Algorithms Covered | Primary Datasets |
|:---|:---|:---|:---|
| **[`Supervised.ipynb`](./Supervised.ipynb)** | Supervised Learning | Simple Linear Regression, Multiple Linear Regression, Polynomial Regression, Binary & Multiclass Logistic Regression, Decision Trees (Gini & Entropy), Naïve Bayes (`GaussianNB`, `MultinomialNB`, `BernoulliNB`), Comparative Summary | Diabetes, Breast Cancer Wisconsin, Iris, Wine, SMS Spam & Ham Corpus |
| **[`Unsupervised.ipynb`](./Unsupervised.ipynb)** | Unsupervised Learning | Hierarchical (Agglomerative) Clustering, DBSCAN, K-Means Clustering (Elbow & Silhouette), Association Rule Mining (Apriori), Dimensionality Reduction (`TruncatedSVD` vs. `t-SNE`), Principal Component Analysis (PCA) | Iris, Synthetic Crescent Moons (`make_moons`), Retail Market Basket, Handwritten Digits (`8x8`), Breast Cancer Wisconsin |
| **[`Ensemble.ipynb`](./Ensemble.ipynb)** | Ensemble Learning | Bagging (with OOB convergence), Boosting (AdaBoost), Stacking (Heterogeneous Blending), Random Forest, Gradient Boosted Trees (GBDT), CatBoost (Numerical Benchmark & Native Categorical Handling), XGBoost, Unified Benchmark Leaderboard | Breast Cancer Wisconsin, Synthetic Mixed-Type Customer Churn |
| **[`NeuralNetworks_PyTorch.ipynb`](./NeuralNetworks_PyTorch.ipynb)** | Deep Learning (PyTorch) | **Section 0:** PyTorch Basics (`torch.Tensor`, Indexing/Broadcasting, Linalg, `autograd`, `Dataset`/`DataLoader`, `nn.Module` & Cheat Sheet); **Section 1:** First Tabular NN Classifier; **Sections 2–7:** Perceptron, Deep MLP (ReLU + Dropout), CNN, Vanilla RNN, Bidirectional LSTM, Architecture Comparison & Research Papers | Breast Cancer Wisconsin, MNIST Digits, Sentiment Sequences |
| **[`NeuralNetworks_TensorFlow.ipynb`](./NeuralNetworks_TensorFlow.ipynb)** | Deep Learning (TensorFlow/Keras) | **Section 0:** TF/Keras Basics (`tf.Tensor`/`tf.Variable`, Ops, `tf.GradientTape` & `@tf.function`, `tf.data.Dataset`, Sequential/Functional/Subclassing & Cheat Sheet); **Section 1:** First Tabular NN Classifier; **Sections 2–8:** Perceptron, Deep MLP, Custom **`tf.GradientTape`** Training Loop, CNN, RNN, Bidirectional LSTM, Deployment Best Practices | Breast Cancer Wisconsin, MNIST Digits, Sentiment Sequences |
| **[`OpenVINO_Inference_Deployment.ipynb`](./OpenVINO_Inference_Deployment.ipynb)** | High-Performance Inference & Deployment (OpenVINO) | OpenVINO IR (`.xml`/`.bin`), In-Graph `PrePostProcessor` (`NHWC` `uint8` fusion), Layer Fusion, NNCF INT8 Quantization (Real CIFAR-10 Calibration Split), FP32 vs. INT8 Accuracy Retention Scorecard, `AsyncInferQueue` Concurrency, Pure vs. End-to-End HPC Benchmarking, Dynamic Batching, `AUTO` Multi-Device Execution & Student Challenges | CIFAR-10 PyTorch CNN (`best_cifar_model.pt`) |

### 2. 12-Module Learning & MCQ Preparation Notebooks (2 Notebooks)

Both self-contained study notebooks follow an identical **4-phase per-module structure** (**1. LEARN → 2. UNDERSTAND → 3. IMPLEMENT → 4. ASSESS & REVISE**), include an interactive `ipywidgets` **`QuizEngine`** with module-by-module progress tracking, a **Master Revision Cheat Sheet & Top 15 Exam Traps**, and a **30-Question Final Mock Examination** with diagnostic score charts:

| Notebook | Focus Area | 12-Module Curriculum Highlights | Built-In Reference Assets |
|:---|:---|:---|:---|
| **[`OpenVINO_Learning_and_MCQ_Preparation.ipynb`](./OpenVINO_Learning_and_MCQ_Preparation.ipynb)** | Intel® OpenVINO™ Mastery & Exam Prep | **M1:** Training vs. Inference • **M2:** `ov.Core()` & Device Discovery • **M3:** Ingestion & IR (`.xml`/`.bin`, ONNX) • **M4:** Graph Optimizations & `Conv+BN+ReLU` Fusion • **M5:** `PartialShape` Dynamic Shapes & `NCHW`/`NHWC` Layouts • **M6:** `PrePostProcessor` • **M7:** Sync `InferRequest` & `AsyncInferQueue` • **M8:** `LATENCY`/`THROUGHPUT` Hints, Streams & Caching • **M9:** `AUTO`, `MULTI`, `HETERO` • **M10:** `nncf.quantize()` (`PERFORMANCE` vs. `MIXED`, INT8) • **M11:** Benchmarking, `benchmark_app` & Roofline • **M12:** `EdgeInferenceService`, SLA Gates & Fallback | Offline `./data/MNIST` + fast-trained `MNISTEdgeCNN` reference weights + interactive `QuizEngine` |
| **[`Flask_ML_DL_Deployment_Learning_and_MCQ_Preparation.ipynb`](./Flask_ML_DL_Deployment_Learning_and_MCQ_Preparation.ipynb)** | Flask ML/DL Production Serving & Exam Prep | **M1:** Serialization (`Pipeline`, `joblib`, `torch.jit.script`, ONNX, `metadata.json`, RCE safety) • **M2:** Application Factory (`create_app`), `Blueprint`, `Config` & `g` • **M3:** Startup Singleton, Warmup & `torch.inference_mode()` • **M4:** REST Endpoints, `/healthz` vs. `/readyz`, HTTP `4xx`/`5xx` • **M5:** Tabular JSON Validation, `NaN`/bool Traps & NumPy Casting • **M6:** `multipart/form-data`, Decompression Bomb Guards & `send_file` PNG • **M7:** Dev Server Traps & `app.test_client()` • **M8:** Gunicorn (`--workers`, `--preload`) & Waitress • **M9:** Docker & Nginx Reverse Proxy • **M10:** GIL, `202 Accepted` Async Queues, Batching & Load Balancing • **M11:** `X-Request-ID`, Structured Logs & `/metrics` • **M12:** Drift (`PSI`, KS-test), Canary/Blue-Green Rollouts | Offline Breast Cancer `Pipeline` + `MNISTFlaskCNN` TorchScript reference artifacts + interactive `QuizEngine` |

For additional practice across all three topics, see the [100-question MCQ bank in JSON](./Question_Bank_DeepLearning_OpenVINO_Flask.json) or [Markdown](./Question_Bank_DeepLearning_OpenVINO_Flask.md).

---

## 📚 Lecture Notes, Slides & Archive Materials

| Folder / File | Contents | Resources Included |
|:---|:---|:---|
| **[`ACC_HPC_ML_DL_OpenVino_Syllabus.pdf`](./ACC_HPC_ML_DL_OpenVino_Syllabus.pdf)** | Official C-DAC Curriculum | Course objectives, prerequisites, reference textbooks, evaluation weightage (CCEE 40% / Lab 40% / Internal 20%), and Sessions 1–12 outline |
| **[`Notes/`](./Notes/)** | Printable Student Study Guides & Slide Decks (9 PDFs) | [`SupervisedLearning.pdf`](./Notes/SupervisedLearning.pdf), [`SupervisedSlides.pdf`](./Notes/SupervisedSlides.pdf), [`UnsupervisedLearning.pdf`](./Notes/UnsupervisedLearning.pdf), [`UnsupervisedSlides.pdf`](./Notes/UnsupervisedSlides.pdf), [`EnsembleLearning.pdf`](./Notes/EnsembleLearning.pdf), [`EnsembleSlides.pdf`](./Notes/EnsembleSlides.pdf), [`DeepLearning.pdf`](./Notes/DeepLearning.pdf), [`OpenVINOInference.pdf`](./Notes/OpenVINOInference.pdf), [`FlaskDeployment.pdf`](./Notes/FlaskDeployment.pdf) |
| **[`OldPPTs/`](./OldPPTs/)** | Legacy Presentation Decks (4 PDFs) | [`Day 1.pdf`](./OldPPTs/Day%201.pdf), [`Day 2.pdf`](./OldPPTs/Day%202.pdf), [`Day3.pdf`](./OldPPTs/Day3.pdf), [`Day4.pdf`](./OldPPTs/Day4.pdf) |
| **[`ACC-HPC2025/`](./ACC-HPC2025/)** | Previous Cohort Labs & Datasets | Day 1–5 materials: [`Day1.ipynb`](./ACC-HPC2025/Day1/Day1.ipynb), [`Day2.ipynb`](./ACC-HPC2025/Day2/Day2.ipynb) (`D3data1.csv`, `D3data2.csv`), [`Day3.ipynb`](./ACC-HPC2025/Day3/Day3.ipynb) (`titanic.csv`), [`Day4 (1).ipynb`](./ACC-HPC2025/Day4/Day4%20%281%29.ipynb) (`Live.csv`), and [`Day5/Readme.md`](./ACC-HPC2025/Day5/Readme.md) |

---

## 🏭 Production Serving & Modular Model Pipeline (`app.py` & `model_training/`)

The repository connects training experiments directly to a unified, checksum-verified serving layer:

```mermaid
flowchart LR
    T["model_training/ (34 Algorithm Scripts)"] --> E["export_model_bundle() (model_template.py)"]
    E --> B["exported_models/{model_id}/ (Native + ONNX + OpenVINO IR + metadata.json + examples.json + SHA-256)"]
    E --> Z["exported_models/bundles/{model_id}_bundle.zip"]
    E --> C["exported_models/catalog.json"]
    B --> S["SharedBundleManager (/v1/models/* in app.py)"]
    R["app.py ModelRegistry (BreastCancer Pipeline + TorchScript MNISTFlaskCNN)"] --> W["Waitress / Gunicorn WSGI + /ui Console"]
    S --> W
```

### 1. Flask Inference Service Routes (`app.py` — 18 Routes)

[`app.py`](./app.py) implements the full 12-module Flask architecture using an Application Factory (`create_app`), typed configs (`BaseConfig`, `TestingConfig`, `DevelopmentConfig`, `ProductionConfig`), thread-safe `ModelRegistry` with dummy warmup passes, an ordered LRU prediction cache, a background `ThreadPoolExecutor`, and `SharedBundleManager` across **5 Blueprints**:

| Blueprint | Method & Route | Function & Key Engineering Features |
|:---|:---|:---|
| **`ops`** | `GET /`, `GET /ui` | Content-negotiated JSON endpoint catalog (`Accept: application/json`) or embedded **HTML Developer Console** with live `Try GET` probes, Breast Cancer tabular JSON presets, interactive digit drawing canvas, and **Shared Model Catalog Tester** |
| **`ops`** | `GET /healthz`, `GET /readyz` | Fast liveness check (`/healthz`) vs. model readiness check (`/readyz`, returns `503 ServiceUnavailable` when `ModelRegistry.ready` is false) |
| **`ops`** | `GET /v1/model/info`, `GET /metrics` | Loaded model schemas/metrics/SHA-256 digests + Prometheus text exposition (`http_requests_total`, `inference_latency_ms_bucket` histogram) |
| **`tabular`** | `GET /v1/tabular/schema`, `POST /v1/tabular/predict` | Single-row Breast Cancer Wisconsin prediction with strict key-order invariance, LRU caching, boolean/`NaN`/`Inf` rejection (`422`), `415`/`400` content guards |
| **`tabular`** | `POST /v1/tabular/predict/batch`, `POST /v1/tabular/drift` | Vectorized batch inference (bounded by `MAX_BATCH_SIZE`) and live Population Stability Index (`PSI`) + 2-sample Kolmogorov–Smirnov (`ks_2samp`) drift analysis on `mean_radius` |
| **`vision`** | `GET /v1/vision/schema`, `POST /v1/vision/predict`, `POST /v1/vision/annotate` | Multipart PNG/JPG upload (`MAX_CONTENT_LENGTH` + `Image.MAX_IMAGE_PIXELS` bomb protection), RGBA→grayscale & inverted-canvas centering, `torch.inference_mode()` top-3 digit probabilities, and annotated `140×140` binary PNG output |
| **`jobs`** | `POST /v1/jobs`, `GET /v1/jobs/<job_id>` | Asynchronous `202 Accepted` batch inference queue backed by `ThreadPoolExecutor` with polling URL |
| **`catalog`** | `GET /v1/models`, `GET /v1/models/<model_id>`, `POST /v1/models/<model_id>/predict` | Lazy, SHA-256-verified discovery and uniform JSON inference across **all 34 exported model bundles** in `exported_models/` (`tabular`, `text`, `vision_28x28`, `basket`) |

### 2. Modular 34-Algorithm Training & Export Registry (`model_training/`)

Every algorithm script imports offline datasets from [`model_training/datasets.py`](./model_training/datasets.py) and serializes standardized, checksummed artifacts via `export_model_bundle()` in [`model_training/model_template.py`](./model_training/model_template.py):

| Category Package | Count | Algorithm Scripts (`model_id`) | Exported Formats & Deployment Adapters |
|:---|---:|:---|:---|
| [`model_training/supervised/`](./model_training/supervised/) | 9 | `simple_linear_regression`, `multiple_linear_regression`, `polynomial_regression`, `logistic_regression`, `decision_tree_gini`, `decision_tree_entropy`, `gaussian_nb`, `multinomial_nb`, `bernoulli_nb` | `model.joblib` (`Pipeline` + scaler/vectorizer), `metadata.json`, `examples.json`, `_bundle.zip` |
| [`model_training/unsupervised/`](./model_training/unsupervised/) | 7 | `kmeans_clustering`, `hierarchical_clustering`, `dbscan_clustering`, `apriori_association_rules`, `pca_reduction`, `truncated_svd`, `tsne_embedding` | `model.joblib` / `apriori_rules.json` + out-of-sample deployable adapters (`NearestCentroidAdapter`, `DBSCANRadiusAdapter`, `KNNEmbeddingAdapter`, `AprioriRecommenderAdapter`) |
| [`model_training/ensemble/`](./model_training/ensemble/) | 8 | `bagging_classifier`, `adaboost_classifier`, `stacking_classifier`, `random_forest_classifier`, `gradient_boosting_classifier`, `xgboost_classifier`, `catboost_numeric`, `catboost_categorical` | `model.joblib` + native `model_native.json` (XGBoost), `model_native.cbm` (CatBoost), `CatBoostDataFrameAdapter` |
| [`model_training/pytorch_dl/`](./model_training/pytorch_dl/) | 6 | `tabular_mlp`, `mnist_perceptron`, `mnist_deep_mlp`, `mnist_cnn`, `sentiment_rnn`, `sentiment_bilstm` | TorchScript `model_scripted.pt`, `model_state_dict.pt`, `model.onnx`, **OpenVINO IR (`openvino_ir/model.{xml,bin}`)**, plus `scaler.joblib` / `vocab.json` where needed |
| [`model_training/tensorflow_dl/`](./model_training/tensorflow_dl/) | 4 | `keras_tabular_mlp`, `keras_mnist_mlp`, `keras_mnist_cnn`, `keras_sentiment_lstm` | Native Keras `model.keras`, **OpenVINO IR (`openvino_ir/model.{xml,bin}`)**, plus `scaler.joblib` / `vocab.json` where needed |

Batch orchestration and end-to-end verification live in [`model_training/train_all.py`](./model_training/train_all.py) (which merges runs into `exported_models/catalog.json`) and [`model_training/test_exported_models.py`](./model_training/test_exported_models.py) (which verifies all 34 `.zip` bundles, SHA-256 integrity, native/ONNX/OpenVINO exports, prediction parity against `examples.json`, and live Flask `/v1/models` HTTP behavior including `400`/`404`/`415`/`422` guards).

---

## 🔄 The 8-Step Pedagogical Template

To establish rigorous engineering discipline and cognitive predictability, every algorithm across the six foundational implementation notebooks follows an identical **8-step workflow**:

```mermaid
flowchart LR
    S1["1. Importing"] --> S2["2. Loading Dataset"]
    S2 --> S3["3. Split / Preprocessing"]
    S3 --> S4["4. Train (Init)"]
    S4 --> S5["5. Fit"]
    S5 --> S6["6. Predict"]
    S6 --> S7["7. Evaluation"]
    S7 --> S8["8. Visualization"]
```

### 🍋 The 8-Step Recipe in Plain English (The Master Chef Analogy)

If you have never built a machine learning model before, imagine you are a **Master Chef baking a world-class cake for a food critic**:

| Step | ML Workflow Stage | 🍋 Plain-English / Real-World Analogy |
|:---:|:---|:---|
| **1** | **Importing** | **Gathering Utensils & Cookbooks:** Before lighting the stove, you bring the bowls, mixers, and recipe cards onto your kitchen counter. In code, this means loading the exact tools and functions we need. |
| **2** | **Loading Dataset** | **Unpacking the Fresh Groceries:** You inspect the crate of eggs, flour, and sugar to see how much you have, whether any are cracked or missing, and how fresh they are. In code, we load the raw table of numbers and inspect its size. |
| **3** | **Split / Preprocessing** | **Washing, Peeling & Reserving Secret Samples:** You peel the carrots and wash the fruit so everything is clean and on the same scale. Crucially, you put aside 25% of the ingredients in a locked pantry so the baker cannot cheat by testing on them in advance! |
| **4** | **Train (Initialization)** | **Choosing the Appliance & Dial Settings:** You decide whether to use a convection oven or a wood-fired grill, and set the temperature dial. In code, this means choosing the algorithm and selecting its settings (hyperparameters). |
| **5** | **Fit** | **Baking in the Oven:** You put the batter into the heat and let the chemistry happen. This is the heavy computational work where the computer learns patterns from the training numbers. |
| **6** | **Predict** | **Serving a Slice to a Guest:** You pull out a freshly baked slice and serve it to a mystery guest to see what they think. The model guesses the answers for brand-new examples it has never seen before. |
| **7** | **Evaluation** | **The Food Critic's Scorecard:** The critic grades the cake: How moist is it? How sweet? Was anything burnt? In code, we measure how many guesses were right (Accuracy, Precision, Recall, $R^2$). |
| **8** | **Visualization** | **Plating & Food Photography:** You plate the dish beautifully with garnish and take clear photos. In code, we plot charts, decision boundaries, and trees so humans can see and trust the results with their own eyes. |

---

## 🧠 Algorithmic Concepts, Logics & Formulations

### Part I: Supervised Learning

#### 1. Linear Regression (Simple, Multiple, Polynomial)
> 🍋 **Layman's Analogy:**
> Imagine you are taking a taxi. There is a base fee just for sitting in the car (say, \$3, which is the **intercept**), and then for every kilometer driven, the meter adds \$2 (the **slope**). 
> **Simple Linear Regression** finds the single straight line that best fits all your past taxi receipts so you can predict how much your next ride will cost.
> **Multiple Linear Regression** adds more factors: distance + traffic delay minutes + luggage bags.
> **Polynomial Regression** is like throwing a basketball. The ball does not fly in a straight stick; it follows a curved arc. If you try to force a straight ruler through it, you'll miss every point. Polynomial regression bends the ruler into a smooth curve so it catches the arc of the ball.

* **Underlying Logic:** Models the linear relationship between continuous dependent target $y$ and independent explanatory features $X$.
* **Mathematical Formulation:**
  $$\hat{y} = \theta_0 + \theta_1 x_1 + \theta_2 x_2 + \dots + \theta_n x_n = X\theta$$
* **Optimization Objective:** Ordinary Least Squares (OLS) minimizes the Residual Sum of Squares (RSS):
  $$J(\theta) = \frac{1}{2m} \sum_{i=1}^m \left(h_\theta(x^{(i)}) - y^{(i)}\right)^2$$
  Solved analytically via the Normal Equation:
  $$\theta = (X^T X)^{-1} X^T y$$
* **Polynomial Regression:** Expands feature space into non-linear combinations ($x \to [1, x, x^2, \dots, x^d]$) via `PolynomialFeatures(degree=d)`. While the relationship with $x$ is non-linear, it remains **linear in parameters $\theta$**, enabling OLS optimization.

---

#### 2. Logistic Regression (Binary & Multiclass Softmax)
> 🍋 **Layman's Analogy:**
> Instead of predicting a continuous number (like house prices), you want to answer a Yes/No question: *"Will it rain tomorrow?"*
> If you used linear regression, it might tell you there is a 180% chance of rain, or a -30% chance—which makes no sense! 
> Logistic Regression takes any number and squashes it through an **S-shaped slide (the Sigmoid curve)** so the output is strictly between 0% and 100%. If the probability is above 50%, you grab an umbrella!

* **Underlying Logic:** A linear classification model that maps continuous linear combinations into probability intervals $[0, 1]$ using a non-linear link function.
* **Mathematical Formulation (Sigmoid):**
  $$P(y=1|x) = \sigma(z) = \frac{1}{1 + e^{-z}}, \quad \text{where } z = w^T x + b$$
* **Log-Odds (Logit):** $\ln\left(\frac{p}{1-p}\right) = w^T x + b$
* **Loss Function (Binary Cross-Entropy / Log Loss):**
  $$\mathcal{L}(w) = -\frac{1}{m} \sum_{i=1}^m \left[ y^{(i)} \ln(\hat{p}^{(i)}) + (1 - y^{(i)}) \ln(1 - \hat{p}^{(i)}) \right]$$
* **Multinomial (Softmax) Extension:** For $K > 2$ classes, probabilities are normalized across all classes:
  $$P(y=k|x) = \frac{e^{w_k^T x}}{\sum_{j=1}^K e^{w_j^T x}}$$

---

#### 3. Decision Trees (CART: Gini Impurity vs. Shannon Entropy)
> 🍋 **Layman's Analogy:**
> Think of the classic game of **"20 Questions"** or a doctor's diagnostic checklist:
> *"Does the patient have a fever? Yes $\to$ Is there a cough? Yes $\to$ Diagnosis: Flu."*
> The Decision Tree automatically figures out which question divides the patients best so it can make an accurate diagnosis in the fewest possible questions.
> **What is Gini vs. Entropy?** Imagine a bowl of M&Ms. If the bowl only contains green M&Ms, it is 100% pure (Impurity = 0, Entropy = 0). If it has 10 mixed colors, it is complete chaos. Decision Trees pick the questions that turn chaotic mixed bowls into clean, pure single-color bowls.

* **Underlying Logic:** Non-parametric recursive binary splitting algorithm that partitions feature space into axis-aligned rectangular regions with homogeneous target distributions.
* **Splitting Criteria:**
  1. **Gini Impurity:** Measures the probability of misclassifying a randomly chosen element: $I_G(t) = 1 - \sum_{i=1}^C p_i^2$.
  2. **Shannon Entropy:** Measures information disorder / uncertainty in bits: $H(t) = -\sum_{i=1}^C p_i \log_2(p_i)$.
* **Information Gain:**
  $$IG(T, a) = H(T) - \sum_{v \in \text{values}(a)} \frac{|T_v|}{|T|} H(T_v)$$
* **Gini vs. Entropy:** Gini is computationally faster (avoids logarithmic operations) and tends to isolate the most frequent class, while Entropy often produces slightly more balanced trees.

---

#### 4. Naïve Bayes (Gaussian, Multinomial, Bernoulli)
> 🍋 **Layman's Analogy:**
> Imagine an old-fashioned detective investigating a suspect on the street. The suspect is wearing a yellow raincoat, carrying a dripping umbrella, and splashing through puddles.
> A "naïve" detective treats each clue **independently**:
> - Clue 1: A raincoat strongly suggests it's raining outside.
> - Clue 2: An umbrella strongly suggests it's raining outside.
> - Clue 3: Puddles strongly suggest it's raining outside.
> The detective multiplies the evidence together without worrying if the raincoat caused the umbrella. Because the clues all align, the detective concludes with 99% confidence: *"It is raining!"*
> - **Gaussian NB:** For measuring continuous numbers (like body temperature or blood pressure).
> - **Multinomial NB:** For counting word occurrences (like how many times the word "WINNER" appears in spam email).
> - **Bernoulli NB:** For simple Yes/No checklists (like "did the email contain the word 'free' or not?").

* **Underlying Logic:** Probabilistic classifier founded on **Bayes' Theorem** with the "naïve" assumption of **conditional feature independence** given the class label.
* **Bayes' Theorem:**
  $$P(y|x_1, \dots, x_n) = \frac{P(y) \prod_{i=1}^n P(x_i|y)}{P(x_1, \dots, x_n)}$$
* **Variants by Likelihood Distribution $P(x_i|y)$:**
  - **Gaussian Naïve Bayes:** Assumes continuous features follow a Gaussian bell curve: $P(x_i|y) = \frac{1}{\sqrt{2\pi\sigma_y^2}} \exp\left( -\frac{(x_i - \mu_y)^2}{2\sigma_y^2} \right)$.
  - **Multinomial Naïve Bayes:** Designed for discrete counts or term frequencies: $P(x|y) \propto \prod_{i=1}^n \theta_{yi}^{x_i}$.
  - **Bernoulli Naïve Bayes:** Assumes binary boolean features ($x_i \in \{0, 1\}$), modeling feature presence vs. absence.

---

### Part II: Unsupervised Learning

#### 1. Hierarchical (Agglomerative) Clustering
> 🍋 **Layman's Analogy:**
> Imagine building a family ancestry tree in reverse. On Day 1, every person in town stands alone. On Day 2, the closest twin brothers hold hands and form a pair. On Day 3, nearby cousins join in to form family groups. On Day 4, whole clans merge until everyone in town is connected into one giant tree.
> The **Dendrogram** is simply the family tree diagram. If you draw a horizontal line across it, you decide whether you want 3 large clans or 10 smaller families.

* **Underlying Logic:** Bottom-up clustering where each observation starts in its own cluster, and pairs of clusters are successively merged based on minimum linkage distance until a single tree remains.
* **Linkage Criteria:**
  - **Ward's Linkage (Default):** Minimizes total within-cluster variance increase upon merging: $\Delta \text{ESS}_{AB} = \frac{n_A n_B}{n_A + n_B} \|\mu_A - \mu_B\|^2$.
  - **Complete Linkage:** Maximum pairwise distance between points in clusters $A$ and $B$.
  - **Average Linkage:** Mean pairwise distance between points in clusters $A$ and $B$.

---

#### 2. Density-Based Spatial Clustering (DBSCAN)
> 🍋 **Layman's Analogy:**
> Imagine looking down at Earth from an airplane at night. 
> Where streetlights and houses are packed tightly together, that is a bustling city (**Core Cluster**). Along the edges, quieter suburbs touch the city (**Border Points**).
> A lone lighthouse out in the middle of a dark, empty ocean belongs to no city at all—it is an outlier (**Noise Point, label -1**).
> Unlike other algorithms, DBSCAN doesn't force round circles and automatically spots the weirdly shaped islands while throwing away the lonely noise!

* **Underlying Logic:** Groups points based on spatial density reachability, allowing discovery of arbitrarily shaped clusters and automatic outlier isolation without specifying $k$ in advance.
* **Core Parameters:**
  - $\epsilon$ (`eps`): Radius of neighborhood around point $p$.
  - `min_samples`: Minimum number of points within $\epsilon$-radius for $p$ to be declared a **Core Point**.
* **Point Classifications:**
  - **Core Point:** $|N_\epsilon(p)| \ge \text{MinSamples}$ (neighborhood contains at least `min_samples` points).
  - **Border Point:** $|N_\epsilon(p)| \lt \text{MinSamples}$, but within $\epsilon$ of a core point.
  - **Noise Point (Outlier):** Neither core nor border point; assigned cluster label `-1`.

---

#### 3. K-Means Clustering
> 🍋 **Layman's Analogy:**
> You are hired by a university to place **3 Wi-Fi routers** in a large student hall.
> 1. You drop 3 routers at random locations.
> 2. Each student connects to whichever router is closest to them.
> 3. At the end of the day, you pick up each router and move it to the exact middle (centroid) of the students connected to it.
> 4. You repeat this dance until the routers stop moving! That's K-Means.

* **Underlying Logic:** Partitioning algorithm that iteratively divides $N$ observations into $K$ disjoint clusters, minimizing intra-cluster variance (Within-Cluster Sum of Squares, WCSS).
* **Objective Function (Inertia):**
  $$\text{WCSS} = \sum_{k=1}^K \sum_{x \in C_k} \|x - \mu_k\|^2$$
* **Lloyd's Algorithm Steps:**
  1. Initialize $K$ cluster centroids (using `k-means++` smart seeding).
  2. **Assignment Step:** Assign each point $x$ to the nearest centroid $\mu_k$.
  3. **Update Step:** Recalculate centroids as the center of mass of all assigned points: $\mu_k = \frac{1}{|C_k|} \sum_{x \in C_k} x$.
  4. Repeat until centroid movement falls below tolerance `tol`.

---

#### 4. Association Rule Mining (Apriori & Lift)
> 🍋 **Layman's Analogy:**
> Supermarket detectives analyze grocery receipts to discover: *"What items are bought together?"*
> If someone buys burger patties and burger buns, they are 85% likely to also buy ketchup (**Confidence**).
> **What is Lift?** If people buy ketchup 20% of the time normally, but buy ketchup 80% of the time when they have burgers, the burgers "lift" ketchup sales by 4x ($\text{Lift} = 4.0$). The supermarket uses this trick to place ketchup right beside the meat counter!

* **Underlying Logic:** Discovers interesting relationships, co-occurrences, and associations between items in transactional retail datasets.
* **The Apriori Principle (Anti-Monotonicity):** Any subset of a frequent itemset must also be frequent. If $\{A, B\}$ is infrequent, then $\{A, B, C\}$ cannot be frequent.
* **Evaluation Metrics:**
  - **Support:** Probability of transaction containing $A \cup B$: $\frac{\text{count}(A \cup B)}{N}$.
  - **Confidence:** Conditional probability of purchasing $B$ given $A$: $\frac{\text{Support}(A \cup B)}{\text{Support}(A)}$.
  - **Lift:** Ratio of observed joint support to expected support under independence: $\frac{\text{Confidence}(A \to B)}{\text{Support}(B)}$.

---

#### 5. Dimensionality Reduction (TruncatedSVD vs. t-SNE)
> 🍋 **Layman's Analogy:**
> Imagine you have a 3D clay sculpture of a dragon with 64 tiny details.
> **TruncatedSVD** is like shining a spotlight on the dragon and casting a 2D shadow on the wall. You lose 3D depth, but you capture the main outline quickly.
> **t-SNE** is like peeling the skin off the dragon and pressing it flat onto a table like a world map, carefully stretching it so scales that were next to each other in 3D stay right next to each other on the table!

* **TruncatedSVD:** Linear matrix factorization ($X \approx U_k \Sigma_k V_k^T$) preserving global variance; ideal for sparse data.
* **t-SNE:** Non-linear manifold learning preserving local probabilities via Student-t distributions, minimizing Kullback-Leibler divergence.

---

#### 6. Principal Component Analysis (PCA)
> 🍋 **Layman's Analogy:**
> Imagine you need to take a single 2D photograph of a bicycle.
> - If you take the photo directly from the front, it looks like a skinny straight pole—you can barely tell what it is!
> - If you take the photo from the side, you see the wheels, frame, handlebars, and pedals in full glory.
> **PCA is the mathematical camera operator** that rotates around your high-dimensional data and finds the exact angle that captures the maximum spread and detail in the fewest snapshots.

* **Underlying Logic:** Orthogonal linear transformation projecting data onto axes of maximum variance while eliminating multicollinearity.
* **Explained Variance Ratio:** $\text{EVR}_k = \frac{\lambda_k}{\sum_{j=1}^p \lambda_j}$

---

### Part III: Ensemble Learning

Ensemble learning combines multiple models to achieve far greater accuracy and reliability than any single model alone.

```mermaid
flowchart TD
    E["Ensemble Learning"] --> B["Bagging (Variance Reduction)"]
    E --> BO["Boosting (Bias Reduction)"]
    E --> S["Stacking (Heterogeneous Blending)"]

    B --> B1["BaggingClassifier (Parallel Trees)"]
    B --> B2["RandomForest (Random Subspaces)"]

    BO --> BO1["AdaBoost (Exponential Loss)"]
    BO --> BO2["Gradient Boosting (GBDT)"]
    BO --> BO3["XGBoost (2nd Order Taylor)"]
    BO --> BO4["CatBoost (Oblivious Trees)"]

    S --> S1["Meta-Learner on Cross-Validated Predictions"]
```

#### 1. Bagging (Bootstrap Aggregation)
> 🍋 **Layman's Analogy:**
> **"The Wisdom of the Crowd."** If you ask one person to guess how many jellybeans are in a giant jar, their guess might be way too high or way too low. But if you ask 100 different people and average their guesses, the crazy high guesses cancel out the crazy low guesses, and the group average is astonishingly accurate! That is Bagging.

* **Underlying Logic:** Reduces model **variance** by training multiple independent base learners (deep trees) on different bootstrap subsets (sampling with replacement) and averaging predictions.
* **Variance Reduction:**
  $$\text{Var}(\bar{X}) = \rho \sigma^2 + \frac{1 - \rho}{n} \sigma^2$$
* **Out-of-Bag (OOB) Score:** The $\approx 36.8\%$ of samples omitted from each bootstrap fold act as an internal validation test.

---

#### 2. Boosting (AdaBoost)
> 🍋 **Layman's Analogy:**
> Imagine a student practicing math problems with a smart tutor.
> On Test 1, the student gets questions #3 and #7 wrong.
> For Test 2, the tutor puts giant bright red stars on #3 and #7 and forces the student to spend 80% of their study time on them.
> By repeating this step-by-step, every new test focuses on the specific mistakes made previously until the student masters the entire subject!

* **Underlying Logic:** Sequentially trains weak base learners (decision stumps). Each subsequent model focuses on samples misclassified by previous models by increasing their weights.
* **Sample Weight Update:**
  $$w_{t+1}(i) = \frac{w_t(i) \exp(-\alpha_t y_i h_t(x_i))}{Z_t}$$

---

#### 3. Stacking (Stacked Generalization)
> 🍋 **Layman's Analogy:**
> Imagine consulting a panel of diverse doctors for a tricky diagnosis:
> - Doctor 1 is a Radiologist (Random Forest).
> - Doctor 2 is a Cardiologist (KNN).
> - Doctor 3 is a General Physician (Naïve Bayes).
> Instead of just taking a simple vote, you hire a **Chief Medical Officer (the Meta-Learner)** who reviews all three doctors' opinions. The Chief knows that when blood tests look abnormal, Doctor 2 is usually most reliable, and gives their opinion extra weight to make the final diagnosis!

* **Underlying Logic:** Combines heterogeneous algorithms (e.g. Random Forest, KNN, Naïve Bayes). Level-0 models generate out-of-fold probability predictions, and a Level-1 meta-model (Logistic Regression) learns optimal blending weights.

---

#### 4. Random Forest Classifier
> 🍋 **Layman's Analogy:**
> Imagine a murder mystery game with 100 detectives. If all 100 detectives look at the bloody fingerprint first, they all form the exact same theory and might get tricked together.
> In a **Random Forest**, you blindfold the detectives so each detective only gets to look at 3 random clues (e.g., Detective A only sees shoes and alibis; Detective B only sees phone logs and bank accounts). Because they look at completely different evidence, the forest as a whole cannot be fooled!

* **Underlying Logic:** Decorrelates trees by combining Bagging with the **Random Subspace Method** (evaluating only a random subset of $\sqrt{p}$ features at each split).

---

#### 5. Gradient Boosted Decision Trees (GBDT)
> 🍋 **Layman's Analogy:**
> Imagine playing miniature golf. 
> - Your first putt lands 4 feet short of the hole (that 4-foot distance is your **error / residual**).
> - Your second stroke doesn't start from the beginning; it aims specifically to fix that 4-foot error!
> - Your third stroke fixes the remaining 2-inch error until the ball drops into the cup.
> Each new tree specifically targets and corrects the remaining errors of all previous trees.

* **Underlying Logic:** Fits sequential trees to the **negative gradients (pseudo-residuals)** of the loss function, gradually updating the ensemble with a shrinkage factor (`learning_rate`).

---

#### 6. CatBoost Classifier
> 🍋 **Layman's Analogy:**
> A super-smart robot engine that loves words and categories! Most algorithms panic when they see words like "Toyota", "Ford", or "Blue" and demand you convert them into messy binary columns. CatBoost understands categories naturally and builds perfectly balanced, mirror-image decisions (**symmetric oblivious trees**) that make it blazing fast.

* **Underlying Logic:** Built by Yandex with **Oblivious Trees** (evaluating identical split conditions across all depth nodes) and **Ordered Boosting** to eliminate target leakage.

---

#### 7. XGBoost Classifier (Extreme Gradient Boosting)
> 🍋 **Layman's Analogy:**
> The **Formula 1 racing car** of machine learning. It uses gradient boosting but is engineered with turbochargers (parallel processing) and smart disc brakes (**regularization**). The brakes prevent the car from memorizing the racetrack too closely (overfitting), allowing it to win machine learning competitions around the world!

* **Underlying Logic:** Optimized regularized gradient boosting using a second-order Taylor expansion with both first-order gradients ($g_i$) and second-order Hessians ($h_i$).

---

### Part IV: Deep Learning & Neural Networks

Deep Learning models are hierarchical feature extractors composed of stacked layers of parameterized matrix operations and non-linear transformations.

```mermaid
flowchart TD
    DL["Deep Learning Paradigms"] --> FFN["Feedforward (MLP)"]
    DL --> SPATIAL["Spatial (CNN)"]
    DL --> SEQUENTIAL["Sequential (RNN / LSTM)"]
    DL --> PROD["Production Pipelines"]

    FFN --> FFN1["Perceptron & Deep MLP (ReLU, Dropout, Adam)"]
    SPATIAL --> CNN1["Convolution, Pooling & Feature Hierarchies"]
    SEQUENTIAL --> RNN1["Vanilla RNN (Hidden State Recurrence)"]
    SEQUENTIAL --> LSTM1["LSTM (Gated Cell State Highway)"]
    PROD --> PROD1["Production Pipelines (BatchNorm, Augmentation, Schedulers, Checkpointing)"]
```

#### 0. Framework Foundations & Tabular Starter Pipeline (Section 0 & Section 1)
Both [`NeuralNetworks_PyTorch.ipynb`](./NeuralNetworks_PyTorch.ipynb) and [`NeuralNetworks_TensorFlow.ipynb`](./NeuralNetworks_TensorFlow.ipynb) begin with hands-on **Section 0** component labs (Tensor creation/broadcasting, Linear Algebra ops, Autodiff via `torch.autograd` vs. `tf.GradientTape` / `@tf.function`, `Dataset`/`DataLoader` vs. `tf.data.Dataset`, `nn.Module` vs. Keras `Sequential`/`Functional`/`Subclassing` APIs) before assembling a complete first tabular neural network classifier in **Section 1** on Scikit-Learn's Breast Cancer Wisconsin dataset.

#### 1. Basics of Neural Networks (Perceptron & Deep MLP)
> 🍋 **Layman's Analogy:**
> Imagine an orchestra where musicians are seated in rows. The front row (input layer) hears the conductor's cue. Each musician plays a note and adjusts their volume based on how loud their neighbor was playing (weights). The musicians in the middle rows (hidden layers) combine what they hear from the row ahead, blend the harmonies, and pass it back. The back row (output layer) produces the final grand chord. When the audience applauds or winces (the loss function), a critic walks backward through the orchestra (**backpropagation**), tapping individual musicians on the shoulder to tell them: *"Play a little softer next time,"* or *"Louder on that beat!"*

* **Underlying Logic:** A universal function approximator mapping input $\mathbf{x}$ to target $\hat{y}$ via compositions of parameterized linear projections and non-linear activations:
  $$z = \sum_{i=1}^n w_i x_i + b = \mathbf{w}^T \mathbf{x} + b, \quad a = \sigma(z)$$
* **Core Activation Functions:**
  - **Sigmoid:** $\sigma(z) = \frac{1}{1 + e^{-z}} \in (0, 1)$ — Maps outputs to probabilities; prone to gradient saturation when $|z|$ is large.
  - **ReLU (Rectified Linear Unit):** $\text{ReLU}(z) = \max(0, z)$ — Standard hidden activation avoiding vanishing gradients for positive inputs.
  - **Softmax:** $\text{Softmax}(z_k) = \frac{e^{z_k}}{\sum_{j=1}^C e^{z_j}}$ — Converts unconstrained logits into valid probability distributions over $C$ classes.
* **Loss Function (Categorical Cross-Entropy):**
  $$\mathcal{L} = -\sum_{c=1}^C y_c \log(\hat{y}_c)$$
* **🔬 Deep Layer Internals:**
  - **Linear / Dense Layer:** Forward transformation $\mathbf{Y} = \mathbf{X}\mathbf{W}^T + \mathbf{b}$. Parameter count: $D_{out} \times (D_{in} + 1)$. Initialized via He/Kaiming uniform or Xavier normal to preserve variance across depth.
  - **Backpropagation & Autodiff:** Gradients are calculated via the chain rule ($\frac{\partial \mathcal{L}}{\partial w_{ij}} = \delta_i \cdot x_j$). PyTorch constructs dynamic Directed Acyclic Graphs (DAGs) traversed via `loss.backward()`, while TensorFlow records operations on a `tf.GradientTape`.
  - **Dropout Regularization:** Randomly zeroes activations with probability $p$ and scales survivors by $\frac{1}{1-p}$ (inverted dropout), forcing neurons to learn redundant representations without co-dependency.
  - **Adam Optimizer:** Maintains exponentially decaying first moments ($m_t$, momentum) and second moments ($v_t$, adaptive scaling) to update parameters: $\theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{\hat{v}_t} + \epsilon} \hat{m}_t$.

---

#### 2. Convolutional Neural Networks (CNN)
> 🍋 **Layman's Analogy:**
> Imagine inspecting a giant museum painting with a magnifying glass. You don't try to swallow the entire wall in one glance. You slide your small circular lens (the **convolution filter**) row by row. At each spot, your magnifying glass checks for tiny brushstrokes: vertical lines, curves, corners. Later layers combine those small brushstroke detections into larger shapes (eyes, wheels, doors), and the final layer determines whether the painting is a portrait or a landscape!

* **Underlying Logic:** Preserves 2D grid topology and spatial correlation in images via local receptive fields, weight sharing, and spatial pooling.
* **Mathematical Formulation (2D Discrete Cross-Correlation):**
  $$\text{Output}(i, j, k) = \mathbf{b}_k + \sum_{c=1}^{C_{in}} \sum_{m} \sum_{n} \mathbf{X}(i \cdot S + m, j \cdot S + n, c) \cdot \mathbf{W}(m, n, c, k)$$
* **Spatial Output Sizing:**
  $$H_{out} = \left\lfloor \frac{H_{in} - K_h + 2P}{S} \right\rfloor + 1, \quad W_{out} = \left\lfloor \frac{W_{in} - K_w + 2P}{S} \right\rfloor + 1$$
* **🔬 Deep Layer Internals:**
  - **Parameter Efficiency:** A filter with $C_{in}=1, C_{out}=32, K=3\times3$ has only $32 \times (1 \times 9 + 1) = 320$ parameters, versus millions in a flattened dense layer.
  - **Max Pooling:** Computes $\max$ over non-overlapping windows (typically $2 \times 2$), halving height and width ($28 \times 28 \to 14 \times 14$) without learnable weights to confer translational invariance.

---

#### 3. Recurrent Neural Networks (RNN)
> 🍋 **Layman's Analogy:**
> Imagine reading a suspense mystery novel. As you read word by word, you don't memorize every single past letter. Instead, you keep a running mental summary in your head: *"The detective just found a muddy footprint."* When you read the next word, you update your mental summary. The **hidden state** is that running mental summary!

* **Underlying Logic:** Models temporal dependencies across sequential tokens by maintaining an evolving internal hidden state vector $\mathbf{h}_t$.
* **Mathematical Formulation:**
  $$\mathbf{h}_t = \tanh(\mathbf{W}_{xh} \mathbf{x}_t + \mathbf{W}_{hh} \mathbf{h}_{t-1} + \mathbf{b})$$
* **🔬 Deep Layer Internals:**
  - **Embedding Layer:** High-cardinality discrete token IDs ($w_t \in [0, V-1]$) are transformed into continuous semantic vectors via lookup matrix $\mathbf{E} \in \mathbb{R}^{V \times D}$: $\mathbf{x}_t = \mathbf{E}[w_t, :]$.
  - **The Vanishing / Exploding Gradient Flaw:** During Backpropagation Through Time (BPTT), repeated matrix multiplications by $\mathbf{W}_{hh}^T$ cause error gradients to decay exponentially ($\|\mathbf{W}_{hh}\| < 1$) or explode ($\|\mathbf{W}_{hh}\| > 1$), preventing standard RNNs from learning dependencies beyond 5–10 timesteps.

---

#### 4. Long Short-Term Memory Networks (LSTM)
> 🍋 **Layman's Analogy:**
> Think of an LSTM as a student studying for a history exam with a digital notebook.
> - The **Forget Gate** is the backspace key: it deletes outdated information (like a rumor that was proven false).
> - The **Input Gate** is the copy-paste tool: when the teacher says *"This will be on the final exam,"* it saves those key facts into the notebook.
> - The **Cell State** is the notebook itself — safely carrying important memories across all chapters.
> - The **Output Gate** is the student answering a specific quiz question based on what's currently in their notes.

* **Underlying Logic:** Solves the vanishing gradient problem via an additive, unconstrained **Cell State Highway** ($\mathbf{C}_t$) governed by three non-linear multiplicative gates.
* **The Four Gating Formulations:**
  1. **Forget Gate:** $\mathbf{f}_t = \sigma(\mathbf{W}_f \mathbf{x}_t + \mathbf{U}_f \mathbf{h}_{t-1} + \mathbf{b}_f) \in [0, 1]$ (what to erase).
  2. **Input Gate:** $\mathbf{i}_t = \sigma(\mathbf{W}_i \mathbf{x}_t + \mathbf{U}_i \mathbf{h}_{t-1} + \mathbf{b}_i)$ & candidate $\tilde{\mathbf{C}}_t = \tanh(\mathbf{W}_c \mathbf{x}_t + \mathbf{U}_c \mathbf{h}_{t-1} + \mathbf{b}_c)$ (what to store).
  3. **Cell State Update:** $\mathbf{C}_t = \mathbf{f}_t \odot \mathbf{C}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{C}}_t$ (additive gradient flow).
  4. **Output Gate:** $\mathbf{o}_t = \sigma(\mathbf{W}_o \mathbf{x}_t + \mathbf{U}_o \mathbf{h}_{t-1} + \mathbf{b}_o), \quad \mathbf{h}_t = \mathbf{o}_t \odot \tanh(\mathbf{C}_t)$.
* **Bidirectional LSTM:** Processes sequences both left-to-right ($\overrightarrow{\mathbf{h}}_t$) and right-to-left ($\overleftarrow{\mathbf{h}}_t$), concatenating representations for complete contextual awareness.

---

#### 5. Practical Deep Learning Pipelines (BatchNorm, Augmentation & Scheduling)
> 🍋 **Layman's Analogy:**
> Building a production-grade neural network is like preparing a gourmet feast:
> - You need **quality ingredients** prepped properly (**Data Augmentation**: rotating and flipping pictures so the model doesn't just memorize one exact angle).
> - You need **temperature control** (**Batch Normalization**: keeping numbers from getting too wild or cold).
> - You need to **lower the flame** as the sauce simmers (**Learning Rate Scheduling**: taking smaller, gentler steps as the model nears perfection).
> - You save the best tasting batch in the fridge (**Model Checkpointing**: saving the best weights automatically).

* **Underlying Logic:** Combines data augmentation, normalization layers, adaptive learning rate schedules, and validation checkpointing for robust real-world generalization.
* **🔬 Deep Layer Internals:**
  - **Batch Normalization (`BatchNorm`):** Normalizes activations per mini-batch: $\hat{x}_i = \frac{x_i - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}$, followed by learnable affine scaling and shifting: $y_i = \gamma \hat{x}_i + \beta$. Eliminates internal covariate shift, enables higher learning rates, and acts as mild regularizer.
  - **In-Graph Data Augmentation:** Random crops, horizontal flips, and color jitters artificially expand training diversity, forcing models to learn invariant features rather than memorizing pixel coordinates.
  - **Learning Rate Scheduling:** Decays learning rates over time (e.g., `StepLR` or `ReduceLROnPlateau`), stabilizing optimization as parameters approach local minima.
  - **Automated Checkpointing:** Tracks validation accuracy and serializes optimal parameter weights (`.pt` or `.keras`), preventing post-training overfitting degradation.

---

#### 6. Architecture Selection Matrix & Framework Comparison

| Dimension | Multi-Layer Perceptron (MLP) | Convolutional Neural Network (CNN) | Recurrent Neural Network (RNN) | Long Short-Term Memory (LSTM) |
|:---|:---|:---|:---|:---|
| **Primary Domain** | Tabular records, independent vectors | Images, video, 2D/3D grid topologies | Short sequential sequences ($T < 10$) | Long-range text & temporal series |
| **Input Tensor Shape**| 1D Flattened $(B, D)$ | 4D Tensors $(B, C, H, W)$ or $(B, H, W, C)$| Sequential $(B, T, D)$ | Sequential $(B, T, D)$ |
| **Core Operation** | Fully connected $\mathbf{W}\mathbf{x} + \mathbf{b}$ | 2D Cross-correlation & pooling | Hidden recurrence $\mathbf{W}_{hh}\mathbf{h}_{t-1}$ | Gated additive cell highway |
| **Spatial Awareness** | ❌ None (destroys pixel coordinates) | ✅ Translation invariant, local filters | ❌ None | ❌ None |
| **Temporal Memory** | ❌ None | ❌ None | ⚠️ Short-range only | ✅ Long-range gated memory |
| **Vanishing Gradients**| Moderate (mitigated by ReLU) | Low (mitigated by BatchNorm/ResNet) | ❌ Critical flaw | ✅ Mitigated by additive cell updates |
| **Parameter Efficiency**| Low (dense all-to-all weights) | High (shared convolutional filters) | Moderate | Higher (4 internal gates per unit) |

##### Framework Paradigms: PyTorch vs. TensorFlow / Keras

| Feature | PyTorch (`torch`) | TensorFlow / Keras (`tf.keras`) |
|:---|:---|:---|
| **Model Creation** | Object-oriented `nn.Module` subclassing with explicit `forward()` method | Declarative `keras.Sequential` or Functional API (`keras.Model`) |
| **Training Execution** | Explicit manual loop: `zero_grad()` $\to$ `backward()` $\to$ `step()` | Automated compilation: `model.compile()` and `model.fit()` |
| **Hardware Management** | Explicit tensor/model device movement via `.to(device)` | Automatic GPU placement and memory allocation |
| **Inference Mode** | Explicit `model.eval()` mode with `torch.no_grad()` context manager | Handled automatically inside `model.predict()` and `model.evaluate()` |
| **Extensibility & Debugging**| Native Python debugging (`pdb`, print statements), dynamic graph | Built-in callbacks (`EarlyStopping`, `ModelCheckpoint`), deployment graph |

---

### Part V: High-Performance Inference & Edge Deployment (OpenVINO)

Modern High Performance Computing (HPC) and production AI require separating the computational demands of **Training** from the latency- and throughput-critical demands of **Inference**.

```mermaid
flowchart LR
    A["Trained Model (PyTorch / TF)"] --> B["OpenVINO Model Optimizer"]
    B --> C["Intermediate Representation (IR: .xml + .bin)"]
    C --> D["NNCF Quantization (FP32 -> INT8)"]
    D --> E["Inference Engine (ov.Core)"]
    E --> F["Hardware Execution (CPU / iGPU / Arc / NPU)"]
```

#### 1. Training vs. High-Performance Inference
> 🍋 **Layman's Analogy:**
> **The Blueprint Design Studio vs. The Automated Assembly Line:**
> In the architectural design studio (**Training**), engineers use heavy drafting tables, test miniature models, erase mistakes, redraw lines, and use tons of paper (**Backpropagation & Gradients**). It is slow, expensive, and requires giant supercomputers with massive VRAM.
> Once the sports car blueprint is finalized, we don't bring the architects or their heavy drafting tables to the racetrack. We send the clean blueprint to an automated assembly line (**Inference Engine**). The factory doesn't question the design; it stamps out finished parts at lightning speed using the leanest, fastest robotic tools possible!

* **Training Constraints:** Dynamic backpropagation graph, gradient accumulation buffers, optimizer states (Adam $m_t, v_t$), non-deterministic data augmentation, high-precision floating point (FP32/BF16).
* **Inference Constraints:** Forward-pass only, deterministic arithmetic, strict latency service level agreements (e.g. $<10\,\text{ms}$), maximum throughput (Frames Per Second / FPS), strict memory footprint and power/watt envelope.

---

#### 2. OpenVINO™ Toolkit Architecture & Intermediate Representation (IR)
> 🍋 **Layman's Analogy:**
> **The Vacuum-Sealed Suitcase:**
> When you buy a pair of shoes at the mall, they come with bulky cardboard boxes, plastic wrappers, price tags, and receipt paper. If you try to pack 5 pairs of shoes into your travel suitcase with all that trash, your bag won't close!
> OpenVINO acts as a vacuum sealer: it strips away the training tags, cuts out the unused branches (**Dead Code Elimination**), and compresses everything into two lean files:
> 1. `.xml`: The structural skeleton (what connects to what).
> 2. `.bin`: The exact numerical weights packed tightly in binary.

* **Underlying Logic:** Decouples framework-specific runtimes (PyTorch, TensorFlow, ONNX) into a hardware-agnostic, statically optimized **Intermediate Representation (IR)**.
* **Graph Optimizations Applied Automatically:**
  - **Dead Code & Training Node Elimination:** Strips out `Dropout`, `Identity`, and loss calculation layers.
  - **Constant Folding:** Pre-computes static arithmetic operations at compile time so the runtime CPU/GPU does not perform repetitive calculations.

---

#### 3. Deep Kernel & Operator Fusion
> 🍋 **Layman's Analogy:**
> **The Fast-Food Drive-Through Combo Meal:**
> Imagine ordering lunch: you order a burger, walk back to your car, eat it; then walk back into the restaurant for fries, walk back to your car, eat them; then walk in a third time for a soda. You spent 90% of your time walking back and forth between your car and the counter (**Memory Bandwidth Bottleneck**)!
> **Layer Fusion** is the kitchen packing the burger, fries, and drink into a single combo box. The worker hands it to you in one uninterrupted motion (**Single Fused GPU/CPU Kernel**), eliminating memory round-trips!

* **Mathematical Mechanism:**
  Standard execution performs three memory read/write cycles for a Conv block:
  $$\mathbf{X}_1 = \text{Conv2D}(\mathbf{X}), \quad \mathbf{X}_2 = \text{BatchNorm}(\mathbf{X}_1), \quad \mathbf{X}_3 = \text{ReLU}(\mathbf{X}_2)$$
  OpenVINO fuses the batch normalization scaling ($\gamma$) and bias ($\beta$) directly into the convolutional filter weights ($W$) and bias ($b$):
  $$W_{\text{fused}} = \frac{\gamma}{\sqrt{\sigma_B^2 + \epsilon}} W, \quad b_{\text{fused}} = \frac{\gamma}{\sqrt{\sigma_B^2 + \epsilon}} (b - \mu_B) + \beta$$
  The activation function $\max(0, \cdot)$ is appended directly to the output register, reducing DRAM accesses from $3\times$ to $1\times$.

---

#### 4. Post-Training Quantization (NNCF: FP32 $\to$ INT8)
> 🍋 **Layman's Analogy:**
> **The Ultra-High Definition Oil Painting vs. The Pocket Print:**
> An FP32 number uses 32 bits (4.2 billion possible numbers) to record every tiny decimal like $0.184729184$. It is like using a microscope to paint an apple.
> An INT8 number uses just 8 bits (256 integer steps, from $-128$ to $+127$). By mapping the range of values onto a simple 256-rung ladder, the model takes up **$75\%$ less storage**, fits into CPU/GPU cache, and vector processors (like Intel AVX-512 VNNI or AMX) can calculate **four calculations in the time it used to take for one!**

* **Mathematical Formulation (Affine Uniform Quantization):**
  $$q = \text{clamp}\left( \left\lfloor \frac{r}{S} \right\rceil + Z, \; q_{\min}, \; q_{\max} \right)$$
  Where:
  - $r \in \mathbb{R}$ is the original real floating-point value.
  - $S$ is the positive real **Scale Factor**: $S = \frac{r_{\max} - r_{\min}}{q_{\max} - q_{\min}}$.
  - $Z$ is the integer **Zero-Point**: $Z = \text{round}\left( -\frac{r_{\min}}{S} \right) + q_{\min}$.
  - Dequantization approximation: $\tilde{r} = S \cdot (q - Z)$.
* **NNCF (Neural Network Compression Framework):** Samples a representative unlabelled calibration dataset to calculate layer-by-layer dynamic ranges without needing full retraining or labeled datasets.

---

#### 5. Asynchronous Multi-Stream Pipelines & Queue Execution
> 🍋 **Layman's Analogy:**
> **The Master Chef's 4-Burner Stove:**
> If a cook prepares a meal synchronously: they put Pan 1 on Burner 1, stand still with their hands folded for 5 minutes until it cooks, remove it, and only then start prepping Pan 2. Three burners sit completely freezing!
> With an **AsyncInferQueue**, the cook puts Pan 1 on Burner 1, immediately drops Pan 2 on Burner 2, toasts bread on Burner 3, and chops garnish while waiting for callbacks. The hardware accelerators stay saturated at $100\%$ efficiency!

* **Synchronous vs. Asynchronous Inference:**
  - `infer()`: Blocking execution; the CPU thread halts until the tensor finishes processing.
  - `AsyncInferQueue`: Non-blocking multi-threaded dispatcher. Dispatches inference requests across multiple execution streams (`ov.streams`) while the host thread handles video decoding, image resizing, or downstream business logic.

---

#### 6. HPC Hardware Bounds: The Roofline Model
* **The Roofline Formula:**
  $$\text{Attainable Performance (GFLOP/s)} = \min\left( \text{Peak Compute Performance}, \; \text{Operational Intensity} \times \text{Memory Bandwidth} \right)$$
* **Operational Intensity:** FLOPs per Byte transferred from memory ($\frac{\text{FLOPs}}{\text{Byte}}$).
* When a model is **Memory-Bound** (low intensity, e.g. batch size 1 or RNNs), quantizing to INT8 cuts memory bandwidth in half or a quarter, directly accelerating inference. When **Compute-Bound** (large convolutions or large batch sizes), INT8 hardware instructions (VNNI, AMX) quadruple the compute ceiling.

#### 7. Dynamic Shapes, Performance Hints & Multi-Device Execution (12-Module OpenVINO Curriculum)
Covered in depth with interactive labs and exam drills in [`OpenVINO_Learning_and_MCQ_Preparation.ipynb`](./OpenVINO_Learning_and_MCQ_Preparation.ipynb):
* **Dynamic Reshaping & Layouts:** Setting flexible batch/spatial bounds via `ov.PartialShape`, `ov.Dimension`, `.reshape()`, and `ov.set_batch()`, alongside `NCHW` (PyTorch default) vs. `NHWC` (TensorFlow/Image sensor default) conversion inside `PrePostProcessor`.
* **Performance Hints & Model Caching:** Selecting `ov.properties.hint.PerformanceMode.LATENCY` (minimizes per-request delay) vs. `THROUGHPUT` (maximizes concurrent streams/FPS), plus `cache_dir` to skip repeated JIT device compilation across restarts.
* **Heterogeneous & Virtual Devices:** Routing graphs automatically via `AUTO`, load-balancing across accelerators with `MULTI` / `CUMULATIVE_THROUGHPUT`, or partitioning fallback operators across hardware with `HETERO`.

---

### Part VI: Production ML & DL Model Serving (Flask, WSGI & Observability)

> 🍋 **Layman's Analogy:**
> **Training in a Notebook vs. Running a 24/7 Restaurant Kitchen:**
> Experimenting in a Jupyter notebook is like testing recipes at home in your own kitchen—you cook one dish at a time, wait for the oven to warm up, and tweak spices by hand.
> Serving models in production via **Flask** is running a commercial restaurant counter: the ovens are **already pre-heated at startup** (Startup Singleton `ModelRegistry` + warmup), incoming orders must pass strict allergy and menu checks before reaching the stove (JSON schema & `NaN` validation), multiple skilled chefs serve simultaneous tables safely (Waitress thread pools / Gunicorn worker processes + `torch.inference_mode()`), slow catering orders get a claim ticket instead of blocking the checkout line (`202 Accepted` async jobs), and health inspectors continuously monitor food freshness and ticket times (`/healthz`, `/readyz`, `/v1/tabular/drift`, Prometheus `/metrics`).

```mermaid
flowchart LR
    C["Client Request (JSON / Image)"] --> V["Schema & Safety Guards (400 / 413 / 415 / 422)"]
    V --> L["LRU Prediction Cache (Canonical Key Hash)"]
    L -->|Miss| R["Startup Singleton ModelRegistry (torch.inference_mode / sklearn Pipeline)"]
    R --> O["Response + X-Request-ID + Structured Log + /metrics"]
    L -->|Hit| O
```

#### 1. Application Factory, Startup Singleton & Thread Safety
* **Application Factory (`create_app`):** Encapsulates configuration (`ProductionConfig`, `DevelopmentConfig`, `TestingConfig`), dependency initialization, and `Blueprint` registration cleanly without global import side effects—making `app.test_client()` and multi-environment deployment reproducible.
* **Startup Singleton vs. Per-Request Anti-Pattern:** Loading multi-megabyte `.joblib` or `.pt` weights inside a request handler adds severe disk I/O and memory churn per API call. `ModelRegistry.load_and_warmup()` loads artifacts once at boot, verifies SHA-256 digests against `metadata.json`, runs dummy warmup passes, and exposes readiness via `/readyz` (`200` vs. `503`).
* **Concurrency & RCE Guards:** Deep learning inference runs strictly under `with torch.inference_mode():`, boolean/`NaN`/`Inf` tabular values and unexpected JSON keys return deterministic `422 ValidationError` responses, and multipart image endpoints enforce `MAX_CONTENT_LENGTH` and `Image.MAX_IMAGE_PIXELS` bounds to stop memory/decompression bomb attacks.

#### 2. Production WSGI Servers (Waitress & Gunicorn) & Scaling
* **Development Reloader Trap:** Flask's built-in development server is single-purpose and its auto-reloader (`--reload`) spawns a child process—loading heavy ML/DL models twice and exhausting RAM.
* **Waitress (Windows/Cross-Platform):** Pure-Python multi-threaded WSGI server (`waitress-serve --call app:create_app`), matching `app.py --mode serve --server waitress --threads 4`. Works cleanly with thread-safe C-extensions (NumPy, PyTorch, Scikit-Learn) that release the GIL during matrix math.
* **Gunicorn (Linux/Container):** Pre-fork multi-process WSGI server (`gunicorn -w 2 --preload "app:create_app()"`). Passing `--preload` loads shared model weights once in the master process before forking workers so OS Copy-on-Write (`CoW`) reduces total RAM footprint.
* **Non-Blocking Async Queues:** Heavy batch jobs return HTTP `202 Accepted` from `POST /v1/jobs` with a polling handle (`GET /v1/jobs/<job_id>`) while background threads process work asynchronously.

#### 3. Drift Detection & SRE Observability
* **Population Stability Index ($\text{PSI}$):** Measures covariate distribution shift between baseline training quantiles ($E_i$) and live production inputs ($A_i$):
  $$\text{PSI} = \sum_{i=1}^B (A_i - E_i) \cdot \ln\left(\frac{A_i}{E_i}\right)$$
  Combined in `POST /v1/tabular/drift` with a two-sample **Kolmogorov–Smirnov (`ks_2samp`)** hypothesis test.
* **Golden Signals & Tracing:** `app.py` attaches `X-Request-ID` headers to every response, emits structured JSON logs with SHA-256 input prefixes and latency/confidence metadata, and exposes Prometheus-compatible `http_requests_total` counters and `inference_latency_ms_bucket` histograms at `GET /metrics`.

---

## 📚 Exhaustive API, Function & Module Reference

### 1. Estimators & Machine Learning Models

| Class / Function | Module | Key Parameters & Defaults | Inner Logic & Practical Purpose |
|:---|:---|:---|:---|
| `LinearRegression` | `sklearn.linear_model` | `fit_intercept=True` | Computes analytical OLS coefficients via LAPACK SVD decomposition. |
| `LogisticRegression` | `sklearn.linear_model` | `C=1.0`, `solver='lbfgs'`, `max_iter=1000` | Regularized binary/multinomial logistic regression; $C$ is inverse regularization strength ($1/\lambda$). |
| `DecisionTreeClassifier` | `sklearn.tree` | `criterion='gini'|'entropy'`, `max_depth=None`, `min_samples_split=2` | Recursive binary partitioning tree using CART; setting `max_depth` controls overfitting. |
| `GaussianNB` | `sklearn.naive_bayes` | `var_smoothing=1e-9` | Fits continuous Gaussian distributions per class; `var_smoothing` stabilizes zero-variance features. |
| `MultinomialNB` | `sklearn.naive_bayes` | `alpha=1.0` | Models discrete feature counts; `alpha` is Laplace smoothing parameter. |
| `BernoulliNB` | `sklearn.naive_bayes` | `binarize=0.0`, `alpha=1.0` | Models boolean indicators; values $> \text{binarize}$ mapped to 1. |
| `AgglomerativeClustering` | `sklearn.cluster` | `n_clusters=3`, `linkage='ward'` | Bottom-up hierarchical tree builder using Ward minimum variance criteria. |
| `DBSCAN` | `sklearn.cluster` | `eps=0.5`, `min_samples=5`, `metric='euclidean'` | Density clustering identifying cores, borders, and noise points (`-1`). |
| `KMeans` | `sklearn.cluster` | `n_clusters=3`, `init='k-means++'`, `n_init=10` | Lloyd's partitioning algorithm minimizing WCSS inertia. |
| `TruncatedSVD` | `sklearn.decomposition` | `n_components=2`, `random_state=42` | Fast low-rank linear matrix factorization without matrix centering. |
| `TSNE` | `sklearn.manifold` | `n_components=2`, `perplexity=30.0`, `random_state=42` | Non-linear manifold learning preserving local probabilities via KL-divergence. |
| `PCA` | `sklearn.decomposition` | `n_components=2`, `random_state=42` | Eigendecomposition of covariance matrix into orthogonal variance vectors. |
| `BaggingClassifier` | `sklearn.ensemble` | `estimator=DecisionTreeClassifier()`, `n_estimators=100`, `oob_score=True` | Parallel ensemble averaging bootstrapped base learners to slash variance. |
| `AdaBoostClassifier` | `sklearn.ensemble` | `estimator=DecisionTreeClassifier(max_depth=1)`, `n_estimators=100`, `learning_rate=0.5` | Sequential sample-weighted boosting using decision stumps. |
| `StackingClassifier` | `sklearn.ensemble` | `estimators=[...]`, `final_estimator=LogisticRegression()`, `cv=5` | Blends predictions from diverse base models into a level-1 meta-estimator. |
| `RandomForestClassifier` | `sklearn.ensemble` | `n_estimators=100`, `max_features='sqrt'`, `oob_score=True`, `n_jobs=-1` | Forest of decorrelated decision trees using random feature subspaces. |
| `GradientBoostingClassifier`| `sklearn.ensemble` | `n_estimators=100`, `learning_rate=0.1`, `max_depth=3`, `subsample=0.8` | Sequential gradient descent fitting trees to loss pseudo-residuals. |
| `CatBoostClassifier` | `catboost` | `iterations=100`, `learning_rate=0.1`, `depth=4`, `verbose=0` | Oblivious symmetric trees with native categorical handling and ordered boosting. |
| `XGBClassifier` | `xgboost` | `n_estimators=100`, `learning_rate=0.1`, `max_depth=4`, `eval_metric='logloss'` | Regularized gradient boosting leveraging 2nd-order Taylor expansions. |

### 2. Preprocessing & Feature Transformers

| Class / Function | Module | Key Parameters & Logic |
|:---|:---|:---|
| `train_test_split` | `sklearn.model_selection` | `test_size=0.25`, `stratify=y`, `random_state=42`. Partitions arrays into training and testing sets while preserving class balance. |
| `StandardScaler` | `sklearn.preprocessing` | Centers features to mean $\mu = 0$ and unit variance $\sigma = 1$: $z = \frac{x - \mu}{\sigma}$. Essential for distance-based models (KNN, PCA, SVM). |
| `MinMaxScaler` | `sklearn.preprocessing` | Rescales data to range $[0, 1]$: $x_{\text{scaled}} = \frac{x - x_{\min}}{x_{\max} - x_{\min}}$. Necessary for non-negative models like `MultinomialNB`. |
| `Binarizer` | `sklearn.preprocessing` | `threshold=0.0`. Maps continuous features to binary values ($1$ if $> \text{threshold}$, else $0$). Required for `BernoulliNB`. |
| `PolynomialFeatures` | `sklearn.preprocessing` | `degree=2`, `include_bias=False`. Computes interaction terms and polynomial powers ($x_1^2, x_1 x_2, x_2^2$). |
| `make_pipeline` | `sklearn.pipeline` | Chains transformers and an estimator into a single atomic scikit-learn interface, preventing data leakage during cross-validation. |
| `TransactionEncoder` | `mlxtend.preprocessing` | Transforms nested transaction lists into a boolean one-hot encoded matrix for frequent itemset mining. |
| `apriori` | `mlxtend.frequent_patterns` | `min_support=0.3`, `use_colnames=True`. Generates frequent itemsets satisfying minimum support thresholds. |
| `association_rules` | `mlxtend.frequent_patterns` | `metric='lift'`, `min_threshold=1.0`. Extracts association rules $(A \to B)$ and computes Support, Confidence, and Lift. |

### 3. Evaluation Metrics & Diagnostics

| Class / Function | Module | Usage & Meaning |
|:---|:---|:---|
| `accuracy_score` | `sklearn.metrics` | Fraction of correct classifications: $\frac{TP + TN}{N}$. |
| `classification_report` | `sklearn.metrics` | Formatted summary of Precision, Recall, F1-Score, and Support across each class. |
| `confusion_matrix` | `sklearn.metrics` | Matrix displaying raw counts of True Positives, False Positives, True Negatives, and False Negatives. |
| `ConfusionMatrixDisplay`| `sklearn.metrics` | Visualizes the confusion matrix as a Seaborn-style annotated heatmap. |
| `roc_curve`, `auc` | `sklearn.metrics` | Computes True Positive Rate vs. False Positive Rate across all thresholds; Area Under Curve measures discriminative ability. |
| `mean_squared_error` | `sklearn.metrics` | $\text{MSE} = \frac{1}{n} \sum (y_i - \hat{y}_i)^2$. Penalizes large regression errors quadratically. |
| `r2_score` | `sklearn.metrics` | $R^2 = 1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$. Proportion of variance explained by the model ($1.0$ is perfect). |
| `silhouette_score` | `sklearn.metrics` | Measures cluster separation and cohesion ($s \in [-1, 1]$; values $> 0.5$ indicate well-defined clusters). |
| `davies_bouldin_score`| `sklearn.metrics` | Average similarity measure between each cluster and its most similar one (lower values indicate better clustering). |
| `calinski_harabasz_score`| `sklearn.metrics` | Variance Ratio Criterion: ratio of between-cluster dispersion to within-cluster dispersion (higher is better). |
| `log_loss` | `sklearn.metrics` | Multi-class cross-entropy loss evaluating probabilistic calibration. |

### 4. Deep Learning Frameworks (PyTorch & TensorFlow / Keras)

| Class / Function | Module / Framework | Key Parameters & Defaults | Inner Logic & Practical Purpose |
|:---|:---|:---|:---|
| `torch.nn.Linear` | `torch.nn` (PyTorch) | `in_features`, `out_features`, `bias=True` | Fully connected affine linear projection: $\mathbf{Y} = \mathbf{X}\mathbf{W}^T + \mathbf{b}$. |
| `torch.nn.Conv2d` | `torch.nn` (PyTorch) | `in_channels`, `out_channels`, `kernel_size`, `padding=0`, `stride=1` | 2D spatial cross-correlation convolution producing hierarchical feature maps. |
| `torch.nn.MaxPool2d` | `torch.nn` (PyTorch) | `kernel_size=2`, `stride=2` | Spatial downsampling extracting max window values without learnable parameters. |
| `torch.nn.BatchNorm2d`| `torch.nn` (PyTorch) | `num_features`, `eps=1e-5`, `momentum=0.1` | Normalizes mini-batch channel activations with learnable affine parameters $\gamma, \beta$. |
| `torch.nn.Dropout` | `torch.nn` (PyTorch) | `p=0.5` | Regularization randomly zeroing neurons and scaling survivors by $\frac{1}{1-p}$ during training. |
| `torch.nn.Embedding` | `torch.nn` (PyTorch) | `num_embeddings`, `embedding_dim`, `padding_idx=None` | Discrete integer token lookup table mapping word IDs into dense semantic vectors. |
| `torch.nn.RNN` | `torch.nn` (PyTorch) | `input_size`, `hidden_size`, `batch_first=True` | Vanilla recurrent network maintaining hidden state transitions across sequence steps. |
| `torch.nn.LSTM` | `torch.nn` (PyTorch) | `input_size`, `hidden_size`, `batch_first=True`, `bidirectional=True` | 3-gate long short-term memory recurrent layer with additive cell state gradient highway. |
| `torch.nn.CrossEntropyLoss` | `torch.nn` (PyTorch) | `reduction='mean'` | Combines `LogSoftmax` and `NLLLoss` for stable multi-class probability optimization. |
| `torch.optim.Adam` | `torch.optim` (PyTorch)| `lr=0.001`, `betas=(0.9, 0.999)`, `weight_decay=0` | Adaptive moment optimizer tracking first ($m_t$) and second ($v_t$) gradient moments. |
| `torch.utils.data.DataLoader` | `torch.utils.data` (PyTorch) | `dataset`, `batch_size=64`, `shuffle=True`, `num_workers=0` | Multithreaded mini-batch iterator, data shuffler, and tensor batcher. |
| `tf.keras.Sequential` | `tensorflow.keras` | `layers=[]` | High-level linear container chaining layers in sequential execution order. |
| `tf.keras.layers.Dense`| `tensorflow.keras.layers` | `units`, `activation=None`, `use_bias=True` | Fully connected layer with integrated activation function and bias. |
| `tf.keras.layers.Conv2D`| `tensorflow.keras.layers`| `filters`, `kernel_size=(3,3)`, `padding='same'`, `activation='relu'` | 2D convolution layer supporting in-graph padding and activation. |
| `tf.keras.layers.LSTM`| `tensorflow.keras.layers`| `units`, `return_sequences=False` | Recurrent LSTM layer with optional sequence return or final hidden state output. |
| `model.compile` | `tf.keras.Model` | `optimizer='adam'`, `loss='sparse_categorical_crossentropy'`, `metrics=['accuracy']` | Configures learning mechanics, loss metrics, and optimizer graph. |
| `model.fit` | `tf.keras.Model` | `x`, `y`, `epochs=5`, `batch_size=64`, `validation_split=0.1`, `callbacks=[]` | High-level training execution loop monitoring validation metrics and callbacks. |
| `callbacks.ModelCheckpoint` | `tensorflow.keras.callbacks` | `filepath`, `monitor='val_accuracy'`, `save_best_only=True` | Automatically persists optimal model weights to disk during training. |

### 5. High-Performance Inference & Deployment (Intel OpenVINO™)

| Class / Function | Module / Toolkit | Key Parameters & Defaults | Inner Logic & Practical Purpose |
|:---|:---|:---|:---|
| `ov.Core` | `openvino.runtime` | `None` | Initializes the OpenVINO runtime engine, hardware device discovery (CPU, GPU, NPU), and plugin cache. |
| `ov.convert_model` | `openvino` | `input_model`, `example_input=None` | Translates PyTorch `nn.Module`, TensorFlow SavedModel/Keras, or ONNX into an in-memory `ov.Model` graph. |
| `ov.save_model` | `openvino` | `model`, `output_model`, `compress_to_fp16=True` | Serializes an in-memory graph to disk as Intermediate Representation: `.xml` (topology) and `.bin` (weights). |
| `core.compile_model` | `ov.Core` | `model`, `device_name='CPU'`, `config={}` | Compiles graph into hardware-targeted machine code with device plugins; applies vectorization (AVX-512, AMX). |
| `preprocess.PrePostProcessor` | `openvino.preprocess` | `model` | Fuses input tensor operations (color conversion, layout `NHWC` $\to$ `NCHW`, mean/scale normalization) directly into C++ kernel. |
| `compiled_model.create_infer_request` | `ov.CompiledModel` | `None` | Allocates an execution context and memory buffers for low-latency synchronous or asynchronous inferences. |
| `ov.AsyncInferQueue` | `openvino.runtime` | `compiled_model`, `jobs=0` | Non-blocking multi-threaded worker pool feeding parallel execution streams (`jobs=0` auto-detects hardware streams). |
| `nncf.quantize` | `nncf` | `model`, `calibration_dataset`, `preset=PERFORMANCE` | Post-Training Quantization (PTQ) generating 8-bit integer weights ($FP32 \to INT8$) with $<1\%$ accuracy drop. |
| `benchmark_app` | `openvino.tools` (CLI) | `-m model.xml -d CPU -hint latency\|throughput` | Official Intel HPC benchmarking tool measuring strictly isolated inference throughput (FPS) and latency percentiles. |

### 6. Production Flask Serving, WSGI & Universal Bundle APIs (`app.py` & `model_training/`)

| Class / Function | Module / Package | Key Parameters & Purpose |
|:---|:---|:---|
| `create_app` | `app` | Application Factory configuring `BaseConfig`/`TestingConfig`/`ProductionConfig`, `ModelRegistry`, `ServiceState`, `SharedBundleManager`, and all 5 Blueprints. |
| `ModelRegistry` | `app` | Thread-safe startup singleton verifying SHA-256 digests, loading `joblib` + TorchScript models once, and running warmup passes. |
| `SharedBundleManager` | `app` | Lazy, thread-safe registry discovering and serving all 34 bundles in `exported_models/` via `/v1/models/*`. |
| `torch.jit.script` / `load` | `torch.jit` | Serializes and loads graph-compiled PyTorch models (`model_scripted.pt`) without requiring source class definitions at runtime. |
| `torch.inference_mode` | `torch` | Disables autograd tracking and version counters for lower-overhead, thread-safe PyTorch forward passes during HTTP serving. |
| `waitress.serve` | `waitress` | Cross-platform production WSGI server handling multi-threaded HTTP requests (`app.py --mode serve --server waitress`). |
| `scipy.stats.ks_2samp` | `scipy.stats` | Non-parametric 2-sample Kolmogorov–Smirnov test paired with `compute_psi()` inside `POST /v1/tabular/drift`. |
| `export_model_bundle` | `model_training.model_template` | Unified exporter saving native weights, ONNX, OpenVINO IR, `metadata.json` SHA-256 checksums, `examples.json`, and `_bundle.zip` archives. |
| `load_model_bundle` | `model_training.model_template` | Reloads and checksum-verifies any exported directory, `metadata.json`, or `_bundle.zip` into a uniform `ModelBundle.predict()` interface. |

---

## 📊 Evaluation Metrics & Interpretation Guide

### 🍋 Precision vs. Recall: The Boy Who Cried Wolf Analogy

$$\begin{array}{c|c|c}
& \textbf{Predicted Normal (0)} & \textbf{Predicted Wolf (1)} \\
\hline
\textbf{No Wolf (0)} & \text{True Negative (TN) - Peaceful day} & \text{False Positive (FP) - Boy screams 'Wolf!' but no wolf} \\
\hline
\textbf{Real Wolf (1)} & \text{False Negative (FN) - Wolf sneaks in, boy was silent!} & \text{True Positive (TP) - Boy screams 'Wolf!' and wolf is caught!} \\
\end{array}$$

* **Precision:** *"When the boy yells 'Wolf!', how often is there ACTUALLY a wolf?"*
  - **High Precision** means the boy rarely gives false alarms.
  - **When to care most about Precision:** Spam email filter. If the filter marks an important job offer email as spam (False Positive), you might lose your dream job!
* **Recall:** *"Out of all the wolves that actually attacked the village, what percentage did the boy catch?"*
  - **High Recall** means no wolf ever sneaks into the village undetected.
  - **When to care most about Recall:** Medical Cancer Screening. If a patient actually has cancer but the test says they are healthy (False Negative), they will miss life-saving treatment! We would rather give 10 healthy people a harmless second test than miss 1 actual sick patient.
* **Accuracy:** $\frac{TP + TN}{N}$ — Overall test score percentage.
* **F1-Score:** The harmonic balance between Precision and Recall.

### ⚡ High-Performance Computing (HPC) & Inference Deployment Metrics

| Metric | Mathematical / Technical Formulation | Engineering Significance |
|:---|:---|:---|
| **Latency ($L$)** | $T_{\text{end}} - T_{\text{start}}$ (measured in milliseconds, ms) | Time required to process a single inference request. Critical for real-time applications (robotics, autonomous driving). |
| **Tail Latency (p90, p95, p99)** | $k$-th percentile value of latency distribution sorted in ascending order | Measures latency worst-cases and jitter caused by OS interrupts, memory paging, or thermal throttling. |
| **Throughput ($\text{FPS}$)** | $\frac{\text{Total Inferences Completed}}{\text{Total Elapsed Seconds}} = \frac{N \times B}{\Delta t}$ | Number of frames or samples processed per second. The primary KPI for server-side video feeds and high-volume batch processing. |
| **Model Size on Disk / RAM** | $\text{Size (MB)} = \frac{N_{\text{parameters}} \times \text{Bytes per Parameter}}{10^6}$ | FP32: 4 bytes/weight; FP16: 2 bytes/weight; INT8: 1 byte/weight ($75\%$ compression). Dictates edge device memory feasibility. |
| **Accuracy Degradation ($\Delta_{\text{acc}}$)** | $\text{Accuracy}_{\text{Baseline (FP32)}} - \text{Accuracy}_{\text{Quantized (INT8)}}$ | Quantization fidelity check. Production deployments require $|\Delta_{\text{acc}}| < 1.0\%$. |

### 🛡️ Production Serving & Drift Monitoring Metrics (`app.py`)

| Metric | Rule / Threshold | Engineering Significance |
|:---|:---|:---|
| **Population Stability Index ($\text{PSI}$)** | `< 0.10`: `stable`<br>`0.10 – 0.25`: `moderate`<br>`>= 0.25`: `critical` | Quantifies feature distribution shift between baseline training data and live traffic on `POST /v1/tabular/drift`. |
| **KS Test (`ks_2samp`)** | Test statistic $D \in [0, 1]$ & p-value $p$ | Complementary non-parametric hypothesis test verifying whether live feature samples diverge significantly from training distribution. |
| **Liveness vs. Readiness** | `/healthz` (`200`), `/readyz` (`200` / `503`) | Orchestrators keep live containers alive while routing traffic only after `ModelRegistry` finishes SHA-256 verification and warmup. |
| **Observability Scrape (`/metrics`)** | `http_requests_total`, `inference_latency_ms_bucket` | Prometheus counters by `(route, status)` and latency histogram buckets (`1.0` ms to `100.0` ms + `+Inf`) tracking saturation and tail errors. |

---

## 🌐 Curated Online Resources & Interactive Visualizers

### 1. Interactive Visualizers & Algorithmic Simulators

| Resource | URL & Tool | What Concepts to Explore |
|:---|:---|:---|
| **Naftali Harris Clustering Visualizers** | [Visualizing K-Means Clustering](https://www.naftaliharris.com/blog/visualizing-k-means-clustering/)<br>[Visualizing DBSCAN Clustering](https://www.naftaliharris.com/blog/visualizing-dbscan-clustering/) | Step-by-step interactive animations showing centroid jumps in Lloyd's algorithm and $\epsilon$-density wave propagation in DBSCAN across non-convex smiley/spiral datasets. |
| **Distill.pub t-SNE Interactive Guide** | [How to Use t-SNE Effectively](https://distill.pub/2016/misread-tsne/) | Interactive widgets showing how perplexity, step size, and cluster distance behave under t-SNE projections; clarifies why distance between clusters cannot be interpreted literally. |
| **Seeing Theory (Brown University)** | [Seeing Theory: Visual Statistics](https://seeing-theory.brown.edu/) | Visual explainers of Bayes' Theorem, Compound Probabilities, Regression lines, and confidence intervals. |
| **TensorFlow Playground** | [playground.tensorflow.org](https://playground.tensorflow.org/) | Real-time browser playground showing decision boundary morphing, non-linear feature expansion, and overfitting. |
| **MLU-Explain (Amazon Machine Learning)** | [MLU-Explain Visual Articles](https://mlu-explain.github.io/) | Beautiful visual, interactive articles on Decision Trees, Random Forests, Logistic Regression, Linear Regression, and ROC/AUC curves. |

### 2. Conceptual Video Breakdowns & Lecture Series

* **[StatQuest with Josh Starmer](https://www.youtube.com/@statquest)**
  - *Decision Trees:* Step-by-step Gini Impurity calculation.
  - *Random Forests:* Out-of-Bag error and random feature subspace intuition.
  - *AdaBoost & Gradient Boost:* Visual weight adjustment and residual gradient descent.
  - *XGBoost:* Detailed explanation of Cover, Similarity Score, and Pruning $\gamma$.
  - *PCA:* Visual 3D projection onto orthogonal eigenvectors.
* **[3Blue1Brown: Essence of Linear Algebra](https://www.3blue1brown.com/topics/linear-algebra)**
  - Deep geometric intuition for matrices as linear transformations, dot products, determinants, and Eigenvectors / Eigenvalues (crucial for PCA and SVD).
* **[3Blue1Brown: Neural Networks Series](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi)**
  - Chapters 1–4: What is a neural network, Gradient descent, Backpropagation intuition, and Backpropagation calculus.
* **[Andrej Karpathy: Neural Networks — Zero to Hero](https://karpathy.ai/zero-to-hero.html)**
  - Comprehensive masterclass building `micrograd`, MLPs, BatchNorm, WaveNet, and GPT from scratch in pure Python/PyTorch.
  - Classic Essays: [Yes you should understand backprop](https://karpathy.medium.com/yes-you-should-understand-backprop-e034f7dafdb0), [The Unreasonable Effectiveness of RNNs](https://karpathy.github.io/2015/05/21/rnn-effectiveness/), [A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/).
* **[Stanford University Deep Learning Courses](https://online.stanford.edu/)**
  - **CS231n:** Convolutional Neural Networks for Visual Recognition (Fei-Fei Li, Justin Johnson).
  - **CS224n:** Natural Language Processing with Deep Learning (Christopher Manning).
* **[Christopher Olah & Jay Alammar Visual Guides](https://colah.github.io/)**
  - [Understanding LSTM Networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/) — The definitive illustrated walkthrough of LSTM gates.
  - [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) — Visual guide to attention mechanisms and Transformers.

### 3. Foundational Open-Access Textbooks

* **[An Introduction to Statistical Learning (ISLP)](https://www.statlearning.com/)** — Gareth James, Daniela Witten, Trevor Hastie, Robert Tibshirani. (Free PDF).
* **[The Elements of Statistical Learning (ESL)](https://hastie.su.domains/ElemStatLearn/)** — Trevor Hastie, Robert Tibshirani, Jerome Friedman.
* **[Deep Learning](https://www.deeplearningbook.org/)** — Ian Goodfellow, Yoshua Bengio, Aaron Courville.
* **[Dive into Deep Learning (D2L.ai)](https://d2l.ai/)** — Interactive textbook with PyTorch, TensorFlow, and JAX code.
* **[Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow](https://github.com/ageron/handson-ml3)** — Aurélien Géron.

### 4. Official Documentation & User Guides

* [Scikit-Learn Official User Guide](https://scikit-learn.org/stable/user_guide.html)
* [PyTorch Official Documentation & Tutorials](https://pytorch.org/docs/stable/index.html)
* [TensorFlow & Keras Official Guide](https://www.tensorflow.org/guide)
* [XGBoost Official Python Documentation](https://xgboost.readthedocs.io/en/stable/python/index.html)
* [CatBoost Official Documentation](https://catboost.ai/en/docs/)
* [MLxtend (Machine Learning Extensions) Documentation](https://rasbt.github.io/mlxtend/)
* [Intel® OpenVINO™ Documentation & Tutorials](https://docs.openvino.ai/)
* [Neural Network Compression Framework (NNCF)](https://github.com/openvinotoolkit/nncf)
* [Intel Open Model Zoo](https://github.com/openvinotoolkit/open_model_zoo)
* [Flask Official Documentation](https://flask.palletsprojects.com/)
* [Waitress WSGI Server Documentation](https://docs.pylonsproject.org/projects/waitress/)
* [Gunicorn WSGI HTTP Server Documentation](https://docs.gunicorn.org/)

---

## 💻 Environment Setup & Execution

### 1. Prerequisites
- Python 3.10+ (64-bit recommended; project environment tested on Python 3.13)
- Git

### 2. Virtual Environment Setup
Clone the repository and initialize a virtual environment:

```powershell
# Clone repository
git clone https://github.com/ayush1512/ACC-HPC2026-AIML.git
cd ACC-HPC2026-AIML

# Create virtual environment
python -m venv .venv

# Activate environment (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# Upgrade pip
python -m pip install --upgrade pip
```

### 3. Install Dependencies
Install the core machine learning, deep learning, and OpenVINO inference dependencies from [`requirements.txt`](./requirements.txt):

```powershell
pip install -r requirements.txt
```

For the **Production Flask API (`app.py`)**, the **Flask Deployment MCQ Notebook**, and interactive **`QuizEngine` widgets**, also install the serving & UI packages (if not already present in your environment):

```powershell
pip install flask waitress pillow ipywidgets
```

### 4. Launch Jupyter Notebooks
Launch Jupyter Lab or open any notebook directly in VS Code / Cursor:

```powershell
jupyter lab
```

Open:
- [`Supervised.ipynb`](./Supervised.ipynb) for regression, logistic models, decision trees, and Naïve Bayes.
- [`Unsupervised.ipynb`](./Unsupervised.ipynb) for clustering, association rules, SVD/t-SNE, and PCA.
- [`Ensemble.ipynb`](./Ensemble.ipynb) for bagging, boosting, stacking, CatBoost, XGBoost, and benchmark leaderboards.
- [`NeuralNetworks_PyTorch.ipynb`](./NeuralNetworks_PyTorch.ipynb) for PyTorch core basics (`0.1`–`0.6`), tabular NN classifier, Perceptron, Deep MLP, CNN, RNN, and Bidirectional LSTM.
- [`NeuralNetworks_TensorFlow.ipynb`](./NeuralNetworks_TensorFlow.ipynb) for TensorFlow/Keras basics (`0.1`–`0.6`), tabular NN classifier, Perceptron, Deep MLP, `tf.GradientTape` custom loop, CNN, RNN, Bidirectional LSTM, and deployment notes.
- [`OpenVINO_Inference_Deployment.ipynb`](./OpenVINO_Inference_Deployment.ipynb) for OpenVINO IR, NNCF INT8 quantization, `AsyncInferQueue`, and CIFAR-10 HPC benchmarking.
- [`OpenVINO_Learning_and_MCQ_Preparation.ipynb`](./OpenVINO_Learning_and_MCQ_Preparation.ipynb) for the 12-module OpenVINO curriculum, `MNISTEdgeCNN` labs, interactive MCQ drills, cheat sheet, and 30-question Mock Exam.
- [`Flask_ML_DL_Deployment_Learning_and_MCQ_Preparation.ipynb`](./Flask_ML_DL_Deployment_Learning_and_MCQ_Preparation.ipynb) for the 12-module Flask deployment curriculum, interactive labs, cheat sheet, and 30-question Mock Exam.

### 5. Train, Export & Verify All 34 Model Bundles (`model_training/`)
Generate portable, SHA-256-verified bundles, `catalog.json`, ONNX/OpenVINO IR exports, and `_bundle.zip` archives into `exported_models/`:

```powershell
# Train and export all 34 models across all 5 categories
python -m model_training.train_all

# Optional: train a single category (supervised | unsupervised | ensemble | pytorch_dl | tensorflow_dl)
python -m model_training.train_all --category pytorch_dl

# Optional: train specific scripts or run a single algorithm module standalone
python -m model_training.train_all --only logistic_regression mnist_cnn
python -m model_training.pytorch_dl.mnist_cnn

# Verify zip extraction, SHA-256 integrity, native/ONNX/OpenVINO exports, example parity, and Flask /v1/models routes
python -m model_training.test_exported_models
```

### 6. Run & Test the Flask Inference Service (`app.py`)
[`app.py`](./app.py) includes built-in CLI modes to export artifacts, execute the end-to-end integration self-test suite, or launch production WSGI serving:

```powershell
# Run the built-in automated integration, validation, drift, vision, async job & catalog suite
python app.py --mode test

# Export reference Breast Cancer sklearn Pipeline & TorchScript MNISTFlaskCNN artifacts only
python app.py --mode export

# Start the production Waitress WSGI server on http://127.0.0.1:8000 (browse /ui for interactive console)
python app.py --mode serve --server waitress --host 127.0.0.1 --port 8000 --threads 4

# Or launch directly via Waitress / Gunicorn WSGI entrypoints
waitress-serve --call app:create_app
# Linux / Docker:
# gunicorn -w 2 --preload "app:create_app()"
```

**Useful Environment Variables (`app.py`):**
- `APP_ENV`: `production` (default), `development`, or `testing`
- `MODEL_DIR`: directory for reference tabular/vision artifacts (defaults to system temp workspace `flask_ml_dl_course/exported_models`)
- `SHARED_MODEL_DIR`: path to the 34-model catalog directory (default: `exported_models`)
- `MNIST_DATA_ROOT`: local offline MNIST folder (default: `./data`)
- `VERIFY_SHA256`: `"1"` (default) to enforce SHA-256 verification on startup/bundle load
- `MAX_CONTENT_LENGTH` / `MAX_BATCH_SIZE`: request payload guard limits (`5 MiB` / `128` rows by default)
- `LOG_STRUCTURED`: set to `"1"` to emit JSON inference request logs via Python logging


