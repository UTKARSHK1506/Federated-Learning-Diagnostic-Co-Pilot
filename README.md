# CardioSense — Federated-Learning Diagnostic Co-Pilot

A privacy-focused, offline-first clinical decision-support prototype designed for low-connectivity healthcare clinics. The system enables localized cardiovascular risk inference and collaborative model training across multiple clinics using federated learning, keeping raw patient records strictly on-site.

## Problem

Small and regional healthcare clinics in low-resource or Tier-2/3 settings face significant operational challenges:

* **Specialist Availability**: Limited access to specialized diagnostic expertise on-site.
* **Connectivity Barriers**: Intermittent or absent internet connectivity rendering cloud-dependent AI tools unusable.
* **Data Privacy Constraints**: Regulatory and ethical prohibitions against transmitting raw patient records to external cloud servers.
* **Limited Local Data**: Individual clinics handle relatively small or demographically skewed (non-IID) patient populations, making it difficult to train generalizable local models independently.

Combining offline local inference with federated synchronization addresses these constraints. Clinics operate autonomously for daily patient evaluations while participating in periodic federated training rounds to benefit from a shared, globally consistent model.

## Application Preview

| Clinical Landing & Decision Support | Health Overview & Hemodynamic Telemetry |
| :---: | :---: |
| ![CardioSense Landing](output/home_landing.jpg) | ![CardioSense Health Overview](output/health_overview.jpg) |

## Core Architecture & Privacy-Preserving Feature Scaling

```text
Clinic A (local stats + weights) ──┐
Clinic B (local stats + weights) ──┼──→ Federated Server → Global Scaler + FedAvg → Global Model
Clinic C (local stats + weights) ──┘
```

The system decouples clinical inference from centralized data aggregation:

* **Data Isolation**: Each clinic retains its raw patient records (`data/clinic_A.csv`, `data/clinic_B.csv`, `data/clinic_C.csv`) strictly on-site.
* **Stratified Train / Val / Test Separation**: Each clinic partitions its local dataset into disjoint **80% Train / 10% Validation / 10% Test** splits (`preprocessing/preprocess.py`).
* **Privacy-Preserving Federated Feature Scaling**:
  * Because clinics have non-IID demographics (Clinic A: older/higher BP, Clinic B: younger/lower BP, Clinic C: mixed), fitting an independent `StandardScaler` per clinic causes input-space mismatch across clients during `FedAvg` and biased inference when only one clinic's scaler is saved.
  * To solve this **without pooling raw patient data**, each clinic computes only 5-dimensional aggregate sufficient statistics—`(n_k, sum_k, sum_sq_k)`—on its **local training split (`X_train`)** via `compute_local_scaler_stats`.
  * The server aggregates these statistics via `build_global_scaler_from_stats` to construct a single, globally consistent `StandardScaler` (`mean_`, `scale_`) and distributes it back to all clinics to standardize `X_train`, `X_val`, and `X_test`. Zero raw patient records or validation/test samples are ever shared.
  * **Privacy Scope Note**: Sharing aggregate sufficient statistics `(n_k, sum_k, sum_sq_k)` and model weight updates avoids centralizing raw patient records, **but does not provide formal differential privacy (DP) guarantees**. Production deployments requiring formal privacy bounds should add calibrated noise (e.g., DP-SGD / DP-FedAvg) and secure aggregation.
* **Uniform Model Architecture**: All clinics train `DiagnosticModel` (`11 -> 64 -> 32 -> 1`, ReLU activations, `BCEWithLogitsLoss`, Adam `lr=0.001`).
* **Weighted FedAvg Aggregation**: `federated/server.py` aggregates client weights using `W_global = sum((N_i / N_total) * W_i)` weighted by each clinic's training sample count `N_i`.

## Project Structure

```text
federated-diagnostic-copilot/
├── app/
│   ├── app.py                     # PySide6 desktop clinical UI (offline & online modes)
│   ├── index.html                 # Web clinical UI served by FastAPI
│   ├── script.js                  # Web UI logic & client-side offline inference
│   ├── style.css                  # Web UI styling
│   ├── global_model.onnx          # Exported ONNX model for offline inference
│   ├── global_model_weights.json  # Exported JSON weights for offline inference
│   └── scaler_params.json         # Exported global StandardScaler parameters
├── backend/
│   ├── main.py                    # FastAPI server (/health, /model-info, /predict, auth)
│   ├── model_service.py           # Loads global_model.pt & scaler.pkl for CPU inference
│   ├── auth_service.py            # SQLite-backed clinical authentication & history
│   ├── database.py                # SQLite schema & connection management
│   └── schemas.py                 # Pydantic request/response schemas
├── clinic/
│   ├── client_A.py                # Flower client runner for Clinic A
│   ├── client_B.py                # Flower client runner for Clinic B
│   └── client_C.py                # Flower client runner for Clinic C
├── data/
│   ├── cardio_cleaned.csv         # Cleaned source dataset (68,666 records)
│   ├── create_clinic_datasets.py  # Non-IID clinic partitioning script
│   ├── clinic_A.csv               # Clinic A local dataset (22,889 records)
│   ├── clinic_B.csv               # Clinic B local dataset (22,889 records)
│   └── clinic_C.csv               # Clinic C local dataset (22,888 records)
├── federated/
│   ├── client.py                  # ClinicFlowerClient (local train/val/test & Flower hooks)
│   └── server.py                  # Federated scaling, FedAvg loop, artifact export, evaluation
├── models/
│   ├── model.py                   # PyTorch DiagnosticModel (11 -> 64 -> 32 -> 1)
│   ├── global_model.pt            # Saved global PyTorch state_dict
│   ├── global_model.onnx          # Saved global ONNX model
│   ├── global_model_weights.json  # Saved JSON layer weights
│   ├── scaler.pkl                 # Saved federated global StandardScaler
│   └── scaler_params.json         # Saved global scaler mean/scale JSON
├── preprocessing/
│   └── preprocess.py              # Splitting, federated scaler stats, tensor preprocessing
├── training/
│   └── train.py                   # Single-clinic local training baseline
├── evaluation/                    # Recorded evaluation outputs & summaries
├── android/                       # Native Android Kotlin application
├── requirements.txt               # Python dependencies
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

## Training Process

### 1. Local Single-Clinic Baseline (Optional)

Trains `DiagnosticModel` locally on Clinic A (`80/10/10` stratified split, 20 epochs):

```bash
python training/train.py
```

### 2. Federated Learning (3 Clients, FedAvg)

Runs the end-to-end 3-client federated workflow (`5` rounds, `1` local epoch/round, `batch_size=64`, `lr=0.001`, `seed=42`):

```bash
python federated/server.py
```

This script:
1. Computes the privacy-preserving global `StandardScaler` from local training sufficient statistics.
2. Trains all 3 clinics for 5 rounds using weighted `FedAvg` and evaluates global validation loss/accuracy after each round.
3. Saves `models/global_model.pt`, `models/scaler.pkl`, `models/scaler_params.json`, `models/global_model_weights.json`, and `models/global_model.onnx` (and syncs inference artifacts to `app/`).
4. Evaluates the final global model on each clinic's held-out test set (loss, accuracy, precision, recall, F1-score).

## Evaluation Results

Final global model performance after 5 `FedAvg` rounds (`seed=42`, `1` local epoch/round, `batch_size=64`, `lr=0.001`) on each clinic's held-out 10% test split (`N = 2,289` per clinic):

| Test Cohort | Test Loss | Accuracy | Precision | Recall | F1-Score |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Clinic A** (Older / Higher BP, 58.50% pos.) | `0.5601` | **72.52%** | `0.7572` | `0.7804` | `0.7687` |
| **Clinic B** (Younger / Lower BP, 40.15% pos.) | `0.5436` | **73.39%** | `0.7221` | `0.5484` | `0.6234` |
| **Clinic C** (Mixed Population, 49.76% pos.) | `0.5408` | **73.48%** | `0.7505` | `0.6997` | `0.7242` |

*Note on Clinic B Recall*: Clinic B has a lower positive prevalence (`40.15%`) and younger/lower-BP distribution than Clinic A (`58.50%`). At the fixed `0.50` decision threshold, the global model achieves high specificity (`85.84%`) and `73.39%` accuracy on Clinic B with lower recall (`54.84%`).

## Inference Workflow

### Online Mode (FastAPI Backend + Web UI)

Start the FastAPI server:

```bash
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

* Web UI: open `http://127.0.0.1:8000/`
* REST API endpoints: `GET /health`, `GET /model-info`, `POST /predict`

### Desktop Mode (PySide6 Application)

Launch the PySide6 desktop interface (requires `PySide6` installed):

```bash
python app/app.py
```

The desktop app supports both **Offline** inference (directly loading `models/global_model.pt` and `models/scaler.pkl`) and **Online** inference (querying `POST /predict` on the FastAPI backend).
