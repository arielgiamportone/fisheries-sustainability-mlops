<img src="assets/banner.webp" width="100%" alt="fisheries-sustainability-mlops banner"/>

<p align="center"><a href="README.md">Español</a> · <b>English</b></p>

<p align="center">
  <img src="assets/logos/logo-full.svg" alt="Ariel Luján Giamportone — Data Science & AI | Fisheries Engineer" width="420"/>
</p>

# 📊 Fisheries Sustainability MLOps

> Deep Learning and Bayesian Networks for Fisheries Sustainability — End-to-End MLOps System

[![License](https://img.shields.io/badge/License-MIT-2C5F7C)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11-40916C)](https://python.org)
[![Status](https://img.shields.io/badge/Status-Active-D4A017)](https://github.com/arielgiamportone/fisheries-sustainability-mlops)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104-2C5F7C)](https://fastapi.tiangolo.com)
[![MLFlow](https://img.shields.io/badge/MLFlow-2.9-40916C)](https://mlflow.org)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0000--1607--9743-D4A017)](https://orcid.org/0009-0000-1607-9743)

A complete Machine Learning system for predicting the sustainability of fishing operations using **Bayesian Networks**, **Bayesian Neural Networks (BNN)** and a full **MLOps** stack with FastAPI, MLFlow and Optuna.

---

## Table of Contents

1. [Project Description](#1-project-description)
2. [What It Is For](#2-what-it-is-for)
3. [System Architecture](#3-system-architecture)
4. [Development Status](#4-development-status)
5. [Installation](#5-installation)
6. [Quick Start Guide](#6-quick-start-guide)
7. [Full User Manual](#7-full-user-manual)
8. [Technical Documentation](#8-technical-documentation)
9. [Data and References](#9-data-and-references)
10. [Project Structure](#10-project-structure)
11. [API Reference](#11-api-reference)
12. [Contributing](#12-contributing)

---

## 1. Project Description

### What is this project?

This project is an end-to-end artificial intelligence system that predicts whether a fishing operation is **sustainable** or **not sustainable** based on:

- **Environmental variables**: water temperature, salinity, pH, chlorophyll
- **Operational variables**: fleet size, fishing effort, fuel consumption
- **Economic variables**: fish price, operating costs

### Key Features

| Feature | Description |
|----------------|-------------|
| **Bayesian Networks** | Probabilistic modelling with an automatically learned causal structure |
| **Deep Learning** | Bayesian Neural Network (BNN) that quantifies uncertainty in predictions |
| **REST API** | FastAPI with endpoints for prediction, training and model management |
| **MLOps** | MLFlow for experiment tracking, versioning and model registry |
| **Hyperparameter Tuning** | Optuna for automatic hyperparameter optimisation |
| **Web Interface** | HTML dashboard for making predictions without code |

### Context and Motivation

This project grew out of my experience as a Fisheries Engineer and combines domain knowledge with advanced data science techniques. **Bayesian Neural Networks (BNNs) are virtually absent from the fisheries literature** — this represents an opportunity for an original scientific contribution that this project seeks to explore.

> ⚠️ **Important note**: This project currently uses **synthetic data** generated algorithmically to demonstrate methodological feasibility. The variable ranges were calibrated from values reported in the literature for Patagonian crustacean fisheries. Validation with real data is Phase 1 of the proposed R&D&I agenda (2026–2027).

---

## 2. What It Is For

### Use Cases

#### 1. Sustainability Assessment
```
Input: Data from a fishing operation
Output: Prediction (Sustainable/Not Sustainable) + Probability + Uncertainty
```

#### 2. Scenario Analysis (Causal Analysis)
```
Question: "If I reduce fishing effort by 20%, how does the probability of sustainability change?"
Answer: Causal analysis with do-calculus
```

#### 3. Decision-Making under Uncertainty
```
Use: Fisheries regulators, fishing companies, environmental NGOs
Benefit: Data-driven decisions with uncertainty quantification
```

### Typical Workflow

```
1. User enters data → 2. Model processes → 3. Prediction with uncertainty
                                                         ↓
4. Dashboard shows result ← 5. Informed decision
```

---

## 3. System Architecture

### Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                           USER                                   │
│    (Web Browser / API Client / Jupyter Notebook)                │
└─────────────────────────────────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│                      PRESENTATION LAYER                          │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────────┐  │
│  │  Dashboard  │  │ Prediction  │  │  Swagger UI (API Docs)  │  │
│  │  (HTML/JS)  │  │    Form     │  │  /docs                  │  │
│  └─────────────┘  └─────────────┘  └─────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│                      API LAYER (FastAPI)                         │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌────────────────────┐  │
│  │ /health  │ │ /predict │ │ /train   │ │ /models /experiments│  │
│  └──────────┘ └──────────┘ └──────────┘ └────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│                      SERVICES LAYER                              │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐  │
│  │  ModelService   │  │  MLFlowService  │  │ TrainingService │  │
│  │  (Inference)    │  │  (Tracking)     │  │ (Training)      │  │
│  └─────────────────┘  └─────────────────┘  └─────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│                      ML/AI LAYER                                 │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────┐   │
│  │   Bayesian   │  │     BNN      │  │    Causal VAE        │   │
│  │   Network    │  │   (PyTorch)  │  │    (PyTorch)         │   │
│  │   (pgmpy)    │  │              │  │                      │   │
│  └──────────────┘  └──────────────┘  └──────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│                      DATA LAYER                                  │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────┐   │
│  │   Synthetic  │  │  Processed   │  │    MLFlow Artifacts  │   │
│  │   Generator  │  │    CSV       │  │    (Models, Metrics) │   │
│  └──────────────┘  └──────────────┘  └──────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

### Technology Stack

| Layer | Technology | Version | Purpose |
|------|------------|---------|-----------|
| **Frontend** | HTML/CSS/JS | - | User interface |
| **API** | FastAPI | 0.104+ | REST API |
| **ML Framework** | PyTorch | 2.0+ | Deep Learning |
| **Bayesian** | pgmpy | 0.1.24+ | Bayesian Networks |
| **MLOps** | MLFlow | 2.9+ | Experiment tracking |
| **HP Tuning** | Optuna | 3.4+ | Optimisation |
| **Validation** | Pydantic | 2.5+ | Schemas |
| **Data** | Pandas/NumPy | 2.0+/1.24+ | Processing |

---

## 4. Development Status

### Completed Phases

| Phase | Status | Description |
|------|--------|-------------|
| **A** Foundations | ✅ 100% | Base structure, Bayesian networks, validation |
| **B** Data | ✅ 100% | Synthetic generator, loaders, preprocessing |
| **C** Modularisation | ✅ 100% | Organisation into modules, tests, config |
| **D** Deep Learning | ✅ 100% | BNN, MLP, CausalVAE, training pipeline |
| **E** MLOps | ✅ 100% | MLFlow, Optuna, FastAPI, Docker, CI/CD |

### Implemented Components

```
✅ Bayesian Networks (pgmpy)
   ├── Structure learning (Hill Climb Search)
   ├── Parameter estimation (MLE, Bayesian)
   ├── Inference (Variable Elimination)
   └── Cross-validation

✅ Deep Learning (PyTorch)
   ├── MLP (Multi-Layer Perceptron)
   ├── BNN (Bayesian Neural Network)
   ├── CausalVAE (Variational Autoencoder)
   └── Training with Early Stopping

✅ MLOps
   ├── MLFlow Tracking & Registry
   ├── Optuna Hyperparameter Tuning
   ├── FastAPI REST API
   ├── Docker (Dockerfile, docker-compose)
   └── GitHub Actions (CI/CD)

✅ Frontend
   ├── Main dashboard
   ├── Prediction form
   ├── Model management
   └── Experiment visualisation
```

### R&D&I Roadmap

| Phase | Component | Status | Period |
|------|------------|--------|---------|
| **1** | Validation with real data (INIDEP/CADIC/SIFIPA) | Pending | 2026-2027 |
| **1** | Calibration of Bayesian priors | Pending | 2026-2027 |
| **2** | Sex/size classification system (CNN) | Pending | 2027-2028 |
| **2** | Decision-support dashboard | Pending | 2027-2028 |
| **3** | Extension to other Patagonian fisheries | Pending | 2028-2029 |
| **3** | AWS deployment (ECR/ECS) in production | Pending | 2028-2029 |

---

## 5. Installation

### Prerequisites

- **Python**: 3.10, 3.11 or 3.12 (do NOT use 3.13)
- **pip**: Up-to-date version
- **Git**: To clone the repository
- **Docker** (optional): For containerised deployment

### Step 1: Clone the Repository

```bash
git clone https://github.com/arielgiamportone/fisheries-sustainability-mlops.git
cd fisheries-sustainability-mlops
```

### Step 2: Create a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux/macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
pip install optuna-integration[mlflow]  # Additional dependency
```

### Step 4: Verify the Installation

```bash
python test_installation.py
```

---

## 6. Quick Start Guide

### Option A: Use the Web API (Recommended)

**1. Start MLFlow:**
```bash
mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlruns/mlflow.db --default-artifact-root ./mlruns/artifacts
```

**2. Train a model:**
```bash
python scripts/train_api_model.py
```

**3. Start the API:**
```bash
uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

**4. Open in a browser:**
- Dashboard: http://127.0.0.1:8000
- Prediction: http://127.0.0.1:8000/predict
- API Docs: http://127.0.0.1:8000/docs
- MLFlow: http://127.0.0.1:5000

### Option B: Use from Python

```python
from data.loaders import generate_synthetic_fisheries_data, prepare_bayesian_dataset
from src.bayesian.networks import BayesianSustainabilityModel

# Generate data
df = generate_synthetic_fisheries_data(n_samples=1000)
df_bayesian = prepare_bayesian_dataset(df, target='Sustainable')

# Train model
model = BayesianSustainabilityModel(target='Sustainable')
model.fit(df_bayesian)

# Make a prediction
result = model.query(
    variables=['Sustainable'],
    evidence={'CPUE_disc': 'Alto', 'Fishing_Effort_hours_disc': 'Bajo'}
)
print(f"P(Sostenible) = {result['values'][1]:.2%}")
```

### Option C: Use Jupyter Notebooks

```bash
jupyter notebook
# Open: BayesianNetworks_SostenibilidadPesquera.ipynb
```

---

## 7. Full User Manual

### 7.1 Web Interface

#### Dashboard (http://127.0.0.1:8000)

The dashboard shows the system status, the MLFlow connection, the loaded model and a quick prediction form.

#### Prediction Form (http://127.0.0.1:8000/predict)

| Field | Description | Typical Range |
|-------|-------------|--------------|
| Temperature (°C) | Sea surface temperature | 15-30 |
| Salinity (ppt) | Salinity in parts per thousand | 30-40 |
| Chlorophyll (mg/m³) | Chlorophyll concentration | 0.1-10 |
| pH | Water acidity level | 7.5-8.5 |
| Fleet Size | Number of vessels | 10-500 |
| Effort (hours) | Total fishing hours | 100-5000 |
| Fuel (L) | Total consumption | 500-20000 |
| Fish Price (USD/ton) | Sale price | 500-5000 |
| Fuel Price (USD/L) | Fuel cost | 0.5-2.5 |
| Operating Cost (USD) | Total costs | 5000-100000 |

### 7.2 REST API

```bash
# Prediction
curl -X POST http://127.0.0.1:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{"sst_c": 25.0, "salinity_ppt": 35.0, "chlorophyll_mg_m3": 2.5, "ph": 8.1, "fleet_size": 150, "fishing_effort_hours": 1200, "fuel_consumption_l": 5000, "fish_price_usd_ton": 2500, "fuel_price_usd_l": 1.2, "operating_cost_usd": 15000}'

# Training
curl -X POST http://127.0.0.1:8000/api/v1/train \
  -H "Content-Type: application/json" \
  -d '{"model_type": "bnn", "epochs": 100, "batch_size": 32, "register_model": true}'

# List models
curl http://127.0.0.1:8000/api/v1/models
```

### 7.3 Model Training

```bash
# With MLFlow tracking
python scripts/train_with_mlflow.py --model-type bnn --epochs 100 --hidden-dims 64,32 --register

# With Optuna hyperparameter tuning
python scripts/tune_hyperparams.py --model-type bnn --n-trials 50 --register
```

> 📖 Full manual in [docs/USER_MANUAL.md](docs/USER_MANUAL.md)

---

## 8. Technical Documentation

### ML Models

#### Bayesian Neural Network (BNN)
```
Input (10) → BayesianLinear(64) → ReLU → BayesianLinear(32) → ReLU → BayesianLinear(1) → Sigmoid
```

Loss function (ELBO): `ELBO = -E[log p(y|x,w)] + KL(q(w)||p(w))`

#### Bayesian Network (pgmpy)
A probabilistic graphical model with a causal structure learned automatically (Hill Climb Search) and parameters estimated with Maximum Likelihood.

### API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | System status |
| `/api/v1/predict` | POST | Make a prediction |
| `/api/v1/predict/batch` | POST | Batch predictions |
| `/api/v1/train` | POST | Start training |
| `/api/v1/experiments` | GET | List experiments |
| `/api/v1/models` | GET | List registered models |

> 📖 Full technical documentation in [docs/TECHNICAL_DOCS.md](docs/TECHNICAL_DOCS.md)

---

## 9. Data and References

### Model Variables

| Variable | Type | Unit | Description |
|----------|------|--------|-------------|
| SST_C | Environmental | °C | Sea surface temperature |
| Salinity_ppt | Environmental | ppt | Salinity |
| Chlorophyll_mg_m3 | Environmental | mg/m³ | Chlorophyll |
| pH | Environmental | - | Water acidity |
| Fleet_Size | Operational | # | Number of vessels |
| Fishing_Effort_hours | Operational | hours | Total fishing effort |
| Fuel_Consumption_L | Operational | litres | Fuel consumption |
| Fish_Price_USD_ton | Economic | USD/ton | Sale price |
| Fuel_Price_USD_L | Economic | USD/L | Fuel price |
| Operating_Cost_USD | Economic | USD | Operating costs |
| **Sustainable** | **Target** | **0/1** | **Variable to predict** |

### Data Sources

**Current status:** Synthetic data generated algorithmically, calibrated from values reported in the literature for Patagonian crustacean fisheries.

**Planned real sources (Phase 1 — 2026-2027):**
- INIDEP research surveys
- CADIC historical records (Beagle Channel)
- SIFIPA system (operational data)
- [Our World in Data - Fish & Overfishing](https://ourworldindata.org/fish-and-overfishing)
- [FAO FishStatJ](https://www.fao.org/fishery/statistics/software/fishstatj)

### Academic References

1. Koller, D. & Friedman, N. (2009). *Probabilistic Graphical Models*
2. Blundell et al. (2015). *Weight Uncertainty in Neural Networks*
3. FAO. (2024). *The State of World Fisheries and Aquaculture*
4. Lovrich, G.A. & Vinuesa, J.H. (1999). *Reproductive potential of Lithodes santolla*
5. Canales, C. et al. (2020). *First quantitative stock assessment for southern king crab*

### Related Publication

Giamportone, A. L. (2026). *Deep Learning y Redes Bayesianas en la Gestión de Lithodes santolla*. [Draft — ResearchGate](https://www.researchgate.net/profile/Ariel-Lujan-Giamportone)

---

## 10. Project Structure

```
fisheries-sustainability-mlops/
├── .github/workflows/         # CI/CD pipelines
├── config/                    # YAML configuration
├── data/                      # Synthetic generator and processed data
├── docker/                    # Dockerfiles and compose
├── frontend/                  # HTML/CSS/JS dashboard
├── infrastructure/            # AWS deployment (ECR/ECS)
├── scripts/                   # Training and tuning scripts
├── src/
│   ├── api/                   # FastAPI (routes, schemas, services)
│   ├── bayesian/              # Bayesian Networks (pgmpy)
│   ├── causal/                # Causal Analysis (do-calculus)
│   ├── deep_learning/         # BNN, MLP, CausalVAE (PyTorch)
│   ├── mlops/                 # MLFlow + Optuna
│   └── visualization/         # Charts
├── tests/                     # Tests (pytest)
├── bibliography/              # Academic material
├── docs/                      # Technical documentation and manual
├── outputs/                   # Figures, models, reports
├── requirements.txt
├── AGENTS.md
└── README.md
```

---

## 11. API Reference

### PredictionInput
```json
{
  "sst_c": 25.0, "salinity_ppt": 35.0, "chlorophyll_mg_m3": 2.5,
  "ph": 8.1, "fleet_size": 150, "fishing_effort_hours": 1200,
  "fuel_consumption_l": 5000, "fish_price_usd_ton": 2500,
  "fuel_price_usd_l": 1.2, "operating_cost_usd": 15000
}
```

### PredictionOutput
```json
{
  "prediction": 1, "probability": 0.656,
  "confidence_interval": [0.48, 0.83], "uncertainty": 0.088,
  "model_used": "sustainability_bnn_api",
  "model_version": "Production", "inference_time_ms": 295.0
}
```

---

## 12. Contributing

1. Fork the repository
2. Create a branch: `git checkout -b feature/nueva-funcionalidad`
3. Commit: `git commit -m "Agregar nueva funcionalidad"`
4. Push: `git push origin feature/nueva-funcionalidad`
5. Open a Pull Request

```bash
# Tests
pytest tests/ -v --cov=src

# Formatting
black src/ tests/

# Lint
ruff check src/ tests/
```

---

## How to Cite

```
Giamportone, A. L. (2026). Fisheries Sustainability MLOps: Deep Learning y 
Redes Bayesianas para Sostenibilidad Pesquera. GitHub Repository.
https://github.com/arielgiamportone/fisheries-sustainability-mlops
```

---

## Licence

This project is licensed under the MIT licence. See [LICENSE](LICENSE) for details.

---

## 👤 Author

<img src="assets/logos/logo-full.svg" alt="Ariel Luján Giamportone" width="320"/>

**Ing. Ariel Luján Giamportone**

| | |
|---|---|
| 🎓 **Affiliation** | Universidad Tecnológica Nacional — Facultad Regional Tierra del Fuego |
| 📊 **Field** | Data Science & AI for Sustainable Development |
| 🔬 **ORCID** | [0009-0000-1607-9743](https://orcid.org/0009-0000-1607-9743) |
| 💼 **LinkedIn** | [linkedin.com/in/agiamportone](https://www.linkedin.com/in/agiamportone/) |
| 💻 **GitHub** | [github.com/arielgiamportone](https://github.com/arielgiamportone) |
| 📚 **ResearchGate** | [Ariel-Lujan-Giamportone](https://www.researchgate.net/profile/Ariel-Lujan-Giamportone) |
| 💼 **Contact** | [LinkedIn](https://www.linkedin.com/in/agiamportone/) · [repository issues](https://github.com/arielgiamportone/fisheries-sustainability-mlops/issues) |

---

> 🐟 **Learning material:** If you want to learn these technologies in a guided way, see the course [Deep Learning y Redes Bayesianas para Pesquerías](https://github.com/PesquerosEnIA/curso-dl-bayesiano-pesquerias) from the [Pesqueros en IA](https://www.linkedin.com/company/110746012/) community.

---

⭐ If you found this project useful, consider giving it a star!

*Last updated: February 2026*
