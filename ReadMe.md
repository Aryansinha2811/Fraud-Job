# FraudScan — Neural Job Posting Detector

> AI-powered recruitment fraud detection engine. Paste a job description or upload a CSV dataset — FraudScan tells you if it's real.

![Version](https://img.shields.io/badge/version-2.5.0-brightgreen)
![Stack](https://img.shields.io/badge/stack-React%20%2B%20Flask-blue)
![Dataset](https://img.shields.io/badge/dataset-EMSCAD-orange)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Manual Scan — Example Inputs](#manual-scan--example-inputs)
- [CSV Batch Mode](#csv-batch-mode)
- [API Reference](#api-reference)
- [How It Works](#how-it-works)
- [Output Files](#output-files)
- [Known Limitations](#known-limitations)
- [Author](#author)

---

## Overview

FraudScan is a full-stack machine learning application that detects fraudulent job postings. It combines **TF-IDF text vectorization**, **structured feature engineering**, and an **ensemble of Random Forest + Gradient Boosting** classifiers trained on the EMSCAD (Employment Scam Aegean Corpus and Dataset) dataset.

The app has two modes:

| Mode | Description |
|------|-------------|
| **Manual Scan** | Paste any job description text and get an instant fraud verdict |
| **CSV Batch** | Upload a labeled dataset CSV to train the ML pipeline and view full analytics |

When no CSV model has been trained yet, Manual Scan falls back to a **heuristic rule engine** that scores postings based on linguistic red flags.

---

## Features

- **Dual-engine detection** — ML ensemble (post CSV training) or heuristic fallback
- **Live confidence gauge** — semi-circle visual showing fraud probability
- **Signal flags** — explains *why* a posting was flagged (suspicious keywords, caps abuse, etc.)
- **RF vs GB breakdown** — individual model probabilities shown side by side
- **Full CSV analytics dashboard** — confusion matrices, ROC curves, SHAP explainability, feature importance
- **Real-time progress tracking** — live pipeline step + percentage during CSV training
- **Model status indicator** — nav badge shows whether ML or heuristic engine is active
- **Outputs saved locally** — all charts and results JSON exported to `~/Downloads/FraudJobs/Outputs/`

---

## Tech Stack

### Frontend
- **React 18** with TypeScript
- **Tailwind CSS** for styling
- **Vite** as the build tool

### Backend
- **Flask** (Python) REST API
- **scikit-learn** — TF-IDF, Random Forest, Gradient Boosting
- **imbalanced-learn** — SMOTE for class balancing
- **SHAP** — model explainability
- **matplotlib + seaborn** — chart generation
- **pandas + numpy** — data processing
- **flask-cors** — cross-origin support

---

## Project Structure

```
fraudscan/
├── frontend/
│   └── src/
│       └── App.tsx          # Main React component (all UI + API logic)
│
├── backend/
│   └── app.py               # Flask API (ML pipeline + prediction endpoints)
│
└── README.md
```

---

## Getting Started

### Prerequisites

- Node.js v18+
- Python 3.9+
- pip

### 1. Clone the repository

```bash
git clone https://github.com/Aryansinha2811/fraudscan.git
cd fraudscan
```

### 2. Install backend dependencies

```bash
cd backend
pip install flask flask-cors pandas numpy scikit-learn imbalanced-learn shap matplotlib seaborn scipy
```

### 3. Start the Flask backend

```bash
python app.py
```

You should see:
```
✅ FraudScan backend running at http://localhost:5000
📁 Outputs → ~/Downloads/FraudJobs/Outputs
🔍 POST /api/predict  — manual text scan
📊 POST /api/upload   — CSV batch pipeline
```

### 4. Install frontend dependencies

```bash
cd ../frontend
npm install
```

### 5. Start the React frontend

```bash
npm run dev
```

Open **http://localhost:5173** in your browser.

> **Note:** Both servers must be running simultaneously. The frontend talks to the backend at `http://localhost:5000`.

---

## Manual Scan — Example Inputs

Switch to **Manual Scan** tab, paste one of the examples below, and click **Initiate Analysis**.

---

### ✅ Example 1 — Legitimate Job Posting

```
Software Engineer — Backend (Python)
Acme Technologies Inc. | San Francisco, CA | Full-time | $130,000–$160,000/year

About Us:
Acme Technologies is a Series B fintech startup building real-time payment infrastructure
for enterprise clients across North America. Founded in 2018, we have a team of 85 engineers
and are backed by Sequoia Capital and Andreessen Horowitz.

Role Overview:
We are looking for a Backend Software Engineer to join our Payments Core team. You will
design and maintain high-throughput APIs handling millions of transactions per day. You will
work closely with our infrastructure, product, and security teams to ship reliable,
well-tested services.

Responsibilities:
- Design and implement RESTful and gRPC microservices in Python (FastAPI / Django)
- Write and maintain comprehensive unit and integration test suites (pytest)
- Participate in on-call rotation and contribute to incident post-mortems
- Collaborate with product managers to scope technical requirements
- Review pull requests and mentor junior engineers

Requirements:
- 3+ years of professional backend development experience
- Strong proficiency in Python; familiarity with Go is a plus
- Experience with PostgreSQL, Redis, and message queues (Kafka or RabbitMQ)
- Understanding of REST API design, OAuth 2.0, and secure coding practices
- Bachelor's degree in Computer Science or equivalent practical experience

Benefits:
- Comprehensive health, dental, and vision insurance
- 401(k) with 4% company match
- $2,000 annual learning & development stipend
- Flexible remote work policy (2 days in-office per week)
- 20 days PTO + all federal holidays

To apply, submit your resume and a brief cover letter at careers.acmetechnologies.com.
We review all applications within 5 business days.
```

**Expected result:** ✅ **Low Risk / Verified** — detailed description, named company, transparent salary range, no urgency tactics, clear application process.

---

### 🚨 Example 2 — Fraudulent Job Posting

```
URGENT HIRING!!! Work From Home — Earn $5,000–$15,000 Per Month GUARANTEED!!!

No experience needed! No interview required! Start IMMEDIATELY!!!

We are looking for motivated individuals to join our exclusive team. This is a
LIMITED TIME opportunity — only 10 spots available APPLY NOW before it's too late!!!

What you will do:
- Process easy payments from home
- Refer friends and earn UNLIMITED commission
- Invest in our company growth fund to unlock higher earnings

Requirements:
- Must be 18+
- Access to a bank account for wire transfers
- Small registration fee required ($49.99) to receive your starter kit
- No background check needed!!!

GUARANTEED passive income from day one. Easy money with just 2 hours per day.
We pay WEEKLY directly to your account. This is not a scam — 100% legitimate!!!

To apply send your full name, home address, bank account details, and a copy of
your government ID to: jobs_hiring2026@gmail.com
```

**Expected result:** 🚨 **High Risk / Fraudulent** — multiple signal flags triggered: suspicious keywords (`urgent`, `guaranteed`, `no experience`, `work from home`, `earn`, `easy money`, `unlimited`, `apply now`, `limited`, `wire transfer`), excessive exclamation marks, vague/unrealistic salary, registration fee request, requests for sensitive personal information.

---

## CSV Batch Mode

### Dataset Format

Your CSV must include the following columns (matches the EMSCAD schema):

| Column | Type | Description |
|--------|------|-------------|
| `title` | string | Job title |
| `company_profile` | string | About the company |
| `description` | string | Full job description |
| `requirements` | string | Qualifications required |
| `benefits` | string | Benefits offered |
| `salary_range` | string | Salary (can be empty) |
| `employment_type` | string | Full-time, Part-time, etc. |
| `required_experience` | string | Experience level |
| `required_education` | string | Education requirement |
| `telecommuting` | 0 or 1 | Remote work flag |
| `has_company_logo` | 0 or 1 | Logo present |
| `has_questions` | 0 or 1 | Screening questions |
| `fraudulent` | 0 or 1 | **Label** — 1 = fraud |

### Running a Batch Analysis

1. Switch to the **CSV Batch** tab
2. Click the upload zone and select your `.csv` file
3. Click **Run ML Pipeline**
4. Watch the live progress bar as the pipeline runs through all stages
5. When complete, explore the results dashboard — switch between chart tabs to view Distribution, Confusion Matrices, Metrics Comparison, ROC Curves, Feature Importance, and SHAP explainability

> After a successful CSV run, the **Manual Scan** mode upgrades from heuristic to **ML ensemble** automatically for the rest of the session.

---

## API Reference

All endpoints served at `http://localhost:5000`.

### `POST /api/predict`
Manual text prediction.

**Request body:**
```json
{ "text": "Job description text here..." }
```

**Response:**
```json
{
  "is_fraud": true,
  "confidence": 0.87,
  "fraud_prob": 0.87,
  "method": "heuristic",
  "flags": ["Suspicious keywords: urgent, guaranteed, easy money", "Excessive exclamation marks (11)"],
  "model_used": "Rule-based (no CSV model trained yet)"
}
```

When ML model is active, response also includes:
```json
{
  "method": "ml",
  "rf_prob": 0.84,
  "gb_prob": 0.90,
  "model_used": "Random Forest + Gradient Boosting ensemble"
}
```

---

### `POST /api/upload`
Upload a CSV to start the ML training pipeline.

**Request:** `multipart/form-data` with field `file` containing the `.csv`

**Response:**
```json
{ "message": "Analysis started", "file": "dataset.csv" }
```

---

### `GET /api/status`
Poll pipeline progress.

**Response:**
```json
{
  "status": "running",
  "progress": 68,
  "step": "Training Gradient Boosting...",
  "error": null,
  "model_trained": false
}
```

`status` values: `idle` | `running` | `done` | `error`

---

### `GET /api/results`
Fetch full results after pipeline completes (includes base64-encoded chart images).

---

### `POST /api/reset`
Reset the pipeline state back to idle.

---

## How It Works

```
Raw Text / CSV
      │
      ▼
Text Preprocessing
(combine title + description + requirements + benefits)
      │
      ▼
Feature Extraction
├── TF-IDF (5,000 features, bigrams, sublinear TF)
└── Structured features (16 engineered signals)
    ├── has_salary, has_company_profile, has_requirements
    ├── desc_length, caps_ratio, exclamation_count
    ├── suspicious_keywords (17 red-flag phrases)
    └── employment_type_enc, experience_enc, education_enc
      │
      ▼
SMOTE — oversample minority (fraud) class
      │
      ▼
Train Ensemble
├── Random Forest (100 trees, max_depth=20)
└── Gradient Boosting (100 estimators, lr=0.1, max_depth=4)
      │
      ▼
Evaluate + Visualize
(accuracy, precision, recall, F1, AUC-ROC, SHAP)
      │
      ▼
Prediction
(average RF + GB probability → threshold 0.5)
```

---

## Output Files

After a CSV run, the following are saved to `~/Downloads/FraudJobs/Outputs/`:

| File | Description |
|------|-------------|
| `results.json` | Metrics summary for both models |
| `fig1_class_distribution.png` | Legitimate vs Fraudulent bar chart |
| `fig2_confusion_matrices.png` | Confusion matrices for RF and GB |
| `fig3_model_comparison.png` | Side-by-side metric comparison |
| `fig4_roc_curves.png` | ROC curves with AUC values |
| `fig5_feature_importance.png` | Top structured feature importances |
| `fig6_shap_importance.png` | SHAP mean absolute values |

---

## Known Limitations

- **Session-only model** — the trained ML model lives in memory and resets when the Flask server restarts. There is no model persistence (pickle/joblib) yet.
- **Heuristic fallback is basic** — without a trained model, Manual Scan relies on keyword matching and simple text statistics. It will miss sophisticated fraud.
- **English only** — the TF-IDF vectorizer uses English stop words; non-English postings may give unreliable results.
- **SMOTE on sparse matrices** — for very large datasets, SMOTE can be memory-intensive. Reduce `max_features` in TfidfVectorizer if you hit memory limits.
- **Single-user backend** — only one CSV pipeline can run at a time (`job_state` is a global dict).

---

## Author

**Aryan Sinha** — [github.com/Aryansinha2811](https://github.com/Aryansinha2811)

Built for academic research and portfolio demonstration using the EMSCAD dataset.

---

*FraudScan — because no one should lose time or money to a fake job.*