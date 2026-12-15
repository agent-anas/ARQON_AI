# ARQON AI
Autonomous Research, Intelligence & Optimization Network
Intelligence Beyond Algorithms

#Project Overview

ARQON AI is an autonomous machine learning research and optimization platform integrating Automated Machine Learning, Agentic AI, Explainable AI, MLOps, Adaptive Experiment Intelligence, and Big Data Engineering.

#Core Systems

1. AutoML Engine
2. Autonomous Data Scientist
3. Adaptive Experiment Intelligence (AEI)
4. ModelGuard Monitoring System
5. Explainable AI Engine
6. Experiment Tracking and Model Registry
7. Big Data Processing Integration

#Technology Stack

- Python
- FastAPI
- React
- TypeScript
- PostgreSQL
- Scikit-learn
- XGBoost
- Optuna
- SHAP
- MLflow
- Ollama
- LangGraph
- Evidently AI
- Apache Spark
- Databricks

#Development Principles

- Free and open-source technologies.
- Local-first execution.
- Reproducible experiments.
- Explainable model decisions.
- Secure execution.
- Evidence-based optimization.

#AutoML Evaluation

Candidate models are selected using cross-validation on the training partition.
The holdout test partition is evaluated only for the selected model. When
using `preprocess_dataset`, pass its `X_train_raw`, `X_test_raw`, and
`preprocessor` values to `train_and_evaluate_models` so preprocessing is fit
independently within each CV fold.

#Dataset Profiling Safety

CSV profiling is capped at 64 MiB by default. Set
`ARQON_PROFILE_MAX_FILE_SIZE_BYTES` to a positive byte count to configure the
limit. Uploads above the profiling limit remain stored but cannot be profiled;
datasets are never silently truncated.

#Research Objective

Investigate whether historical machine learning experiment outcomes and production monitoring evidence improve future experiment prioritization while reducing computational cost without significantly reducing predictive performance.