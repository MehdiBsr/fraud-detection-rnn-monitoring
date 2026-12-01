# Fraud Detection with RNNs — Build & Monitor

An end-to-end project that **builds** a recurrent neural network (GRU/LSTM) to detect fraudulent card transactions from each customer's transaction history, then **monitors** it as if it were deployed in production — tracking performance decay, data drift and concept drift over time.

> 🚧 **Status:** In progress. This README currently describes the plan; sections will be updated with results as they are completed.

---

## 🎯 Goals

1. **Build** a sequence model that uses a card's recent transaction history to predict whether the latest transaction is fraudulent.
2. **Prove the sequences add value** by comparing the RNN against a non-sequential baseline (XGBoost / logistic regression).
3. **Monitor** the model after "deployment": track precision, recall, PR-AUC and calibration month by month, slice performance by channel, region and customer segment, and detect data and concept drift.
4. **Generalise** the pipeline so it can run on multiple fraud datasets with minimal changes.

## 💡 Why this project

- Most fraud-detection projects classify single transactions. Real fraud often shows up as **unusual behaviour over time**: a burst of transactions, a sudden change in spending or location. An RNN can learn those patterns.
- Most student projects stop at training. In industry, models **degrade after deployment** as customer behaviour and fraud tactics change. This project also covers the post-deployment monitoring that data scientists at banks actually do.

---

## 📊 Datasets

| Dataset | Role | Size | Per-customer IDs | Time span | Notes |
|---|---|---|---|---|---|
| **Sparkov** – Credit Card Transactions Fraud Detection (Kaggle, kartik2112) | Primary dataset | ~1.85M transactions, 1,000 customers, 800 merchants | ✅ `cc_num` | Jan 2019 – Dec 2020 | Simulated; good size for a laptop; 2-year span fits the time split |
| **IBM TabFormer** | Second dataset (generalisation) | ~24M transactions, 20,000 users | ✅ `User` + `Card` | Multi-year | Fraud < 1%; contains real distribution shift; use a subset of users |
| **PaySim** (Kaggle, ealaxi/paysim1) | Optional | ~6.3M transactions | ⚠️ `nameOrig` (very short histories) | 30 days | Do **not** use balance columns (leak the label) |

Not used: the ULB "Credit Card Fraud Detection" dataset (PCA features, no customer IDs, only 2 days, so no sequences and nothing to monitor over time).

---

## 🗓️ Time split

The data is split **by time, never randomly**, so the model never sees the future:

| Period | Example (Sparkov) | Used for |
|---|---|---|
| **Training** | Jan – Sep 2019 | Train the RNN and the baseline |
| **Baseline** | Oct – Dec 2019 | Evaluate, choose the decision threshold; the "healthy" reference for monitoring |
| **Production** | Jan – Dec 2020 | Simulated live deployment: score month by month and monitor |

---

## 🧠 Approach

### Phase 1 — Build

1. **Exploration:** fraud rate overall and per month, transactions per card, fraud vs normal patterns (amount, category, hour, location).
2. **Data preparation:**
   - Sort by card and time.
   - Feature engineering: log amount, encoded category, hour of day, time since the card's previous transaction, customer–merchant distance, customer age.
   - Scale using statistics from the training period only.
3. **Sequences:** for each transaction, the input is the card's last *N* transactions (e.g. N = 10, padded); the label is whether the latest one is fraud.
4. **Model:** category embedding → GRU (1–2 layers, ~64 units) → dense → sigmoid.
5. **Training:** class weights for the imbalance; early stopping on validation PR-AUC.
6. **Evaluation:** precision, recall, F1, PR-AUC; threshold chosen from the precision–recall curve; comparison with an XGBoost baseline.

### Phase 2 — Monitor

7. **Scoring:** run the trained model on each production month and save a predictions table (transaction ID, timestamp, month, score, true label, channel, region, segment, features).
8. **Performance over time:** precision, recall, PR-AUC and calibration (reliability curve, Brier score) per month.
9. **Slice analysis:** the same metrics by:
   - **Channel:** online (`*_net` categories) vs in-store (`*_pos`)
   - **Region:** state / grouped regions
   - **Customer segment:** age band, gender
10. **Drift detection:**
    - Data drift: PSI and KS tests per feature, baseline vs each production month
    - Concept drift: performance drops while inputs stay stable; changes in fraud rate
    - Feature importance shift: permutation importance, baseline vs production
11. **Injected drift test:** deliberately introduce drift (e.g. a new fraud pattern, shifted amounts) into a copy of the production data and verify that the monitoring catches it.
12. **Diagnosis report:** what degraded, when, where and why, plus recommendations (retrain, adjust threshold, etc.).

---

## 📏 Metrics

| Metric | Why |
|---|---|
| **Precision** | Of the transactions flagged as fraud, how many really were: controls false alarms for customers |
| **Recall** | Of all real fraud, how much was caught: controls money lost |
| **PR-AUC** | Threshold-independent summary; suitable for heavily imbalanced data |
| **F1** | Balance between precision and recall at the chosen threshold |
| **Calibration / Brier score** | Whether predicted probabilities can be trusted as real risk levels |
| **PSI / KS statistic** | How far feature distributions have drifted from the baseline |

> ⚠️ **Accuracy is not used.** With fraud below 1% of transactions, a model that predicts "not fraud" every time scores ~99% accuracy while catching nothing.

---

## 🔌 Multi-dataset design

Each dataset has an **adapter** that converts it into one standard table. Everything after that (sequences, model, training, monitoring) only uses the standard columns.

| Standard column | Sparkov | TabFormer | PaySim |
|---|---|---|---|
| `account_id` | `cc_num` | `User` + `Card` | `nameOrig` |
| `timestamp` | `trans_date_trans_time` | `Year` / `Month` / `Day` / `Time` | `step` |
| `amount` | `amt` | `Amount` | `amount` |
| `category` | `category` | `MCC` | `type` |
| `channel` | `_net` / `_pos` suffix of `category` | `Use Chip` | `type` |
| `is_fraud` | `is_fraud` | `Is Fraud?` | `isFraud` |

Adding a new dataset = one new adapter file + one config file. The model is **retrained** for each dataset; the code is reused.

---

## 📁 Project structure

```
fraud-detection-rnn/
├── README.md
├── requirements.txt
├── configs/
│   ├── sparkov.yaml          # file paths, split dates, sequence length
│   └── tabformer.yaml
├── data/                     # raw + processed data (git-ignored)
├── notebooks/
│   ├── 01_exploration.ipynb
│   └── 02_monitoring_report.ipynb
├── src/
│   ├── adapters/
│   │   ├── sparkov.py
│   │   ├── tabformer.py
│   │   └── paysim.py
│   ├── data_prep.py          # features, time split, sequences
│   ├── model.py              # GRU / LSTM
│   ├── train.py
│   ├── evaluate.py           # metrics, threshold, baseline comparison
│   ├── score.py              # → predictions table for monitoring
│   ├── metrics.py            # performance over time and by slice
│   └── drift.py              # PSI, KS, feature importance shift
└── reports/                  # plots and drift reports
```

---

## ✅ Roadmap

**Phase 1 — Build**
- [ ] Download Sparkov dataset
- [ ] Exploration notebook (fraud rate, transactions per card, patterns)
- [ ] Sparkov adapter → standard table
- [ ] Feature engineering + time split
- [ ] Sequence building
- [ ] GRU model
- [ ] Training with class weights + early stopping
- [ ] Evaluation + threshold selection
- [ ] XGBoost baseline comparison

**Phase 2 — Monitor**
- [ ] Score production months → predictions table
- [ ] Monthly performance + calibration plots
- [ ] Slice analysis (channel, region, segment)
- [ ] Data drift (PSI, KS)
- [ ] Concept drift + feature importance shift
- [ ] Injected drift test
- [ ] Diagnosis report

**Phase 3 — Generalise**
- [ ] TabFormer adapter + config
- [ ] Train and monitor on TabFormer
- [ ] Compare results across datasets

---

## 📈 Results

*To be added.*

## ▶️ How to run

*To be added.*

## 🛠️ Tech stack

Python · pandas · NumPy · PyTorch (or TensorFlow/Keras) · scikit-learn · XGBoost · Matplotlib / Seaborn · SciPy
