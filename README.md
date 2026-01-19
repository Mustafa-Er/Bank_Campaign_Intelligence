# 🏦 Bank Marketing Campaign Prediction

[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit Learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-EA4335?style=for-the-badge)](https://xgboost.readthedocs.io/)
[![CatBoost](https://img.shields.io/badge/CatBoost-FFCC00?style=for-the-badge)](https://catboost.ai/)
[![Kaggle](https://img.shields.io/badge/Kaggle-Competition-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](https://www.kaggle.com/)

---

## 📋 Project Overview

This project predicts whether bank clients will subscribe to a **term deposit** based on direct marketing campaign data from a Portuguese banking institution. The analysis employs comprehensive exploratory data analysis (EDA), rigorous statistical testing, and advanced machine learning models to identify key predictors of subscription behavior.

> **Competition**: [Playground Series S5E8](https://www.kaggle.com/competitions/playground-series-s5e8)  
> **Dataset**: 750,000 client records with 17 features  
> **Goal**: Binary classification - predict term deposit subscription (yes/no)

### 📥 Dataset Access

The dataset is available on Kaggle. Download it from the competition page:

🔗 **[Download Dataset](https://www.kaggle.com/competitions/playground-series-s5e8/data)**

**Files included:**
- `train.csv` - Training data (750,000 records)
- `test.csv` - Test data for predictions
- `sample_submission.csv` - Submission format

---

## 🎯 Key Findings

### 💎 Top Predictors (Ranked by Predictive Power)

| Feature | Impact | Cramér's V | Key Insight |
|---------|--------|------------|-------------|
| **Duration** | 🔥 Extreme | N/A | Subscribers have **3x longer call duration** (650s vs 200s) - strongest predictor but has **data leakage** |
| **Balance** | 💰 Very High | N/A | Subscribers show **2x higher average balance** (€2,100 vs €1,100) |
| **Poutcome** | ⭐ Very High | 0.2149 | Previous campaign **success** strongly predicts current subscription |
| **Contact** | 📱 Medium | 0.0846 | **Cellular** contacts show higher engagement than telephone |
| **Month** | 📅 Medium | 0.0691 | **Seasonality effects** - Q4 shows higher conversion |
| **Campaign** | ⚠️ Weak (Inverse) | 0.0217 | **Paradox**: More contacts = lower subscription (quality > quantity) |

### 🔍 Critical Insights

**Duration Dominance**:  
Subscribers cluster at 500-2,500 second duration range across all demographics. Pattern holds independently of balance, age, or other features.

**Campaign Fatigue Effect**:  
Excessive contact attempts (10-40+) correlate with **rejection**, not conversion. Optimal strategy: 1-3 targeted contacts.

**Balance-Duration Synergy**:  
Financial capacity matters, but **insufficient alone**. High balance + short duration = low conversion. Low balance + long duration = potential conversion.

**Age Irrelevance**:  
Near-identical age distributions for subscribers vs non-subscribers (minimal discriminative power).

---

## 📊 Dataset Overview

### Feature Categories

| Category | Features | Description |
|----------|----------|-------------|
| **Demographics** | age, job, marital, education | Client background characteristics |
| **Financial** | balance, default, housing, loan | Financial status and obligations |
| **Campaign** | contact, day, month, duration, campaign, pdays, previous, poutcome | Marketing campaign interaction history |

### Target Distribution

- **Imbalanced Classes**: 87.9% No (659,513) vs 12.1% Yes (90,487)
- **Challenge**: Minority class prediction with high precision/recall requirements

---

## 🔬 Methodology

### 1️⃣ Exploratory Data Analysis (EDA)

#### Statistical Testing Framework

**Chi-Square Test of Independence**:
- Tests relationship existence between categorical features and target
- **Result**: All 9 categorical features showed significant relationships (p < 0.05)

**Cramér's V (Effect Size)**:
- Measures association strength (0-1 scale)
- **Ranking**: poutcome (0.21) > month (0.07) > contact (0.08)

**Two Proportion Z-Test**:
- Compares category-specific subscription rates vs overall 12.1% baseline
- **Example**: 'success' poutcome = 64.7% subscription vs 12.1% overall (highly significant)

#### Correlation Analysis

**Key Finding**: `pdays` ↔ `previous` = 0.562 (strongest correlation)
- Clients with more previous contacts have more recent contact history
- Other features show weak intercorrelations (< 0.15)

---

### 2️⃣ Feature Engineering
```python
# Feature Transformations
✅ Combined previous + campaign → sum_contacts (total touch points)
✅ Replaced pdays=-1 with 999 (special indicator for "never contacted")
✅ Duration segmentation: Rejected_Fast, Uncertain, Interested, Hot_Lead, Outlier_Long
✅ Log transformation: balance, duration (outlier handling)
✅ Merged categorical: job + education → job_education (interaction effects)
✅ Loan state aggregation: housing + loan + default → loan_state (0-3 scale)
✅ One-hot encoding: All categorical features
✅ Robust scaling: Numeric features (outlier-resistant normalization)
```

**Rationale**:
- **sum_contacts**: Captures total campaign exposure
- **Duration segments**: Non-linear relationship with subscription
- **job_education**: Professional + education level interaction
- **loan_state**: Aggregate debt burden indicator

---

### 3️⃣ Modeling & Cross-Validation

#### Model Architecture

| Model | Configuration | Rationale |
|-------|--------------|-----------|
| **Logistic Regression** | L1 ratio=0.1, SAGA solver, max_iter=1000 | Baseline linear model with L1 regularization |
| **Random Forest** | n_estimators=100, max_depth=10, min_samples_split=20 | Ensemble baseline with overfitting prevention |
| **XGBoost** | n_estimators=10000, max_depth=5, learning_rate=0.1, early_stopping=250 | Gradient boosting with histogram-based tree method |
| **CatBoost** | iterations=2000, depth=5, Logloss objective, early_stopping=250 | Optimized for categorical features, fast Plain boosting |

#### Cross-Validation Strategy

- **Method**: Stratified K-Fold (5 splits)
- **Train/Test Split**: 90/10 with stratification (preserves class distribution)
- **Early Stopping**: 250 iterations for boosting models (prevents overfitting)

---

## 📈 Results & Performance

### Model Comparison (Test Set - 5-Fold CV Average)

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC | Training Time |
|-------|----------|-----------|--------|----------|---------|---------------|
| **🥇 CatBoost** | **0.9290** | **0.7434** | **0.6310** | **0.6826** | **0.9608** | 77.8s |
| **🥈 XGBoost** | 0.9292 | 0.7421 | 0.6347 | 0.6842 | 0.9615 | 105.9s |
| Random Forest | 0.9162 | 0.7854 | 0.4225 | 0.5493 | 0.9518 | 18.3s |
| Logistic Regression | 0.9087 | 0.6852 | 0.4536 | 0.5458 | 0.9371 | 499.9s |

### 🏆 Winning Model: CatBoost

**Why CatBoost Won**:
- ⚡ **Fastest** training time among boosting models (77.8s vs 105.9s XGBoost)
- 🎯 **Balanced** precision-recall trade-off (74.3% precision, 63.1% recall)
- 📊 **Robust** performance across all folds (low variance)
- 🔧 Native categorical feature handling (no preprocessing needed)
- 🚀 Plain boosting type = faster convergence

**F1 Score Analysis**:
- CatBoost: **0.6826** (harmonic mean of precision & recall)
- Excels at **minority class detection** (12.1% positive class)
- Optimized for **imbalanced datasets** via Logloss objective

---

## 💡 Business Implications

### Actionable Recommendations

1. **Quality over Quantity** 🎯  
   - Limit campaigns to **1-3 contacts** per client
   - Excessive outreach (10+ contacts) causes campaign fatigue and rejection

2. **Duration as Engagement Proxy** ⏱️  
   - Train agents to extend meaningful conversations (500-2,500s sweet spot)
   - Short calls (<200s) = almost certain rejection
   - **Note**: Duration is post-call metric (real-time inapplicable) but validates engagement strategy

3. **Target High-Balance Clients** 💰  
   - Prioritize clients with €2,000+ average balance
   - Combine financial capacity screening with engagement quality

4. **Leverage Previous Success** 📈  
   - Clients with `poutcome='success'` have **5x conversion rate** (64.7% vs 12.1%)
   - Create VIP re-engagement campaigns for previous subscribers

5. **Cellular-First Strategy** 📱  
   - Cellular contacts outperform telephone (higher engagement + accessibility)

6. **Seasonal Timing** 📅  
   - Q4 campaigns (Oct-Dec) show higher conversion
   - Align with year-end financial planning behavior

---

## 🛠️ Technologies

### Core Libraries

| Category | Tools |
|----------|-------|
| **Data Manipulation** | Pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn |
| **Statistical Analysis** | SciPy (chi2_contingency, proportions_ztest), Statsmodels |
| **Machine Learning** | Scikit-learn (LogisticRegression, RandomForest, StratifiedKFold) |
| **Gradient Boosting** | XGBoost, CatBoost |
| **Preprocessing** | RobustScaler, MinMaxScaler, One-Hot Encoding |

---

## 🚀 Installation & Usage

### Prerequisites
```bash
# Install dependencies
pip install pandas numpy matplotlib seaborn scipy statsmodels scikit-learn xgboost catboost
```

### Download Dataset

1. Go to [Kaggle Competition Page](https://www.kaggle.com/competitions/playground-series-s5e8)
2. Click on **"Data"** tab
3. Download `train.csv`, `test.csv`, and `sample_submission.csv`
4. Place files in the project root directory

**Or use Kaggle API:**
```bash
# Install Kaggle CLI
pip install kaggle

# Download dataset (requires Kaggle API token)
kaggle competitions download -c playground-series-s5e8
unzip playground-series-s5e8.zip
```

### Run the Analysis
```python
# 1. Load data
df_train = pd.read_csv("train.csv", index_col="id")
df_test = pd.read_csv("test.csv", index_col="id")

# 2. Run EDA (statistical tests, visualizations)
analyze_all_categorical_features(df_train)

# 3. Feature engineering + preprocessing (see notebook)

# 4. Train models with 5-Fold CV
xgb_results = create_models(
    X=X_train, 
    y=y_train, 
    X_test=X_test, 
    y_test=y_test, 
    cv=StratifiedKFold(5), 
    model=XGBClassifier(...),
    model_name="XGBoost"
)

# 5. Generate predictions
model.fit(X_train, y_train)
predictions = model.predict(X_test)
```

---


## 📁 Project Structure
```
bank-campaign-intelligence/
│
├── train.csv                    # Training dataset (download from Kaggle)
├── test.csv                     # Test dataset (download from Kaggle)
├── sample_submission.csv        # Submission format (download from Kaggle)
├── notebook.ipynb               # Full analysis notebook
├── submission.csv               # Final predictions (generated)
├── .gitignore                   # Git ignore rules (excludes .csv files)
├── LICENSE                      # MIT License
└── README.md                    # This file
```

**Note**: CSV files are not included in the repository. Download them from the [Kaggle competition page](https://www.kaggle.com/competitions/playground-series-s5e8/data).

---

## 📊 Visualization Highlights

### 1. Balance vs Duration by Target
**Pattern**: Orange points (subscribers) concentrate at **500-2500s duration** across all balance levels. Green points (non-subscribers) dominate <500s regardless of wealth.

### 2. Age vs Campaign by Target
**Finding**: Inverse relationship - subscribers cluster at **1-10 campaigns**, non-subscribers at **10-40+ campaigns**. Age shows no moderating effect.

### 3. Hexbin Density Plots
**Insight**: Duration creates clear class separation. Balance + Age combinations show overlap (weaker predictors when paired).

---

## 🎓 Statistical Testing Details

### Chi-Square Test Example
```python
# Hypothesis
H₀: Feature is independent from subscription (no relationship)
H₁: Feature is associated with subscription

# Result for 'poutcome'
Chi² = 29,847.5, p-value < 0.001 → Reject H₀ (SIGNIFICANT)
Cramér's V = 0.2149 (MEDIUM-STRONG effect)
```

### Two Proportion Z-Test Example
```python
# Compare 'success' poutcome vs overall rate
Category: success    → 64.7% subscription
Overall population   → 12.1% subscription
Z-statistic: 142.3, p-value < 0.001 → HIGHLY SIGNIFICANT
Interpretation: Previous success predicts +52.6pp increase in conversion
```

---

## ⚠️ Important Notes

### Data Leakage Warning: Duration
- **Issue**: Duration only known **after call ends** (post-hoc knowledge)
- **Impact**: Cannot be used for **real-time predictions** during call
- **Model Use**: Valid for **retrospective analysis** and **agent training insights**
- **Solution**: Exclude duration from production models OR use as validation-only feature

### Class Imbalance
- **Ratio**: 7.3:1 (No:Yes)
- **Strategy**: Stratified sampling + class-aware metrics (F1, ROC-AUC > Accuracy)

---

## 👤 Author

**Mustafa Er**

[![GitHub](https://img.shields.io/badge/GitHub-100000?style=for-the-badge&logo=github&logoColor=white)](https://github.com/Mustafa-Er)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/mustafa-er-483983146/)
[![Kaggle](https://img.shields.io/badge/Kaggle-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](https://www.kaggle.com/aski1140)

---

## 📜 License

This project is open source and available for educational purposes.

---

## 🙏 Acknowledgments

- **Kaggle**: Playground Series S5E8 competition platform
- **Open Source Community**: Scikit-learn, XGBoost, CatBoost developers

---

<p align="center">
  <i>⭐ If you found this project insightful, please consider giving it a star!</i>
</p>
