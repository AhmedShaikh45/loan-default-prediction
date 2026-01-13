# 🏦 Loan Default Prediction using Machine Learning

## 📌 Project Overview
This project builds an **end-to-end credit risk prediction system** to identify whether a loan applicant is likely to default.  
The objective is to **maximize detection of risky borrowers** while maintaining strong overall model performance — a real-world priority in banking and lending.

The project compares **Logistic Regression, Random Forest, and XGBoost**, showing clear performance improvements through proper preprocessing, class imbalance handling, and model selection.

---

## 🎯 Problem Statement
Loan defaults cause significant financial losses for lending institutions.  
Accurately predicting default risk enables lenders to:
- Reduce credit losses
- Improve approval decisions
- Price loans more effectively

**Key question:**  
> Can we accurately predict loan default using borrower and loan characteristics?

---

## 📊 Dataset Description
The dataset contains **32,416 loan records** with demographic, financial, and credit-history features.

### 🔢 Features
| Feature | Description |
|------|-----------|
| person_age | Applicant age |
| person_income | Annual income |
| person_home_ownership | RENT / OWN / MORTGAGE |
| person_emp_length | Employment length (years) |
| loan_intent | Purpose of loan |
| loan_grade | Loan risk grade |
| loan_amnt | Loan amount |
| loan_int_rate | Interest rate |
| loan_percent_income | Loan-to-income ratio |
| cb_person_default_on_file | Prior credit default (binary) |
| cb_person_cred_hist_length | Credit history length |
| loan_to_income | Engineered feature |

### 🎯 Target Variable
- **loan_status**
  - `1` → Default  
  - `0` → Non-default  

---

## 🧠 Methodology

### 1️⃣ Exploratory Data Analysis (EDA)
- Default rate by loan grade
- Income vs default analysis
- Loan amount distribution
- Risk trend analysis

### 2️⃣ Feature Engineering
- Binary encoding of default history
- Loan-to-income ratio
- Separation of numerical and categorical features

### 3️⃣ Preprocessing Pipeline
- **StandardScaler** for numerical features
- **OneHotEncoder** for categorical features
- Implemented using `ColumnTransformer` to prevent data leakage

### 4️⃣ Model Training
Models evaluated:
- Logistic Regression (baseline & balanced)
- Random Forest
- **XGBoost (final model)**

Class imbalance handled using:
- `class_weight='balanced'`
- `scale_pos_weight` in XGBoost

---

## 🚀 Model Performance

### 🔥 Final Model: XGBoost
| Metric | Score |
|------|------|
| **Accuracy** | **91%** |
| **ROC-AUC** | **0.945** |
| Precision (Default) | 0.80 |
| Recall (Default) | 0.79 |
| F1-score (Default) | 0.79 |

**ROC-AUC of 0.945** indicates excellent separation between defaulters and non-defaulters, making the model highly effective for credit-risk decisioning.

---

## 📊 Model Comparison

| Model | Accuracy | Default Recall | ROC-AUC |
|-----|---------|---------------|--------|
| Logistic Regression | 0.87 | 0.56 | 0.88 |
| Logistic Regression (Balanced) | 0.82 | 0.78 | 0.88 |
| Random Forest | 0.85 | 0.74 | 0.89 |
| **XGBoost** | **0.91** | **0.79** | **0.945** |

---

## 🏦 Business Insights
- Higher recall for defaulters reduces financial risk
- Slightly lower precision is acceptable compared to approving risky borrowers
- XGBoost provides the best trade-off between risk detection and approval accuracy

> Logistic Regression can serve as a baseline model in regulated environments, with XGBoost acting as a challenger model.

---

## 🛠 Tech Stack
- Python
- pandas, numpy
- scikit-learn
- XGBoost
- matplotlib, seaborn

---

## 📁 Project Structure

├── data/
│ └── loan_data.csv
├── notebooks/
│ ├── 01_eda.ipynb
│ ├── 02_feature_engineering.ipynb
│ └── 03_modeling.ipynb
├── src/
│ └── train_pipeline.py
├── README.md
└── requirements.txt


---

## 📌 Key Takeaways
- Proper preprocessing pipelines prevent data leakage
- Handling class imbalance is critical in credit risk modeling
- XGBoost significantly outperforms linear models
- Evaluation metrics must align with business objectives

---

## 📈 Future Enhancements
- SHAP-based model explainability
- Cost-sensitive threshold optimization
- Time-based validation
- Model monitoring and drift detection

---

## 👤 Author
**Ahmed**  
Aspiring Data Scientist | Machine Learning | Credit Risk Modeling  

---

⭐ If you found this project useful, consider giving it a star!
