# Student Dropout Risk Prediction (ML Capstone)

This repository presents an end-to-end machine learning solution to predict student dropout risk in higher education institutions. The objective is to enable early, ethical, and explainable interventions that improve student outcomes while supporting institutional sustainability.

The project demonstrates the full ML lifecycle, from problem framing and exploratory analysis to modelling, evaluation, explainability, and fairness auditing.


## Business Problem

Student dropout negatively impacts:
- Tuition revenue and financial planning
- Institutional rankings and funding
- Student wellbeing and long-term outcomes

Traditional interventions are often reactive. This project builds an AI-driven early warning system to identify at-risk students early enough for meaningful support.


## Machine Learning Task

- Task type: Binary classification  
- Target:  
  - `1` = Dropout  
  - `0` = Non-dropout (Graduate / Enrolled)
- Primary evaluation metric: PR-AUC  
  (chosen due to strong class imbalance)


## Dataset

- Source: - https://www.kaggle.com/datasets/thedevastator/higher-education-predictors-of-student-retention?resource=download (student dropout dataset used in the capstone)
- Size: 4,424 student records  
- Feature types:
  - Academic performance (grades, approvals, enrolments)
  - Demographics
  - Financial indicators (debtor status, tuition payment)


## Approach Overview

### 1. Data Preprocessing
- Median imputation (numeric features)
- Mode imputation (categorical features)
- StandardScaler for numeric features
- OneHotEncoding for categorical features
- Stratified 80/20 train–test split

### 2. Feature Engineering
Domain-driven features aligned with intervention timing:
- Semester approval rates (approved / enrolled)
- Grade trajectory between semesters
- Financial stress indicators (debtor, tuition overdue)

### 3. Models Trained
- Logistic Regression (interpretable baseline)
- Decision Tree
- Random Forest (best-performing)


## Model Performance (Test Set)

| Model              | PR-AUC 	| ROC-AUC 	| Precision 	| Recall 	| F1 	|
|--------------------|----------|---------------|---------------|---------------|-------|
| Random Forest      | 0.91     | 0.93 		| 0.78 		| 0.82 		| 0.80 	|
| Logistic Regression| 0.90 	| 0.93 		| 0.76 		| 0.80 		| 0.78 	|
| Decision Tree      | 0.85 	| 0.91 		| 0.70 		| 0.74 		| 0.72 	|

> Why PR-AUC?  
Dropout is a minority class. PR-AUC better reflects the model’s ability to correctly identify at-risk students without being misled by majority-class accuracy.


## Explainability & Ethics

### Explainability
- Global feature importance shows academic performance dominates predictions
- Local explanations indicate multi-factor decision logic
- PDP/ICE analysis confirms stable, monotonic relationships

### Bias & Fairness Auditing
Audited across:
- Gender
- Age groups
- Financial stress indicators
- Scholarship status

Fairness metrics used:
- Demographic parity
- Equalised odds
- Disparate impact ratio

Key finding:  
Observed disparities are contextually explainable (structural risk factors), not driven by sensitive attributes directly.


## Ethical Safeguards

- Human-in-the-loop decision making
- Predictions used to prioritise support, not penalise students
- Regular fairness audits and retraining recommended


## How to Run (Reproducible)

```bash
pip install -r requirements.txt
python -m src.train --data data/raw/kaggle_student_dropout.csv
python -m src.evaluate --data data/raw/kaggle_student_dropout.csv --models models
```


## Repository Structure

```
src/        → training & evaluation scripts  
models/     → saved trained models  
data/raw/   → raw dataset (or placeholder)  
reports/    → written deliverables (Final Report, EDA, Bias & Fairness Analysis)  
slides/     → technical & business presentations  
```


## Key Deliverables Included

*   Final Report: Capstone - Student Dropout Risk (covering Steps 1-5)
*   EDA & Feature Engineering Report (Step 3)
*   Model training & comparison (Step 4)
*   Bias & Fairness Analysis Report (Step 5)
*   Technical & business slide decks (Step 6)


## Outcome

This project demonstrates how explainable, ethical AI can support student success initiatives by enabling early, targeted, and responsible interventions.

