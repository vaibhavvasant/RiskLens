# RiskLens: Credit Risk Analysis

## Overview

RiskLens is a machine learning project focused on predicting loan default risk using financial and behavioral data. The objective is to build a reliable model that can assist financial institutions in identifying high-risk applicants and making data-driven lending decisions.

---

## Tech Stack

* Python
* Pandas, NumPy
* Scikit-learn
* Matplotlib, Seaborn
* PyCaret

---

## Dataset

The dataset consists of applicant-level financial and credit-related attributes, including:

* Income, Age, Employment Length
* Loan Amount, Interest Rate
* Credit History Length
* Past Default History
* Loan Intent

The target variable represents loan status, indicating whether an applicant is likely to default.

---

## Methodology

The project follows a structured machine learning pipeline:

1. Data Cleaning and Preprocessing
2. Exploratory Data Analysis (EDA)
3. Feature Engineering
4. Model Training using multiple algorithms:

   * Random Forest
   * Gradient Boosting
   * K-Nearest Neighbors
5. Hyperparameter Tuning
6. Model Evaluation using:

   * Precision, Recall, F1 Score
   * ROC-AUC Curve

---

## Design Choices

* **Precision prioritized** to minimize false positives, ensuring reliable applicants are not incorrectly rejected
* **Ensemble models used** due to strong performance on structured/tabular data
* **Comparison with PyCaret** to validate model performance through AutoML techniques
* **Evaluation beyond accuracy** using ROC-AUC and Precision-Recall trade-offs

---

## Results

* Accuracy: 93.22%
* Precision: 93.96%
* Recall: 73.65%
* F1 Score: 82.58%
* ROC-AUC: 0.94

---

## Performance Analysis

* High precision indicates strong reliability in predicting high-risk applicants
* Moderate recall suggests some defaulters are not captured
* ROC-AUC score demonstrates effective class separation

### Confusion Matrix

* True Negatives: 2482
* False Positives: 28
* False Negatives: 227
* True Positives: 522

The model minimizes false positives, which is critical in financial systems to avoid rejecting trustworthy applicants.

---

## Project Structure

```
RiskLens-Credit-Risk-Analysis/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   ├── scikit_model.ipynb
│   └── pycaret_model.ipynb
├── outputs/
├── src/ (optional)
├── README.md
├── requirements.txt
```

---

## How to Run

### Run using Jupyter Notebook

1. Install dependencies:
   pip install -r requirements.txt

2. Launch Jupyter Notebook:
   jupyter notebook

3. Open and run:
   scikit_model.ipynb

---

## Future Improvements

* Improve recall through threshold tuning
* Experiment with advanced models such as XGBoost and LightGBM
* Deploy the model as an API or interactive dashboard

---

## Conclusion

RiskLens demonstrates how machine learning can be effectively applied to credit risk assessment. The model achieves strong performance and provides a foundation for building more advanced, production-ready financial risk systems.
