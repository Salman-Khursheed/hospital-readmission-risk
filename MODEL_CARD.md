# Model card: 30-day readmission risk (v1)

## What it does

Given one hospital stay of a diabetic patient, the model estimates the probability that the patient is readmitted within 30 days of discharge. A hospital would use the score to decide who gets a follow-up call or visit after discharge. A high score means *offer extra follow-up*; it is never a reason to deny or reduce care.

## Model

- `HistGradientBoostingClassifier` (scikit-learn 1.9.1; learning rate 0.05, up to 500 trees, early stopping ended at 125) inside a pipeline with `StandardScaler` for 11 numeric fields and `OneHotEncoder` for 19 categorical fields (120 model columns).
- Baseline: logistic regression on the same inputs.
- Decision threshold: **0.18**, the value that maximises net savings on out-of-fold training predictions (5 folds grouped by patient), with the cost assumptions below. Theory gives a break-even risk of 500 / (0.18 x 15,000) = 0.185.
- Rebuilt end to end by `python -m readmission.pipeline all`; the rebuilt model gives the same test predictions as the V1 notebooks.

## Data

- [Diabetes 130-US Hospitals for Years 1999-2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008), UCI Machine Learning Repository, CC BY 4.0. Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). DOI [10.24432/C5230J](https://doi.org/10.24432/C5230J).
- 101,766 encounters from 130 US hospitals. After removing 2,423 encounters that ended in death or hospice and 3 with unknown gender: 99,340 encounters, 69,987 patients.
- Target: readmitted in under 30 days = 1. Base rate 11.39%.
- Split: grouped by patient, so no patient is in both sets. Train 79,472 encounters; test 19,868.
- The app shows 25 test-set patients with their identifiers removed.

## Performance (test set, never used for training or threshold choice)

| Measure | Gradient boosting | Logistic regression |
|---|---|---|
| ROC-AUC | 0.678 | 0.670 |
| PR-AUC (random = 0.114) | 0.237 | 0.218 |

At threshold 0.18 the model flags 12.3% of patients, catches 27.7% of readmissions (recall), and 25.7% of flagged patients are readmitted (precision). The false positive rate is 10.3%.

## Cost assumptions

| Assumption | Value | Basis |
|---|---|---|
| Cost of one readmission | $15,000 | Assumption, in the range of US inpatient stay costs |
| Cost of one follow-up | $500 | Assumption |
| Share of readmissions a follow-up prevents | 18% | Pooled relative risk 0.82 in a meta-analysis of 42 trials of peri-discharge interventions ([Leppin et al., 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC4249925)) |

Net savings = readmissions caught x 18% x $15,000 - patients flagged x $500. At 0.18 this is about **$23,700 per 1,000 discharges** on the test set. The figure illustrates the method; it is not a forecast for a real hospital.

## Fairness (test set, threshold 0.18)

- **Age:** recall is 36.1% for patients under 50, 28.7% for 50-69 and **24.4% for 70+**, although 70+ has the highest readmission rate. The 95% intervals for under-50 and 70+ do not overlap. False positive rates are similar across age groups.
- **Race:** recall for African American (27.8%) and Caucasian (27.4%) patients is close. Other groups have too few readmissions in the test set to judge.
- **Gender:** recall 26.8% (female) and 28.7% (male); the intervals overlap.
- Refitting without race leaves test ROC-AUC unchanged, so the model does not rely on race directly.

## Intended use

- A teaching and portfolio demo of risk scoring with a cost-based threshold and a fairness check.
- Not for clinical use. It has not been validated on current data or in any hospital.

## Limitations

- Modest predictive power (ROC-AUC 0.68). Social support, medication adherence and access to follow-up are not in the data.
- Data from 1999-2008; care and coding have changed since.
- Patients aged 70+ are under-served at a single threshold. Fixing that is a policy choice as much as a technical one.
- SHAP reasons explain the model, not the patient: prior visits mark sicker patients; they do not cause readmission.
- The cost figures are assumptions; the threshold page lets you change them.
