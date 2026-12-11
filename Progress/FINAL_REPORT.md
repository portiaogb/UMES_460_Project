# Can AI Catch Diabetes Better Than a Glucose Test?

**Final Project Report: Diabetes Risk Screening with Logistic Regression**

Portia Ogbuja | CSDP 460, Introduction to Artificial Intelligence | December 2026

---

## Abstract

About 40 million people in the United States have diabetes, and more than 1 in 4 adults with diabetes do not know they have it (CDC). A single glucose-based test catches only about half of diabetes cases on its own (Duong et al., 2023). This project tests whether a logistic regression model that uses 8 routine health measurements can catch more diabetes cases than a simple clinical rule: flag anyone with a 2-hour glucose of 140 mg/dL or higher. Using the Pima Indians Diabetes Database (768 patients), I handled impossible zero values with median imputation, trained the model on 70% of patients, chose a decision cutoff on a 15% validation set, and tested once on the remaining 15%. On the test set, the model caught **68%** of diabetic patients (recall 0.68) compared with **46%** for the glucose rule, with slightly lower precision (0.70 vs. 0.76). The model answers the research question (it catches more cases) but did not reach the goal of 80% recall. The main limitations are the small test set and a single population.

---

## 1. Introduction

### 1.1 Topic

Diabetes is a condition in which blood sugar stays too high because the body cannot make enough insulin or cannot use it properly (MedlinePlus). Over time, high blood sugar raises the risk of damage to the eyes, kidneys, nerves and heart (NIDDK). It is also common and often missed: the CDC estimates that 40.1 million people in the U.S. had diabetes in 2023, and that 27.6% of adults with diabetes (about 11.0 million people) are undiagnosed (CDC). Screening tools that find these people earlier could prevent harm.

### 1.2 Problem statement

The standard tests doctors use are based on blood glucose. They are reliable when they say "positive," but they miss many cases. A 2023 meta-analysis compared common tests against the full 2-hour oral glucose tolerance test and found that a fasting glucose test (≥ 126 mg/dL) caught 49% of cases, an A1C test (≥ 6.5%) caught 51%, and either test being positive caught 64% (Duong et al., 2023). The single tests correctly cleared 96–98% of people without diabetes. In other words, a single glucose-based test catches only about half of cases, although it rarely gives false alarms. In my own data, a glucose ≥ 140 mg/dL rule showed the same pattern, catching 46–50% of diabetic patients.

The gap this project addresses is whether combining glucose with other routine measurements (such as BMI, age and family history) can catch more of the cases a glucose cutoff misses.

### 1.3 Research question

> Can a model using 8 routine health measurements catch more diabetes cases than a simple glucose rule (glucose ≥ 140 mg/dL)?

### 1.4 Success criterion

- **Recall ≥ 0.80** on the test set: catch at least 8 in 10 diabetic patients.
- **Precision above the glucose rule's**, so I judge that the model does not succeed only by flagging everyone.

I chose recall as the main metric because the goal of screening is to avoid missing sick people. A missed patient could go home thinking they are fine, while a false alarm leads to an extra test.

---

## 2. Data

| Item | Detail |
|---|---|
| Source | Pima Indians Diabetes Database (Smith et al., 1988), distributed through the UCI Machine Learning Repository and Kaggle. The notebook loads a public copy of the same file from GitHub (jbrownlee/Datasets), which has no header row, so column names are added in code |
| Patients | 768 women of Pima heritage, age 21 or older |
| Features (8) | Pregnancies, Glucose (2-hour oral glucose tolerance test), Blood pressure (diastolic), Skin thickness, Insulin (2-hour), BMI, Diabetes pedigree function (family history score), Age |
| Label | Outcome: 1 = diabetic, 0 = not diabetic |
| Class balance | 268 diabetic (34.9%), 500 not diabetic (65.1%) |

### 2.1 Data problem: impossible zeros

Five columns contained values of 0 that are impossible for a living person. These are missing values that were recorded as zero:

| Column | Zeros (missing) | Share of patients |
|---|---|---|
| Insulin | 374 | 48.7% |
| Skin thickness | 227 | 29.6% |
| Blood pressure | 35 | 4.6% |
| BMI | 11 | 1.4% |
| Glucose | 5 | 0.7% |

Pregnancies also contains zeros, but those are real values, so they were left unchanged.

### 2.2 Split

The patients were split into three groups with a fixed random seed (42) and stratified so each group keeps the same diabetic share:

| Set | Patients | Diabetic | Purpose |
|---|---|---|---|
| Training | 537 | 187 (34.8%) | The model learns from these |
| Validation | 115 | 40 (34.8%) | Compare methods and choose the cutoff |
| Test | 116 | 41 (35.3%) | Final results, used once |

---

## 3. Methods

### 3.1 Pipeline

1. **Input:** 8 measurements per patient.
2. **Median imputation:** each impossible zero is replaced with the median of that column, calculated from the **training set only** (Glucose 117, Blood pressure 72, Skin thickness 29, Insulin 126, BMI 32.4). The median was used instead of the mean because extreme values (insulin up to 846) would pull the mean upward. Using only training data prevents information from the test set leaking into training.
3. **StandardScaler:** each measurement is rescaled to an average of 0 and a standard deviation of 1 (learned from the training set), so large-valued measurements like glucose do not dominate and the model's weights can be compared.
4. **Logistic regression:** the model learns one weight per measurement, adds up each measurement times its weight, and turns the total into a probability of diabetes (0 to 1) with the logistic (sigmoid) curve.
5. **Output:** a patient is flagged "at risk" if their predicted probability is at or above the chosen cutoff.

### 3.2 Why logistic regression

- The question is a yes/no (binary classification) problem.
- The dataset is small (537 training patients); logistic regression learns only 9 numbers (8 weights and an intercept), so it is less likely to overfit than more complex models.
- It outputs a probability, which allows the decision cutoff to be chosen for screening.
- Its weights show which measurements matter, which is important for trust in a medical setting.

The model was trained with scikit-learn's `LogisticRegression` (max_iter = 1000) inside a pipeline with `StandardScaler`.

### 3.3 Baselines

| Baseline | What it does | Question it answers |
|---|---|---|
| Majority class | Predicts "not diabetic" for every patient | Did the model learn anything? |
| Glucose rule | Flags glucose ≥ 140 mg/dL, the clinical cutoff for impaired glucose tolerance (prediabetes) on the 2-hour test | Does the model beat a rule a doctor could apply by hand? |

### 3.4 Choosing the cutoff

The default cutoff of 0.50 flags a patient only when diabetes is predicted to be more likely than not. Because a missed patient is worse than a false alarm in screening, I searched cutoffs on the **validation set** from 0.50 downward in steps of 0.01 and chose the **highest cutoff that still reached 80% recall**. This keeps false alarms as low as possible while meeting the goal. The chosen cutoff was **0.32**.

### 3.5 Evaluation

- **Recall** = true positives ÷ all truly diabetic patients (main metric)
- **Precision** = true positives ÷ all flagged patients
- **Accuracy** = correct predictions ÷ all patients (reported, but misleading alone because of class imbalance)

All decisions (imputation values, cutoff) were made without the test set. The test set was scored once, and nothing was changed afterward.

### 3.6 Tools

Python, pandas, NumPy, scikit-learn and matplotlib, run in Google Colab.

---

## 4. Results

### 4.1 Baselines (validation set)

| Method | Recall | Precision | Accuracy |
|---|---|---|---|
| Majority class | 0.00 | 0.00 | 0.65 |
| Glucose ≥ 140 | 0.50 | 0.61 | 0.71 |

The majority class reaches 65% accuracy while catching no diabetic patients, which confirms that accuracy alone is misleading here. The glucose rule catches half of diabetic patients.

### 4.2 Choosing the cutoff (validation set)

| Model cutoff | Recall | Precision | Accuracy |
|---|---|---|---|
| Default 0.50 | 0.55 | 0.59 | 0.71 |
| **Chosen 0.32** | **0.82** | **0.59** | **0.74** |

Lowering the cutoff raised recall from 0.55 to 0.82 while precision stayed about the same (0.595 to 0.589).
![Recall–precision trade-off on the validation set](../Result_figures/cutoff_tradeoff.png)

### 4.3 Final results (test set, 116 patients)

| Method | Recall | Precision | Accuracy |
|---|---|---|---|
| Majority class | 0.00 | 0.00 | 0.65 |
| Glucose ≥ 140 | 0.46 | 0.76 | 0.76 |
| **Logistic regression (cutoff 0.32)** | **0.68** | **0.70** | **0.78** |
![Test results: model vs. baselines](../Result_figures/test_results.png)

**Confusion matrix (model, test set):**

| | Model flagged | Model not flagged |
|---|---|---|
| Truly diabetic (41) | 28 caught | 13 missed |
| Truly not diabetic (75) | 12 false alarms | 63 correctly cleared |
![Confusion matrix](../Result_figures/confusion_matrix.png)

**Against the success criterion:**

| Goal | Result |
|---|---|
| Recall ≥ 0.80 | Not met: 0.68 |
| Recall above the glucose rule | Met: 0.68 vs. 0.46 (28 vs. 19 of 41 diabetic patients, 9 more caught) |
| Precision above the glucose rule | Not met: 0.70 vs. 0.76 |

### 4.4 What the model learned

| Measurement | Weight (after scaling) |
|---|---|
| Glucose | 1.13 |
| BMI | 0.73 |
| Pregnancies | 0.46 |
| Diabetes pedigree function | 0.22 |
| Age | 0.10 |
| Insulin | −0.03 |
| Blood pressure | −0.04 |
| Skin thickness | −0.09 |

Glucose is the strongest predictor, which is consistent with diabetes being diagnosed using blood glucose. BMI and number of pregnancies also contribute. Insulin, blood pressure and skin thickness have weights close to zero, meaning the model barely uses them. For insulin, this is likely because almost half its values were filled with the same median, which makes it a weak clue. Skin thickness likely overlaps with BMI, which takes most of the credit. Weights show what the model uses to predict, not what causes diabetes.
![Feature weights](../Result_figures/feature_weights.png)

### 4.5 Example cases

| Test patient | Glucose | BMI | Age | Truly diabetic? | Model probability | Flagged? |
|---|---|---|---|---|---|---|
| #445 (success) | 180 | 59.4 | 25 | Yes | 0.99 | Yes |
| #38 (failure) | 90 | 38.2 | 27 | Yes | 0.13 | No |

Patient numbers are row positions in the original dataset (counting from 0). Patient #38 is diabetic but has a normal glucose value. Because glucose is the model's strongest clue, the model gave a low probability and missed this patient. This shows the main way the method fails: diabetic patients whose glucose looks normal.

---

## 5. Discussion

**Answer to the research question.** Yes: on unseen patients, the model caught more diabetes cases than the glucose rule (68% vs. 46%). Of the 41 diabetic test patients, the model caught 10 that the glucose rule missed, while the glucose rule caught 1 that the model missed. This suggests that combining glucose with BMI, pregnancies, family history and age helps find some cases a glucose cutoff alone misses, although the test set is too small to be certain. However, the model did not reach the 80% recall goal, and it raised slightly more false alarms than the glucose rule.

**Why recall dropped from 0.82 to 0.68.** The cutoff was tuned to reach 80% recall on the 40 diabetic patients in the validation set. In the test set, more diabetic patients had predicted probabilities just below 0.32. With only about 40 diabetic patients per set, each patient is worth about 2.5% recall, so the drop (0.825 to 0.683) corresponds to about 6 patients. This shows that results from a set used to make decisions are optimistic, and why a separate, untouched test set is needed.

**Comparison with published evidence.** The glucose rule in my data behaved like the single glucose tests in the literature: it caught about half of cases while rarely giving false alarms. My model's recall (0.68) is in the same range as using two tests together in the meta-analysis (0.64), although the populations, tests and reference standards differ, so the numbers are not directly comparable.

**Predicted risks that came true.** My proposal predicted that (1) the small dataset would make results noisy, (2) the model might not clearly beat the glucose rule, and (3) results might not generalize beyond this population. The first came true (recall moved 14 points between validation and test). The second partly came true: the model won on recall but lost on precision. The third could not be tested with this dataset.

**What I learned.** Choosing the metric, the baseline and the cutoff mattered as much as the model itself. Accuracy alone would have made a weak model look acceptable, and the default 0.50 cutoff would have missed almost half of diabetic patients.

---

## 6. Limitations and ethical considerations

- **Small test set:** 41 diabetic test patients make the scores uncertain. No confidence intervals were computed (see Future work).
- **Single population:** all patients are women of Pima heritage aged 21 or older. Results may not apply to men, other groups, or settings where diabetes is less common. In a population with fewer diabetic patients, precision would likely be lower.
- **Missing data:** almost half of insulin values were imputed, which limited what the model could learn from insulin.
- **One random split:** results come from one split (seed 42); a different split would give somewhat different numbers.
- **Screening, not diagnosis:** a flag means "get tested," not "has diabetes." The model was never tested on patients in a clinic.
- **Errors have real costs:** a missed case can delay care, and a false alarm can cause worry and extra testing. Any real use would need validation on a larger, more diverse population.
- **Privacy:** the dataset is public and de-identified; no personal information was collected.

---

## 7. Changes from the proposal

| Planned (proposal or progress report) | Final project | Reason |
|---|---|---|
| Build logistic regression from scratch in NumPy, then check against scikit-learn | Used scikit-learn's logistic regression | Time; my proposal's backup plan allowed this. The from-scratch version moved to future work |
| Report AUROC and 95% confidence intervals | Not reported | Time; moved to future work |
| Cross-validation to handle small data | One fixed split with a separate validation set | Time; repeating across many splits is the main next step |
| Two baselines (majority class, glucose ≥ 140) | Kept as planned | Both answered different questions |
| Success criterion: recall ≥ 0.80, precision above the glucose rule | Kept, and reported honestly as not fully met | Changing the goal after seeing results would not be honest |

**Changes based on instructor feedback (final presentation):**

- The instructor suggested adding **evidence for how successful the standard glucose test is**. I added published results from a meta-analysis (Duong et al., 2023) and the CDC's statistics on undiagnosed diabetes to this report.
- The instructor suggested **introducing the topic for a non-technical audience**. I added an introduction slide explaining what diabetes is, how common it is, and why missed cases matter.

---

## 8. Future work

- Repeat the experiment across many random splits and report averages with 95% confidence intervals, to check whether the gain over the glucose rule is real.
- Choose the cutoff using cross-validation instead of a single validation set.
- Handle missing insulin differently (drop the column, add a "was missing" indicator, or estimate it from similar patients).
- Test on a larger, more diverse dataset, such as national survey data.
- Compare other models (decision tree, small neural network).
- Report AUROC and check calibration (whether a predicted 30% means about 30%).
- Check whether performance is similar across age groups.
- Build logistic regression from scratch with gradient descent.

---

## 9. Conclusion

A logistic regression model using 8 routine measurements caught more diabetes cases than a glucose ≥ 140 mg/dL rule on unseen patients (recall 0.68 vs. 0.46), supporting the idea that combining measurements can find cases a glucose cutoff misses. It did not reach the goal of 80% recall and had slightly lower precision, and the small, single-population dataset limits how far the results can be trusted. The most important next step is to repeat the experiment across many data splits with confidence intervals.

---

## Reproducibility

- **Notebook:** `CSDP_460_Project_PortiaOgbuja.ipynb`. Open in Google Colab and select **Runtime → Run all**; the data loads automatically.
- **Random seed:** 42 for all splits and the model.

---

## References

- Centers for Disease Control and Prevention. *National Diabetes Statistics Report.* https://www.cdc.gov/diabetes/data/statistics-report/
- Duong, K. N. C., Tan, C. J., Rattanasiri, S., Thakkinstian, A., Anothaisintawee, T., & Chaiyakunapruk, N. (2023). Comparison of diagnostic accuracy for diabetes diagnosis: A systematic review and network meta-analysis. *Frontiers in Medicine, 10*, 1016381. https://doi.org/10.3389/fmed.2023.1016381
- National Institute of Diabetes and Digestive and Kidney Diseases. *What Is Diabetes?* https://www.niddk.nih.gov/health-information/diabetes/overview/what-is-diabetes
- MedlinePlus Magazine. *Diabetes: What you need to know.* https://magazine.medlineplus.gov/article/diabetes-what-you-need-to-know/
- Smith, J. W., Everhart, J. E., Dickson, W. C., Knowler, W. C., & Johannes, R. S. (1988). Using the ADAP learning algorithm to forecast the onset of diabetes mellitus. *Proceedings of the Annual Symposium on Computer Applications in Medical Care*, 261–265.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.
