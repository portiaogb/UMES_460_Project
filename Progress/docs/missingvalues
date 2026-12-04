# Handling Missing Values

## A. The problem
In the Pima Indians Diabetes dataset (768 patients), some measurements are recorded as 0. 
For these columns, 0 is physically impossible for a living person, so each 0 is really a "missing value" that was entered as zero.

| Column | Zeros (missing) | % of patients |
|---|---|---|
| Insulin | 374 | 49% |
| SkinThickness | 227 | 30% |
| BloodPressure | 35 | 5% |
| BMI | 11 | 1% |
| Glucose | 5 | 1% |

"Pregnancies" also contains zeros, but those are real values (because many women have never been pregnant), so I left them unchanged. 
Deciding which zeros were fake required me knowing what each measurement means, not just by looking at the numbers.

## B. What I did
I used "median imputation", filling each missing value with the median of that column:
1. I split the data into training (70%), validation (15%), and test (15%) sets first.
2. For each affected column, I calculated the median from the training set only, leaving out the zeros.
3. Replaced the zeros in all three sets with that training median.

```python
for c in zero_cols:
    med = X_train.loc[X_train[c] != 0, c].median()
    for part in (X_train, X_val, X_test):
        part[c] = part[c].replace(0, med)
```

## C. Why I made these choices
- Why I chose to fill the missing pieces instead of the dropping rows: almost half the patients are missing Insulin or SkinThickness, so dropping them would throw away about half the dataset.
- Why I chose the median instead of the mean: Insulin has extreme values (up to 846). Those would pull the mean upward, while the median stays near the typical patient.
- Why I skipped zeros when calculating the median: with 374 fake zeros, including them would drag the Insulin median toward 0.
- **Why I used the training set only:** calculating the median from all patients would let information from the test set leak into training, which would make the final results look better than they really are (data leakage).

## D. The trade-off
Median imputation gives every patient with a missing value the same guess, which hides real differences between people. About half the patients end up with the identical Insulin value, whether or not they are diabetic. That makes Insulin a **weaker clue** for the model, since for those patients it can't tell diabetic and non-diabetic people apart.

**Effect on the model:** The model gave Insulin a weight of −0.03, essentially zero, compared with 1.13 for Glucose and 0.73 for BMI. This is consistent with median imputation making Insulin a weak clue. SkinThickness, which was 30% imputed, also received a near-zero weight (−0.09). {edit:03/12/2026}

## E. Possible improvements/Other methods to handle missing values
- Drop Insulin entirely and check whether the results change.
- Add a "was missing" flag (scikit-learn code: `SimpleImputer(add_indicator=True)`) in case the fact that a value is missing carries information.
- Estimate missing values from other measurements using `KNNImputer` or `IterativeImputer`.

## My Takeaways:
1. Missing data doesn't always look like a blank. In my project, it was hidden as fake zeros.
2. Any value the code learns, like a median, must come from the training set only to prevent data lakage.
3. I should report how much data is missing, because it's a limitation of the results.
