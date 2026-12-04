# How the Model Learns

**Author:** Portia Ogbuja - CSDP 460

Questions I asked while training the model, and what I learned:)

---

## What is the Diabetes Pedigree Function? Is it the probability of diabetes?

No. It's a **score for how strong a person's family history of diabetes is**, not a probability. In this dataset it goes as high as 2.42, and a probability can't be above 1.

The dataset's creators (Smith et al., 1988) built it from:
- Which relatives had diabetes, and which didn't
- How closely related they are (a parent counts more than a cousin)
- How old relatives were when diagnosed, or when last checked without diabetes

**Higher score = stronger family history.** It's one of the model's 8 inputs. The model produces the actual probability of diabetes using all 8 inputs together.

---

## Does logistic regression find the best weights using StandardScaler?

No. They're two separate steps that run in order.

**1. StandardScaler (preparation).** For each measurement, it learns the average and spread in the training patients, then rescales the values so every measurement has an average of 0 and a similar spread. This keeps glucose (in the hundreds) from overpowering the pedigree score (under 1) just because its numbers are bigger.

**2. Logistic regression (learning).** It finds the best weights by trial and improvement:
1. Start with all weights at zero.
2. Predict a probability for every training patient.
3. Measure the mistakes by comparing with the real answers.
4. Nudge each weight to reduce the mistakes.
5. Repeat until the weights stop improving (`max_iter=1000` is the most rounds allowed).

**To predict a new patient:** scale their measurements using the training average and spread → multiply each by its weight and add them up (plus a starting number called the intercept) → turn the total into a probability with the **sigmoid** (an S-shaped curve) → flag them if the probability is at or above the cutoff.

**Example:** weights of glucose 1.1 and BMI 0.7, intercept −0.8. A patient with scaled glucose +1.5 and scaled BMI +0.5:
- Score = (1.1 × 1.5) + (0.7 × 0.5) − 0.8 = **1.2**
- Sigmoid of 1.2 ≈ **0.77**, a 77% chance of diabetes

---

## Does a more useful measurement, like glucose, get a higher weight?

Yes. A measurement that's better at telling diabetic and non-diabetic patients apart gets a bigger weight. Something like height, which barely differs between the groups, would get a weight near zero.

**Refinements:**
- **"Predictive," not "deterministic."** Glucose shifts the odds a lot, but it doesn't decide the outcome for certain.
- **Weights are only comparable because the data was scaled.** Otherwise, a weight would depend on the measurement's units.
- **Related measurements share credit.** BMI and SkinThickness both relate to body fat, so one may get most of the weight. A small weight doesn't always mean "unrelated to diabetes."
- **The sign matters.** Positive pushes toward "diabetic," negative pushes away.
- **Weights show prediction, not cause.**

**Medical note:** diabetes is *diagnosed* using blood glucose tests, so the model leaning on glucose is expected. That's why beating a glucose-only rule is the interesting question: do the other measurements add anything beyond glucose?

---

## How does the model know which measurement is more useful?

It doesn't know ahead of time. It **discovers** it during training. For each measurement, it effectively asks: *"If I made this weight bigger, would my mistakes go down?"*

- **Glucose:** diabetic patients tend to have high glucose, so a bigger weight pushes the right patients up. Mistakes shrink, so the weight keeps growing.
- **Height:** both groups have similar heights, so a bigger weight helps some patients and hurts others equally. The weight stays near zero.

**Example with 4 patients:**

| Patient | Glucose (scaled) | Height (scaled) | Diabetic? |
|---|---|---|---|
| A | +1.5 | +1.0 | Yes |
| B | +1.2 | −1.0 | Yes |
| C | −1.0 | +1.0 | No |
| D | −1.3 | −1.0 | No |

Glucose separates the groups perfectly, so its weight goes up. Height doesn't separate them at all, so its weight stays near zero.

The model never "understands" glucose. It only notices that higher glucose tends to go with "diabetic" across hundreds of patients. That's also why clean data matters: the model learns whatever patterns are in it, including mistakes.

---

## Does the model predict during training, or just assign weights?

**Both.** It predicts the training patients over and over, and uses those predictions to adjust the weights.

- **Training:** predict → check against the answers → adjust weights → repeat. **What it keeps is the weights.**
- **Using the model:** apply the final weights to new patients, without seeing their answers. **What you get is predictions** to score.

**Analogy:** training predictions are practice problems with an answer key. The model works each one, checks the answer, and corrects itself.

---

## Doesn't the training data contain the answers?

Yes, and that's how the model learns. This is called **supervised learning**: learning from examples with known answers.

The answers are kept separate from the inputs. The model predicts from the measurements alone, *then* compares with the answer, *then* adjusts.

**Analogy: flashcards.** You read the front, guess, then flip to check the back. Having answers on the back isn't cheating; it's how you study. The real exam has new questions with no answers on the back.
- **Training set:** flashcards with answers, which the model learns from.
- **Validation and test sets:** new questions. The model predicts, and *I* use the answers afterward to grade it.

The goal isn't to get the training patients right. It's to learn a rule (the weights) that works on new patients.

---

## What do `X_train` and `y_train` represent?

They're the same **537 training patients**, split into two parts:

- **`X_train`:** the **measurements**, a table of 537 rows by 8 columns. What the model looks at.
- **`y_train`:** the **answers**, 537 values of Outcome (1 = diabetic, 0 = not), in the same order. What the model tries to predict.

Row 1 of each is the same patient.

They come from:
```python
X, y = df.drop(columns="Outcome"), df["Outcome"]
```
`train_test_split` then divided both into training (537), validation (115), and test (116) sets, keeping each patient's measurements and answer together.

Capital **X** = a table (many columns), lowercase **y** = one column, by math convention.

---

## Does the model's memory erase each round when the weights reset?

No. The weights are **never reset** during training. They're **nudged** each round, and each round starts from the last one's weights (for example, glucose: 0.00 → 0.15 → 0.28 → ... → about 1.1).

- **The weights are the model's memory.** Everything it learned is stored in 8 weights plus the intercept.
- **The predictions are thrown away** after each round, once they've been used to measure mistakes.

**When the weights do start over:** running `model.fit()` again (same data and seed gives the same weights), or Colab restarting, which is why I use **Runtime → Run all** when I come back.

---

## Does the model remember the outcomes it saw when it predicts again?

**Only through the weights.** The prediction formula uses just the patient's measurements and the current weights. The outcome isn't in the formula.

The outcomes affect predictions **indirectly**: the weights were shaped by checking the outcomes, but each weight is a **blended summary** of all 537 patients ("high glucose usually meant diabetic"), never a memory of one patient.

The model stores only **9 numbers**, so it can't memorize 537 individual patients. It has to learn a general pattern.

**Analogy:** a teacher grades 537 essays and notices that clear thesis statements score higher. Later, they look for a thesis statement. They don't remember essay #12, only the pattern.

**Why training accuracy (0.79) is slightly optimistic:** the weights were tuned to these exact patients. Complex models with millions of numbers *can* memorize individual patients, which is called **overfitting**. That's why the real results come from the test set.
