**Author:** Portia Ogbuja 

Quick ways to remember key concepts, plus questions I asked along the way.

## Quick memory tricks

### Accuracy vs. precision vs. recall
| Score | Looks at | Question it asks | Memory trick |
|---|---|---|---|
| **Accuracy** | **Everyone** | How many did I get right overall? | **A**ll patients |
| **Precision** | **Who I flagged** | When I raise an alarm, am I right? | **P**ointed at = flagged |
| **Recall** | **Who is truly sick** | Did I find all the sick people? | **R**ecall = **R**escue the sick |

### The confusion matrix - (Need to review more on this)
| | Model flagged | Model didn't flag |
|---|---|---|
| **Truly diabetic** | **TP**: caught ✅ | **FN**: missed ❌ |
| **Truly not diabetic** | **FP**: false alarm ❌ | **TN**: correctly cleared ✅ |

- **Precision** = TP ÷ (TP + FP), divided by everyone **flagged**
- **Recall** = TP ÷ (TP + FN), divided by everyone **truly sick**
- **Accuracy** = (TP + TN) ÷ everyone
- Precision and recall share the **same numerator** (TP) but have **different denominator**.

### Train vs. validation vs. test
| Set | Size | Job | Analogy |
|---|---|---|---|
| **Training** | 537 | The model learns from this | Studying with flashcards (with answers on the back) |
| **Validation** | 115 | Compare methods and pick the cutoff | Practice exam |
| **Test** | 116 | Final results, used **once** | Real exam |

**Rule:** decisions happen on validation, never on test.

### The cutoff
- **Lower cutoff:** flags more people, so **recall ↑**, false alarms ↑
- **Higher cutoff:** flags fewer people, so **recall ↓**, false alarms ↓
- **Flag no one:** recall 0. **Flag everyone:** recall 1.0 but precision ≈ 0.35. Both are useless.
- Pick the **highest** cutoff that still reaches 80% recall, to keep false alarms as low as possible.

### Two baselines, two questions
- **Majority class:** "Did my model learn **anything**?" (the floor)
- **Glucose rule:** "Does my model beat **what doctors already do**?" (the real competitor)

---

## Questions I asked

### Why does `predict_proba` give two column values if I only need one?
scikit-learn gives **one column per possible answer**, so it works for any number of answers (for example, 3 answers like "no diabetes/prediabetes / diabetes" would need 3 columns). With two answers:
- Column 0 = chance of **not** diabetic
- Column 1 = chance of **diabetic**
- Each row adds up to 1, so one column is redundant.

`[:, 1]` means **all rows** (`:`), **column 1** (Python counts from 0), which keeps each patient's chance of being diabetic. Check the order with `model.classes_` → `[0 1]`.

### I know > 0.5 means "diabetic." Why check cutoffs below 0.5?
At 0.5, the model **misses too many diabetic patients**: some have probabilities like 0.35 or 0.42. Lowering the line catches them.

**Example with 10 diabetic patients:** probabilities 0.91, 0.84, 0.77, 0.62, 0.55, 0.46, 0.41, 0.36, 0.33, 0.18
- Cutoff 0.50 → catches 5 → recall **50%**
- Cutoff 0.40 → catches 7 → recall **70%**
- Cutoff 0.33 → catches 9 → recall **90%**

**Why start at 0.5 and go down, not up?** Going up only lowers recall. Going down raises it, so the first cutoff that reaches 80% is the **highest** that works, which means the fewest false alarms.

### Why does the search stop at 0.05 and 0.95?
The ends are useless extremes: near **0**, the model flags almost everyone; near **1**, it flags almost no one. 0.05 to 0.95 covers every cutoff worth looking at.

In the code, `np.arange` **stops one step before** its end value, which is why it says 0.04 and 0.96.

### What is the glucose rule, and where did it come from?
It flags anyone with **Glucose ≥ 140 mg/dL**. It's based on the **2-hour oral glucose tolerance test** (the Glucose column is this measurement):
- Under 140: normal
- **140–199: impaired glucose tolerance** (prediabetes)
- 200+: diabetes

**Why 140, not 200?** Screening aims to catch people early, and **no one in this dataset reaches 200** (the max is 199), so a 200 rule would flag no one.

### How do I know 65% aren't diabetic?
From the data: `df["Outcome"].mean()` = **0.349**, so 34.9% are diabetic and 65.1% are not (268 vs. 500 patients). `stratify` kept that share the same in all three sets.

**Note:** that's true for **this dataset**, not the general population (roughly 1 in 10 U.S. adults has diabetes). In a clinic with fewer diabetic patients, precision would likely be lower.

### Why compare with the majority class at all?
A score means nothing without something to compare it to. **Analogy:** in a city where it doesn't rain 90% of days, a forecaster who always says "no rain" is right 90% of the time without knowing anything. A good forecaster has to beat that.

The majority class sets the minimum bar, catches a broken model, and shows why accuracy is misleading (65% accuracy, 0% recall). See [design-decisions.md](design-decisions.md).

### Why did the validation and test sets give different results?
They're **different patients**. Nothing special was in one set that wasn't in the other.

1. **The cutoff was tailored to the validation patients.** In validation, enough diabetic patients had probabilities between 0.32 and 0.50 for the cutoff to catch them. In the test set, more had probabilities below 0.32, so the same cutoff missed them.
   **Analogy:** adjusting a bathroom scale to read correctly for one person; it won't be perfect for everyone else.
2. **Small numbers.** Each set has only about 40 diabetic patients, so **each one is worth about 2.5% recall**. The drop from 0.82 to 0.68 is only about 5 or 6 patients.

Validation results are a bit optimistic because decisions (like choosing a cutoff) were made using them. Test results are more honest.

---

## My results so far (with seed of 42)

**Step 8: cutoff chosen on the validation set**
| Cutoff | Recall | Precision | Accuracy |
|---|---|---|---|
| Default 0.50 | 0.55 | 0.59 | 0.71 |
| **Chosen 0.32** | **0.82** | 0.59 | 0.74 |

Lowering the cutoff raised recall from 0.55 to 0.82 with no drop in precision.

**Step 9: final test set (ran just once)**
| Method | Recall | Precision | Accuracy |
|---|---|---|---|
| Majority class | 0.00 | 0.00 | 0.65 |
| Glucose ≥ 140 | 0.46 | 0.76 | 0.76 |
| **My model (cutoff 0.32)** | **0.68** | 0.70 | 0.78 |

- Yes **Beat the glucose rule on recall?** (0.68 vs. 0.46), catching about 8 more diabetic patients
- No **Met the 0.80 recall goal?**
- Yes(though not my target) **Precision slightly below the glucose rule** (0.70 vs. 0.76)
