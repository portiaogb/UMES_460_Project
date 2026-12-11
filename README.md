# Can AI Catch Diabetes Better Than A Glucose Test? 
This is my Final project for CSDP 460 - Intro to Artificial Intelligence.

## Simple Description

This project tests whether a logistic regression model using 8 routine health measurements can catch more diabetes cases than a simple glucose rule (glucose ≥ 140 mg/dL), using the Pima Indians Diabetes Database (768 patients).

**Main result (test set, 116 patients):** the model caught **68%** of diabetic patients compared with **46%** for the glucose rule, but did not reach the 80% goal and had slightly lower precision (0.70 vs. 0.76).

Full details and updated work from in class feedback are in the **[final report](Progress/FINAL_REPORT.md)**.

## Repository contents

| File / folder | What it is |
|---|---|
| `CSDP_460_Project_PortiaOgbuja.ipynb` | Main notebook: all code, commented step by step |
| `Diabetes Screening Final Presentation.pptx` | Final presentation slides |
| `test_results.csv` | Main results table (test set) |
| `Result_figures/` | Charts: test results, cutoff trade-off, feature weights, confusion matrix |
| `Progress/FINAL_REPORT.md` | Final project report |
| `Progress/docs/` | Notes written while building the project |

## How to reproduce

1. Open `CSDP_460_Project_PortiaOgbuja.ipynb` in [Google Colab](https://colab.research.google.com) (**File → Upload notebook**).
2. Click **Runtime → Run all**. The data loads automatically from the internet, so nothing needs to be downloaded.
3. Results are fixed by a random seed (42), so you should get the same numbers as the report.

**Requirements** (preinstalled in Colab): Python, pandas, NumPy, scikit-learn, matplotlib.

**Data source:** Pima Indians Diabetes Database (Smith et al., 1988), originally from the National Institute of Diabetes and Digestive and Kidney Diseases. The notebook loads a public copy (a plain CSV with no header row): https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv
