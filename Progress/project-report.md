1 · Detailed project plan
Goal: I’m testing whether an AI model can catch more diabetes cases than a simple glucose rule doctors already use. My system takes 8 routine health measurements and flags a patient as “at risk” or “not at risk.”

Data: Pima Indians Diabetes Database, originally from the National Institute of Diabetes and Digestive and Kidney Diseases (Smith et al., 1988), available through UCI and Kaggle. It has 768 patients, all women of Pima heritage, aged 21 or older, with 8 measurements each (such as glucose, BMI, age, and insulin). About 35% are diabetic. I'm running everything in Google Colab with Python.

Method: Logistic regression from the course. 
My steps:
- Treat impossible zeros (such as insulin = 0) as missing, and fill them with the median from the training data only.
- Split the data 70% train, 15% validation, and 15% test, keeping the same diabetic share in each.
- Scale the features so large values like glucose don’t overpower small ones.
- Build logistic regression from scratch in NumPy with gradient descent, then check it against scikit-learn.
- Choose the decision cutoff on the validation set, since missing a sick patient is worse than a false alarm.
My method steps may change slightly as I go further into the project.

My Comparison points:
a) Majority class: predicts “not diabetic” for everyone.
b) Glucose rule: flags anyone with glucose of 140 mg/dL or higher, a real medical cutoff.

Evaluation: Success means recall of at least 0.80 for diabetic patients on the test set (catching at least 8 out of 10 cases), with higher precision than the glucose rule. Because the test set is only about 115 patients, I plan on reporting 95% confidence intervals.

2. Current Progress
What is done and working:
I have loaded the data in Google Colab and confirmed that it has 768 patients, nine columns, and a diabetes rate of 34.9%. While exploring the data, I found that several measurements contain zeros, which are not physically possible and actually represent missing values. Insulin had 374 zeros, which is almost half of all patients. SkinThickness had 227, BloodPressure had 35, BMI had 11, and Glucose had 5. I split the data into a training set of 537 patients, a validation set of 115, and a test set of 116, keeping the same share of diabetic patients in each. I then filled in the missing values using only the median from the training set, so that no information from the test set leaks into training.

I have also scored both baselines on the validation set. The majority class baseline reached 65% accuracy but had a recall of 0.00, meaning it did not catch a single diabetic patient. This confirms that accuracy alone is misleading for this problem. The glucose rule achieved 0.50 recall, 0.61 precision, and 71% accuracy. In other words, a simple rule that doctors could use by hand still misses half of the diabetic patients, which leaves real room for my model to improve.

What I have started but not finished:
I have planned out the from-scratch logistic regression model, but I have not coded it yet. This is my next step.

What has changed since my proposal video. There have been no major changes since my proposal video. I am continuing with the plan as proposed. The main update is that I now have real  numbers, which gave me a concrete precision target of 0.61 to beat.

3. Risks and Challenges
My model may not train correctly. I am building logistic regression from scratch for the first time, so bugs in the gradient descent code are moderately likely. My plan B is to compare my code with scikit-learn step by step to find the problem. If it still doesn’t work, I will use scikit-learn for my final results and explain what went wrong.

My model may not beat the glucose rule. This is moderately likely, because glucose is the strongest single predictor of diabetes. If it happens, I will report it honestly. That would still be a real finding, because it would show that glucose already carries most of the useful information.

The dataset is small. This is highly likely to affect my results, because the test set has only 116 patients. A small test set makes the scores noisy. My plan is to use cross-validation and confidence intervals so my results are more reliable.

4. Timeline to December 2
- By November 22: Data cleaned, baselines scored (both done), and the from-scratch logistic regression started.
- By November 25: From-scratch model working and checked against scikit-learn.
- By November 28: Decision cutoff tuned on the validation set; final test-set results compared with both baselines.
- By November 30: Confidence intervals added and presentation slides drafted.
- By December 1: Slides finalized and a practice run done.
- December 2: Presentation.
