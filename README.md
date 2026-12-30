Early Sepsis Prediction with a Causal Bi-GRU Ensemble

Early prediction of sepsis in the ICU from vital signs and laboratory values, using the PhysioNet/Computing in Cardiology Challenge 2019 data (40,336 patients, 1.55 million hourly records).

Author: Ikrame Ben Said

Task

At every ICU hour, predict whether the patient will develop sepsis within the next 6 hours, using only the previous 12 hours of data. The pipeline is strictly causal: no information from the future is used, in the model or in the preprocessing.

Method
Rule-based cleaning and patient-level stratified split (70/15/15)
Causal feature engineering fitted on the training set only: forward-fill, imputation, standardization, 3-hour trends and measurement indicators (77 features)
12-hour sliding windows, with class balancing on the training set only (4:1 undersampling)
Bidirectional GRU (29,729 parameters) trained with 3 random seeds and combined into an ensemble
Evaluation at window level (AUPRC, AUROC, bootstrap confidence intervals), at patient level (detection rate, false alarms) and with the official Challenge utility score
Results (independent test set)
Metric	Ensemble
AUPRC	0.195 (7.1× the random baseline)
AUROC	0.858
Normalized utility score	0.380
Evaluable septic patients alerted at or before onset	73%
Limitations

Precision is low (0.070), 43% of non-septic patients trigger at least one false alert, and the AUPRC restricted to pre-onset windows falls to 0.063. This is a research prototype, not a deployable alarm system.

Data

The notebook uses the training data of the PhysioNet/CinC Challenge 2019 (https://physionet.org/content/challenge-2019/). The data file is not included in this repository because of its size.

How to run

Open sepsis_prediction_BiGRU.ipynb in Google Colab, provide the data file, and run all cells. A GPU is recommended.

Tech stack: Python, TensorFlow/Keras, scikit-learn, pandas, NumPy, Matplotlib
