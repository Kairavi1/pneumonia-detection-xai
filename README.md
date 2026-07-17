
# Uncertainty-Aware Pneumonia Detection with Explainable AI

A chest X-ray pneumonia classifier built in PyTorch, going beyond a standard 
CNN baseline to explore model uncertainty and interpretability.

## What's in here
- **Baseline model:** ResNet-50 (transfer learning) fine-tuned on the chest_xray dataset
- **Bayesian variant:** Custom ResNet-50 with MC Dropout, heteroscedastic loss, 
  and evidential uncertainty heads
- **Explainability:** Grad-CAM, Integrated Gradients, and SHAP for visualizing 
  what the model attends to
- **Evaluation:** Bootstrap confidence intervals, McNemar's test, calibration 
  analysis (ECE, reliability diagrams), ROC/PR curves

## Dataset
[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) — Kaggle

## Notes
Developed in Google Colab with the dataset mounted from Google Drive.
