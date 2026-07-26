# -*- coding: utf-8 -*-
"""
Ad Sale Prediction from Existing Customer Data using Logistic Regression
Dataset: DigitalAd_dataset.csv
Features: Age, Salary
Target: Status (1 = Will Buy, 0 = Will Not Buy)
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report


def main():
    # 1. Locate and Load Dataset
    possible_paths = [
        os.path.join(os.path.dirname(__file__), "DigitalAd_dataset.csv"),
        os.path.join(os.path.dirname(__file__), "Python_Machine_Learning_Projects", "3_AdSalePrediction_LR_Classifier", "DigitalAd_dataset.csv"),
        os.path.join(os.path.dirname(__file__), "3_AdSalePrediction_LR_Classifier", "DigitalAd_dataset.csv"),
        "DigitalAd_dataset.csv"
    ]

    dataset_path = None
    for path in possible_paths:
        if os.path.exists(path):
            dataset_path = path
            break

    if not dataset_path:
        raise FileNotFoundError("Could not locate DigitalAd_dataset.csv in workspace.")

    print("==================================================")
    print(" AD SALE PREDICTION MODEL (LOGISTIC REGRESSION) ")
    print("==================================================")
    print(f"Loading dataset from: {dataset_path}")
    dataset = pd.read_csv(dataset_path)

    # 2. Summarize Dataset
    print("\n--- Dataset Summary ---")
    print(f"Total Rows: {dataset.shape[0]} | Total Columns: {dataset.shape[1]}")
    print("\nSample Data (First 5 Rows):")
    print(dataset.head(5))

    print("\nTarget Distribution ('Status'):")
    print(dataset["Status"].value_counts().to_string())

    # 3. Features (X) & Target (Y)
    X = dataset.iloc[:, :-1].values  # Age, Salary
    Y = dataset.iloc[:, -1].values   # Status

    # 4. Train/Test Split (75% Train, 25% Test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, Y, test_size=0.25, random_state=0
    )

    # 5. Feature Scaling
    sc = StandardScaler()
    X_train = sc.fit_transform(X_train)
    X_test = sc.transform(X_test)

    # 6. Model Training
    model = LogisticRegression(random_state=0)
    model.fit(X_train, y_train)
    print("\n[✓] Logistic Regression Model trained successfully!")

    # 7. Model Evaluation
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    acc = accuracy_score(y_test, y_pred)

    print("\n--- Evaluation Results ---")
    print(f"Accuracy Score: {acc * 100:.2f}%")
    print("\nConfusion Matrix:")
    print(f"  TN: {cm[0][0]}  |  FP: {cm[0][1]}")
    print(f"  FN: {cm[1][0]}  |  TP: {cm[1][1]}")

    print("\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Won't Buy (0)", "Will Buy (1)"]))

    # 8. Sample Predictions Test
    print("--- Testing Predictions ---")
    test_cases = [
        {"age": 18, "salary": 82000},
        {"age": 45, "salary": 26000},
        {"age": 47, "salary": 125000},
        {"age": 30, "salary": 87000}
    ]

    for tc in test_cases:
        inp_scaled = sc.transform([[tc["age"], tc["salary"]]])
        pred = model.predict(inp_scaled)[0]
        prob = model.predict_proba(inp_scaled)[0]
        status_str = "WILL BUY (1)" if pred == 1 else "WON'T BUY (0)"
        confidence = prob[pred] * 100
        print(f"Customer Age: {tc['age']:2d} | Salary: ${tc['salary']:6d} ==> Prediction: {status_str:<12} (Confidence: {confidence:.2f}%)")

    print("\n[✓] Model check complete. Everything is functioning properly.")


if __name__ == "__main__":
    main()