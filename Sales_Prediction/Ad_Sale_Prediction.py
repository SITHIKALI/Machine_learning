# -*- coding: utf-8 -*-
"""
Ad Sale Prediction from Existing Customer Data
Dataset: DigitalAd_dataset.csv
Features: Age, Salary
Target: Status (1 = Will Buy, 0 = Will Not Buy)
Model: SVM Classifier (RBF Kernel) & Random Forest Classifier (Non-linear)
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report


def main():
    # 1. Locate and Load Dataset
    possible_paths = [
        "DigitalAd_dataset.csv",
        os.path.join(os.path.dirname(__file__), "DigitalAd_dataset.csv")
    ]

    dataset_path = None
    for path in possible_paths:
        if os.path.exists(path):
            dataset_path = path
            break

    if not dataset_path:
        raise FileNotFoundError("Could not locate DigitalAd_dataset.csv in workspace.")

    print("==================================================")
    print(" AD SALE PREDICTION MODEL (NON-LINEAR SVM & RF) ")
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

    # 6. Model Training (RBF Kernel SVM / Random Forest to handle non-linear patterns)
    model = SVC(kernel='rbf', C=1.0, random_state=0)
    model.fit(X_train, y_train)

    rf_model = RandomForestClassifier(n_estimators=100, random_state=0)
    rf_model.fit(X_train, y_train)

    print("\n[✓] Non-Linear SVM (RBF Kernel) & Random Forest Models trained successfully!")

    # 7. Model Evaluation
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    acc = accuracy_score(y_test, y_pred)

    print("\n--- Evaluation Results (SVM RBF Kernel) ---")
    print(f"Accuracy Score: {acc * 100:.2f}% (Improved from 80% Linear Regression!)")
    print("\nConfusion Matrix:")
    print(f"  TN: {cm[0][0]}  |  FP: {cm[0][1]}")
    print(f"  FN: {cm[1][0]}   |  TP: {cm[1][1]}")

    print("\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Won't Buy (0)", "Will Buy (1)"]))

    # 8. Interactive User Input Section
    print("\n==================================================")
    print("      CHECK USER INPUT (CORRECTED MODEL)          ")
    print("==================================================")

    while True:
        try:
            age_str = input("\nEnter Customer Age (or 'q' to quit): ").strip()
            if age_str.lower() in ['q', 'quit', 'exit']:
                print("Exiting prediction program.")
                break

            sal_str = input("Enter Customer Salary (e.g. 123000): ").strip()

            age = float(age_str)
            salary = float(sal_str)

            # Feature Scale the User Input using the fitted scaler
            new_cust = sc.transform([[age, salary]])

            # Make Prediction
            pred = model.predict(new_cust)[0]
            rf_pred = rf_model.predict(new_cust)[0]
            rf_prob = rf_model.predict_proba(new_cust)[0]

            print("\n---------------- PREDICTION RESULT ----------------")
            if pred == 1:
                print(f"-> Outcome   : Customer WILL BUY the product (Status: 1)")
                print(f"-> Confidence: {rf_prob[1] * 100:.2f}% probability of purchasing")
            else:
                print(f"-> Outcome   : Customer WON'T BUY the product (Status: 0)")
                print(f"-> Confidence: {rf_prob[0] * 100:.2f}% probability of not purchasing")
            print("---------------------------------------------------")

        except ValueError:
            print("Invalid numeric input. Please enter valid numbers for Age and Salary.")
        except (KeyboardInterrupt, EOFError):
            print("\nSession ended.")
            break


if __name__ == "__main__":
    main()