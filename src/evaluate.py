"""
evaluate.py - Danh gia mo hinh

Tinh do chinh xac (accuracy) va ma tran nham lan (confusion matrix).
"""

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


def evaluate_accuracy(y_test, y_pred, model_name="Model"):
    """
    Tinh do chinh xac cho gia tri du doan.
    """
    acc = accuracy_score(y_test, y_pred) * 100
    print(f"\n--- Danh gia {model_name} ---")
    print(f"  Accuracy: {acc:.2f}%")
    return acc


def evaluate_confusion_matrix(y_test, y_pred, labels=None, model_name="Model"):
    """
    Tinh ma tran nham lan (confusion matrix).
    """
    if labels is None:
        labels = sorted(list(set(y_test)))
    
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    
    print(f"\n--- Confusion Matrix ({model_name}) ---")
    print(f"  Labels: {labels}")
    print(cm)
    
    return cm


def evaluate_classification_report(y_test, y_pred, target_names=None, model_name="Model"):
    """
    In bao cao phan loai chi tiet (precision, recall, f1-score).
    """
    print(f"\n--- Classification Report ({model_name}) ---")
    report = classification_report(y_test, y_pred, target_names=target_names)
    print(report)
    return report


def full_evaluation(y_test, y_pred, model_name="Model", target_names=None):
    """
    Danh gia day du: accuracy + confusion matrix + classification report.
    """
    # 1. Accuracy
    acc = evaluate_accuracy(y_test, y_pred, model_name)
    
    # 2. Confusion Matrix
    cm = evaluate_confusion_matrix(y_test, y_pred, model_name=model_name)
    
    # 3. Classification Report
    y_pred_int = np.round(y_pred).astype(int)
    y_test_arr = np.array(y_test)
    
    if target_names:
        evaluate_classification_report(y_test_arr, y_pred_int,
                                       target_names=target_names,
                                       model_name=model_name)
    
    return acc, cm
