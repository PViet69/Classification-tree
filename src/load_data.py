"""
load_data.py - Doc va tach du lieu Iris

Ho tro 2 cach nap du lieu:
  1. Doc file CSV tu thu muc data/ (tai tu UCI)
  2. Dung dataset co san tu sklearn
"""

import os
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split


def load_from_csv(csv_path: str) -> pd.DataFrame:
    """
    Doc du lieu Iris tu file CSV (tai tu UCI).
    
    File UCI khong co header, nen ta tu them ten cot.
    
    Args:
        csv_path: Duong dan den file iris.csv (hoac iris.data)
    
    Returns:
        DataFrame chua du lieu Iris
    """
    column_names = [
        "sepal_length",   # Chieu dai dai hoa
        "sepal_width",    # Chieu rong dai hoa
        "petal_length",   # Chieu dai canh hoa
        "petal_width",    # Chieu rong canh hoa
        "species"         # Loai hoa
    ]
    
    df = pd.read_csv(csv_path, header=None, names=column_names)
    print(f"[CSV] Da doc {len(df)} mau tu {csv_path}")
    print(f"  Cac loai hoa: {df['species'].unique()}")
    return df


def load_from_sklearn() -> pd.DataFrame:
    """
    Nap du lieu Iris co san tu thu vien sklearn.
    
    Returns:
        DataFrame chua du lieu Iris
    """
    iris = load_iris()
    df = pd.DataFrame(
        data=iris.data,
        columns=["sepal_length", "sepal_width", "petal_length", "petal_width"]
    )
    # Chuyen nhan so (0, 1, 2) thanh ten loai hoa
    df["species"] = iris.target
    target_names = {0: "Iris-setosa", 1: "Iris-versicolor", 2: "Iris-virginica"}
    df["species_name"] = df["species"].map(target_names)
    
    print(f"[Sklearn] Da nap {len(df)} mau")
    print(f"  Cac loai hoa: {list(target_names.values())}")
    return df


def split_data(df: pd.DataFrame, use_sklearn_labels=True, test_size=1/3.0, random_state=5):
    """
    Tach du lieu thanh tap training va testing.
    
    Su dung train_test_split tu sklearn.model_selection
    
    Args:
        df: DataFrame chua du lieu Iris
        use_sklearn_labels: True neu nhan la so (tu sklearn), False neu nhan la chuoi (tu CSV)
        test_size: Ty le tap test (mac dinh 1/3)
        random_state: Seed cho random (mac dinh 5)
    
    Returns:
        X_train, X_test, y_train, y_test
    """
    # Tach features (X) va labels (y)
    feature_columns = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
    X = df[feature_columns]
    
    if use_sklearn_labels and "species" in df.columns:
        y = df["species"]
    else:
        y = df["species"] if "species" in df.columns else df.iloc[:, -1]
    
    # Tach du lieu: train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state
    )
    
    print(f"\n--- Tach du lieu ---")
    print(f"  Tong so mau   : {len(df)}")
    print(f"  Tap training  : {len(X_train)} mau")
    print(f"  Tap testing   : {len(X_test)} mau")
    print(f"  test_size     : {test_size:.4f}")
    print(f"  random_state  : {random_state}")
    
    return X_train, X_test, y_train, y_test
