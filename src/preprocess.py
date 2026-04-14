"""
preprocess.py - Tien xu ly du lieu Iris

Cac buoc tien xu ly:
  1. Kiem tra du lieu thieu (missing values)
  2. Kiem tra va xu ly du lieu trung lap (duplicates)
  3. Thong ke mo ta (describe)
  4. Ma hoa nhan (Label Encoding) - chuyen ten hoa thanh so
  5. Chuan hoa dac trung (StandardScaler)
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler


# Cac cot dac trung (features)
FEATURE_COLUMNS = ["sepal_length", "sepal_width", "petal_length", "petal_width"]


def check_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Kiem tra du lieu thieu (missing values / NaN).

    In ra so luong va ty le phan tram du lieu thieu theo tung cot.
    Neu co du lieu thieu, thay the bang gia tri trung binh (mean) cua cot do.

    Args:
        df: DataFrame can kiem tra

    Returns:
        DataFrame da xu ly du lieu thieu (neu co)
    """
    print("\n  [1] Kiem tra du lieu thieu (Missing Values)")
    print("  " + "-" * 45)

    missing = df.isnull().sum()
    missing_pct = (df.isnull().sum() / len(df)) * 100

    missing_info = pd.DataFrame({
        "So luong thieu": missing,
        "Ty le (%)": missing_pct.round(2)
    })
    print(missing_info.to_string())

    total_missing = missing.sum()

    if total_missing == 0:
        print("\n  => Khong co du lieu thieu. Du lieu sach!")
    else:
        print(f"\n  => Phat hien {total_missing} gia tri thieu!")
        # Thay the du lieu thieu o cac cot so bang gia tri trung binh
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if df[col].isnull().sum() > 0:
                mean_val = df[col].mean()
                df[col].fillna(mean_val, inplace=True)
                print(f"     - Cot '{col}': thay the bang mean = {mean_val:.4f}")

        # Thay the du lieu thieu o cac cot chuoi bang gia tri xuat hien nhieu nhat
        string_cols = df.select_dtypes(include=["object"]).columns
        for col in string_cols:
            if df[col].isnull().sum() > 0:
                mode_val = df[col].mode()[0]
                df[col].fillna(mode_val, inplace=True)
                print(f"     - Cot '{col}': thay the bang mode = '{mode_val}'")

        print("  => Da xu ly xong du lieu thieu.")

    return df


def check_duplicates(df: pd.DataFrame, remove=True) -> pd.DataFrame:
    """
    Kiem tra va xu ly du lieu trung lap.

    Args:
        df: DataFrame can kiem tra
        remove: True de xoa du lieu trung lap, False de giu nguyen

    Returns:
        DataFrame da xu ly du lieu trung lap (neu co va remove=True)
    """
    print("\n  [2] Kiem tra du lieu trung lap (Duplicates)")
    print("  " + "-" * 45)

    n_duplicates = df.duplicated().sum()

    if n_duplicates == 0:
        print(f"  => Khong co du lieu trung lap.")
    else:
        print(f"  => Phat hien {n_duplicates} dong trung lap!")
        if remove:
            df = df.drop_duplicates().reset_index(drop=True)
            print(f"  => Da xoa. Con lai {len(df)} dong.")
        else:
            print(f"  => Giu nguyen du lieu trung lap.")

    return df


def describe_data(df: pd.DataFrame):
    """
    Thong ke mo ta du lieu: count, mean, std, min, 25%, 50%, 75%, max.

    Args:
        df: DataFrame can thong ke
    """
    print("\n  [3] Thong ke mo ta du lieu")
    print("  " + "-" * 45)

    # Chi thong ke cac cot so
    numeric_cols = [col for col in FEATURE_COLUMNS if col in df.columns]
    if numeric_cols:
        stats = df[numeric_cols].describe().round(4)
        print(stats.to_string())
    else:
        print("  Khong co cot so de thong ke.")

    # Phan bo nhan (species)
    label_col = "species" if "species" in df.columns else None
    if label_col:
        print(f"\n  Phan bo nhan (species):")
        print(df[label_col].value_counts().to_string())


def encode_labels(df: pd.DataFrame, label_col="species"):
    """
    Ma hoa nhan (Label Encoding): chuyen nhan chuoi thanh so.

    Vi du: Iris-setosa -> 0, Iris-versicolor -> 1, Iris-virginica -> 2

    Args:
        df: DataFrame chua du lieu
        label_col: Ten cot nhan can ma hoa

    Returns:
        df: DataFrame da ma hoa nhan
        label_encoder: Doi tuong LabelEncoder (de giai ma sau nay)
        label_mapping: Dict anh xa nhan chuoi -> so
    """
    print("\n  [4] Ma hoa nhan (Label Encoding)")
    print("  " + "-" * 45)

    if label_col not in df.columns:
        print(f"  Khong tim thay cot '{label_col}'. Bo qua.")
        return df, None, None

    # Kiem tra nhan da la so chua
    if pd.api.types.is_numeric_dtype(df[label_col]):
        print(f"  Nhan da la dang so. Khong can ma hoa.")
        return df, None, None

    le = LabelEncoder()
    original_labels = df[label_col].unique()
    df["species_encoded"] = le.fit_transform(df[label_col])

    # Tao dict mapping
    label_mapping = dict(zip(le.classes_, le.transform(le.classes_)))

    print(f"  Mapping:")
    for name, code in label_mapping.items():
        print(f"    {name:20s} -> {code}")

    return df, le, label_mapping


def scale_features(X_train, X_test, method="standard"):
    """
    Chuan hoa dac trung (Feature Scaling).

    Args:
        X_train: Du lieu training (features)
        X_test: Du lieu testing (features)
        method: Phuong phap chuan hoa
            - "standard": StandardScaler (z-score: mean=0, std=1)

    Returns:
        X_train_scaled: Du lieu training da chuan hoa
        X_test_scaled: Du lieu testing da chuan hoa
        scaler: Doi tuong scaler (de inverse_transform sau nay)
    """
    print("\n  [5] Chuan hoa dac trung (Feature Scaling)")
    print("  " + "-" * 45)

    scaler = StandardScaler()
    print(f"  Phuong phap: StandardScaler (z-score)")

    # Fit tren training, transform ca training va testing
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns if hasattr(X_train, 'columns') else None,
        index=X_train.index if hasattr(X_train, 'index') else None
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns if hasattr(X_test, 'columns') else None,
        index=X_test.index if hasattr(X_test, 'index') else None
    )

    print(f"\n  Thong so scaler (fit tren training):")
    if hasattr(X_train, 'columns'):
        for i, col in enumerate(X_train.columns):
            print(f"    {col:15s}: mean={scaler.mean_[i]:.4f}, std={scaler.scale_[i]:.4f}")
    else:
        for i in range(len(scaler.mean_)):
            print(f"    Feature {i}: mean={scaler.mean_[i]:.4f}, std={scaler.scale_[i]:.4f}")

    return X_train_scaled, X_test_scaled, scaler


def full_preprocess(df: pd.DataFrame):
    """
    Thuc hien toan bo pipeline tien xu ly:
      1. Kiem tra missing values
      2. Kiem tra duplicates
      3. Thong ke mo ta
      4. Ma hoa nhan

    Luu y: Feature scaling se duoc thuc hien SAU khi tach train/test
    de tranh data leakage.

    Args:
        df: DataFrame goc

    Returns:
        df: DataFrame da tien xu ly
        label_encoder: Doi tuong LabelEncoder (neu co)
        label_mapping: Dict anh xa nhan (neu co)
    """
    print("\n" + "=" * 60)
    print("  TIEN XU LY DU LIEU")
    print("=" * 60)

    # Buoc 1: Kiem tra missing values
    df = check_missing_values(df)

    # Buoc 2: Kiem tra duplicates
    df = check_duplicates(df, remove=True)

    # Buoc 3: Thong ke mo ta
    describe_data(df)

    # Buoc 4: Ma hoa nhan
    df, le, label_mapping = encode_labels(df, label_col="species")

    print("\n" + "=" * 60)
    print("  TIEN XU LY HOAN TAT")
    print(f"  So mau sau tien xu ly: {len(df)}")
    print("=" * 60)

    return df, le, label_mapping
