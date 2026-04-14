"""
main.py - Phan loai hoa Iris bang Decision Tree

Chuong trinh thuc hien:
  1. Nap du lieu Iris (tu CSV hoac sklearn)
  2. Tien xu ly du lieu (missing values, duplicates, thong ke, label encoding)
  3. Tach du lieu thanh training/testing
  4. Phan tich Entropy & Information Gain
  5. Xay dung mo hinh DecisionTreeClassifier (Gini vs Entropy)
  6. Xay dung mo hinh DecisionTreeRegressor
  7. Du doan va danh gia ca 3 mo hinh

Huong dan ap dataset:
  - Cach 1 (sklearn): Dat USE_SKLEARN_DATA = True (mac dinh, khong can tai gi)
  - Cach 2 (CSV):     Tai iris.csv tu UCI, dat vao thu muc data/, doi USE_SKLEARN_DATA = False
"""

import sys
import io
import os
import numpy as np

# Fix encoding cho Windows console (cp1252 khong ho tro Unicode tieng Viet)
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

from src.load_data import load_from_csv, load_from_sklearn, split_data
from src.preprocess import full_preprocess
from src.entropy_gain import print_entropy_gain_analysis
from src.classifier import build_classifier, predict as clf_predict, predict_single as clf_predict_single
from src.regressor import build_regressor, predict as reg_predict, predict_single as reg_predict_single
from src.evaluate import full_evaluation

# =====================================================
# CAU HINH - THAY DOI TAI DAY
# =====================================================

# True  = dung dataset co san tu sklearn (khong can file CSV)
# False = doc tu file CSV trong thu muc data/
USE_SKLEARN_DATA = False

# Duong dan file CSV (chi dung khi USE_SKLEARN_DATA = False)
CSV_PATH = os.path.join(os.path.dirname(__file__), "data", "iris.csv")

# Tham so tach du lieu
TEST_SIZE = 1 / 3.0
RANDOM_STATE_SPLIT = 5

# Tham so Decision Tree
MAX_DEPTH = 3
MIN_SAMPLES_LEAF = 5
RANDOM_STATE_TREE = 100

# Ten cac loai hoa
TARGET_NAMES = ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]
FEATURE_COLUMNS = ["sepal_length", "sepal_width", "petal_length", "petal_width"]


def main():
    print("=" * 60)
    print("  PHAN LOAI HOA IRIS - DECISION TREE")
    print("=" * 60)
    
    # -------------------------------------------------
    # BUOC 1: Nap du lieu
    # -------------------------------------------------
    print("\n[BUOC 1] Nap du lieu")
    
    if USE_SKLEARN_DATA:
        df = load_from_sklearn()
        use_sklearn_labels = True
    else:
        if not os.path.exists(CSV_PATH):
            print(f"\n[LOI] Khong tim thay file CSV tai: {CSV_PATH}")
            print(f"   Hay tai file iris.data tu UCI va dat vao thu muc data/")
            print(f"   Link: https://archive.ics.uci.edu/ml/datasets/iris")
            return
        df = load_from_csv(CSV_PATH)
        use_sklearn_labels = False
    
    # Xem thu 5 dong dau
    print(f"\n  5 dong dau tien:")
    print(df.head().to_string(index=False))
    
    # -------------------------------------------------
    # BUOC 2: Tien xu ly du lieu
    # -------------------------------------------------
    print("\n[BUOC 2] Tien xu ly du lieu")
    
    df, label_encoder, label_mapping = full_preprocess(df)
    
    # Xem du lieu sau tien xu ly
    print(f"\n  5 dong dau tien sau tien xu ly:")
    print(df.head().to_string(index=False))
    
    # -------------------------------------------------
    # BUOC 3: Tach du lieu train/test
    # -------------------------------------------------
    print("\n[BUOC 3] Tach du lieu Training / Testing")
    
    # Xac dinh cot nhan de dung
    if label_mapping is not None:
        use_sklearn_labels = True
        df["species"] = df["species_encoded"]
    
    X_train, X_test, y_train, y_test = split_data(
        df,
        use_sklearn_labels=use_sklearn_labels,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE_SPLIT
    )
    
    # -------------------------------------------------
    # BUOC 4: Phan tich Entropy & Information Gain
    # -------------------------------------------------
    print("\n[BUOC 4] Phan tich Entropy & Information Gain")
    
    print_entropy_gain_analysis(
        X_train, y_train,
        feature_columns=FEATURE_COLUMNS,
        target_names=TARGET_NAMES
    )
    
    # -------------------------------------------------
    # BUOC 5: DecisionTreeClassifier (Gini vs Entropy)
    # -------------------------------------------------
    # 5a: Gini
    print("\n[BUOC 5a] Xay dung DecisionTreeClassifier (criterion=gini)")
    
    clf_gini = build_classifier(
        X_train, y_train,
        criterion="gini",
        random_state=RANDOM_STATE_TREE,
        max_depth=MAX_DEPTH,
        min_samples_leaf=MIN_SAMPLES_LEAF
    )
    y_pred_gini = clf_predict(clf_gini, X_test)
    
    print("\n[DANH GIA] DecisionTreeClassifier (Gini):")
    full_evaluation(y_test, y_pred_gini,
                    model_name="Classifier_Gini",
                    target_names=TARGET_NAMES)
    
    # 5b: Entropy
    print("\n[BUOC 5b] Xay dung DecisionTreeClassifier (criterion=entropy)")
    
    clf_entropy = build_classifier(
        X_train, y_train,
        criterion="entropy",
        random_state=RANDOM_STATE_TREE,
        max_depth=MAX_DEPTH,
        min_samples_leaf=MIN_SAMPLES_LEAF
    )
    y_pred_entropy = clf_predict(clf_entropy, X_test)
    
    print("\n[DANH GIA] DecisionTreeClassifier (Entropy):")
    full_evaluation(y_test, y_pred_entropy,
                    model_name="Classifier_Entropy",
                    target_names=TARGET_NAMES)
    
    # Du doan mau don le
    print("\n  Du doan mau don le [4, 4, 3, 3]:")
    print("    Gini    :", end=" ")
    clf_predict_single(clf_gini, [[4, 4, 3, 3]])
    print("    Entropy :", end=" ")
    clf_predict_single(clf_entropy, [[4, 4, 3, 3]])
    
    # -------------------------------------------------
    # BUOC 6: DecisionTreeRegressor
    # -------------------------------------------------
    print("\n[BUOC 6] Xay dung DecisionTreeRegressor")
    
    y_train_num = y_train.values if hasattr(y_train, 'values') else np.array(y_train)
    y_test_num = y_test.values if hasattr(y_test, 'values') else np.array(y_test)
    
    if isinstance(y_train_num[0], str):
        label_map = {"Iris-setosa": 0, "Iris-versicolor": 1, "Iris-virginica": 2}
        y_train_num = np.array([label_map[l] for l in y_train_num])
        y_test_num = np.array([label_map[l] for l in y_test_num])
    
    reg_model = build_regressor(
        X_train, y_train_num,
        random_state=RANDOM_STATE_TREE,
        max_depth=MAX_DEPTH,
        min_samples_leaf=MIN_SAMPLES_LEAF
    )
    
    y_pred_reg = reg_predict(reg_model, X_test)
    
    print("\n  Du doan mau don le (Regressor):")
    reg_predict_single(reg_model, [[4, 4, 3, 3]])
    
    y_pred_reg_rounded = np.round(y_pred_reg).astype(int)
    y_pred_reg_rounded = np.clip(y_pred_reg_rounded, 0, 2)
    
    print("\n[DANH GIA] DecisionTreeRegressor:")
    full_evaluation(y_test_num, y_pred_reg_rounded,
                    model_name="DecisionTreeRegressor",
                    target_names=TARGET_NAMES)
    
    # -------------------------------------------------
    # TONG KET
    # -------------------------------------------------
    print("\n" + "=" * 60)
    print("  TONG KET - SO SANH 3 MO HINH")
    print("=" * 60)
    
    from sklearn.metrics import accuracy_score
    acc_gini = accuracy_score(y_test, y_pred_gini) * 100
    acc_entropy = accuracy_score(y_test, y_pred_entropy) * 100
    acc_reg = accuracy_score(y_test_num, y_pred_reg_rounded) * 100
    
    print(f"\n  {'Mo hinh':<35} {'Accuracy':>10}")
    print(f"  {'-'*35} {'-'*10}")
    print(f"  {'DecisionTreeClassifier (Gini)':<35} {acc_gini:>9.2f}%")
    print(f"  {'DecisionTreeClassifier (Entropy)':<35} {acc_entropy:>9.2f}%")
    print(f"  {'DecisionTreeRegressor':<35} {acc_reg:>9.2f}%")
    
    print(f"\n  Cac buoc da thuc hien:")
    print(f"    1. Kiem tra missing values")
    print(f"    2. Kiem tra & xoa duplicates")
    print(f"    3. Thong ke mo ta du lieu")
    print(f"    4. Ma hoa nhan (Label Encoding)")
    print(f"    5. Phan tich Entropy & Information Gain")
    print(f"    6. So sanh Gini vs Entropy criterion")
    print(f"\n  Hoan thanh!")


if __name__ == "__main__":
    main()
