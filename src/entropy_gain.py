"""
entropy_gain.py - Tinh Entropy va Information Gain thu cong

Module nay minh hoa cach Decision Tree chon dac trung de phan chia:
  1. Tinh Entropy cua tap du lieu
  2. Tinh Gini Index cua tap du lieu
  3. Tinh Information Gain cho tung dac trung
  4. So sanh Gini vs Entropy

Cong thuc:
  Entropy(S) = -sum(p_i * log2(p_i))   voi p_i la ti le cua lop i
  Gini(S)    = 1 - sum(p_i^2)
  Information Gain(S, A) = Entropy(S) - sum(|S_v|/|S| * Entropy(S_v))
"""

import numpy as np
import pandas as pd


def calculate_entropy(y):
    """
    Tinh Entropy cua tap du lieu.

    Entropy do muc do "hon loan" (uncertainty) cua du lieu.
    - Entropy = 0  -> tap du lieu hoan toan thuan (chi co 1 lop)
    - Entropy = 1  -> tap du lieu co 2 lop bang nhau (50/50)
    - Entropy = log2(n_classes) -> cac lop phan bo deu nhau

    Cong thuc: H(S) = -sum(p_i * log2(p_i))

    Args:
        y: Mang nhan (labels), vi du: [0, 0, 1, 1, 2, 2]

    Returns:
        entropy: Gia tri entropy (float)
    """
    y = np.array(y)
    n = len(y)
    if n == 0:
        return 0.0

    # Dem so luong tung lop
    _, counts = np.unique(y, return_counts=True)

    # Tinh ti le (probability) cua tung lop
    probabilities = counts / n

    # Tinh entropy: -sum(p * log2(p))
    # Bo qua cac p = 0 (vi log2(0) = -inf)
    entropy = 0.0
    for p in probabilities:
        if p > 0:
            entropy -= p * np.log2(p)

    return entropy


def calculate_gini(y):
    """
    Tinh Gini Index cua tap du lieu.

    Gini do muc do "tap" (impurity) cua du lieu.
    - Gini = 0    -> tap du lieu hoan toan thuan (chi co 1 lop)
    - Gini = 0.5  -> tap du lieu co 2 lop bang nhau (50/50)

    Cong thuc: Gini(S) = 1 - sum(p_i^2)

    Args:
        y: Mang nhan (labels)

    Returns:
        gini: Gia tri Gini Index (float)
    """
    y = np.array(y)
    n = len(y)
    if n == 0:
        return 0.0

    _, counts = np.unique(y, return_counts=True)
    probabilities = counts / n

    # Gini = 1 - sum(p_i^2)
    gini = 1.0 - np.sum(probabilities ** 2)

    return gini


def calculate_information_gain(X, y, feature_name, threshold):
    """
    Tinh Information Gain khi chia tap S theo dac trung A tai nguong threshold.

    Information Gain = Entropy(S) - Entropy_sau_chia(S)

    Entropy_sau_chia = (|S_left|/|S|)*Entropy(S_left) + (|S_right|/|S|)*Entropy(S_right)

    Args:
        X: DataFrame chua features
        y: Mang nhan
        feature_name: Ten dac trung de chia
        threshold: Nguong chia

    Returns:
        info_gain: Gia tri Information Gain
        entropy_parent: Entropy truoc chia
        entropy_left: Entropy nhanh trai (<=threshold)
        entropy_right: Entropy nhanh phai (>threshold)
        n_left: So mau nhanh trai
        n_right: So mau nhanh phai
    """
    y = np.array(y)
    n = len(y)

    # Entropy truoc chia (parent)
    entropy_parent = calculate_entropy(y)

    # Chia du lieu theo nguong
    if isinstance(X, pd.DataFrame):
        mask = X[feature_name].values <= threshold
    else:
        mask = X[:, feature_name] <= threshold

    y_left = y[mask]      # Nhanh trai: <= threshold
    y_right = y[~mask]    # Nhanh phai: > threshold

    n_left = len(y_left)
    n_right = len(y_right)

    if n_left == 0 or n_right == 0:
        return 0.0, entropy_parent, 0.0, 0.0, n_left, n_right

    # Entropy sau chia (weighted average)
    entropy_left = calculate_entropy(y_left)
    entropy_right = calculate_entropy(y_right)

    entropy_after = (n_left / n) * entropy_left + (n_right / n) * entropy_right

    # Information Gain = Entropy truoc - Entropy sau
    info_gain = entropy_parent - entropy_after

    return info_gain, entropy_parent, entropy_left, entropy_right, n_left, n_right


def find_best_split(X, y, feature_columns=None):
    """
    Tim dac trung va nguong tot nhat de chia (theo Information Gain).

    Duyet qua tung dac trung, tung nguong (mid-point giua cac gia tri),
    tinh Information Gain, chon cai lon nhat.

    Args:
        X: DataFrame chua features
        y: Mang nhan
        feature_columns: Danh sach ten cot (neu X la DataFrame)

    Returns:
        results: List cac dict chua ket qua cho tung dac trung
        best: Dict chua dac trung va nguong tot nhat
    """
    y = np.array(y)

    if feature_columns is None:
        feature_columns = X.columns.tolist() if isinstance(X, pd.DataFrame) else list(range(X.shape[1]))

    results = []

    for col in feature_columns:
        if isinstance(X, pd.DataFrame):
            values = X[col].values
        else:
            values = X[:, col]

        # Sap xep va lay cac nguong (midpoints)
        sorted_vals = np.sort(np.unique(values))
        if len(sorted_vals) < 2:
            continue

        best_gain_for_col = 0.0
        best_threshold_for_col = 0.0
        best_details = None

        for i in range(len(sorted_vals) - 1):
            threshold = (sorted_vals[i] + sorted_vals[i + 1]) / 2.0

            gain, e_parent, e_left, e_right, n_left, n_right = \
                calculate_information_gain(X, y, col, threshold)

            if gain > best_gain_for_col:
                best_gain_for_col = gain
                best_threshold_for_col = threshold
                best_details = {
                    "entropy_parent": e_parent,
                    "entropy_left": e_left,
                    "entropy_right": e_right,
                    "n_left": n_left,
                    "n_right": n_right
                }

        # Tinh Gini cho nguong tot nhat
        if best_details:
            if isinstance(X, pd.DataFrame):
                mask = X[col].values <= best_threshold_for_col
            else:
                mask = X[:, col] <= best_threshold_for_col
            gini_parent = calculate_gini(y)
            gini_left = calculate_gini(y[mask])
            gini_right = calculate_gini(y[~mask])
            n_total = len(y)
            gini_after = (best_details["n_left"]/n_total)*gini_left + \
                         (best_details["n_right"]/n_total)*gini_right
            gini_gain = gini_parent - gini_after
        else:
            gini_parent = gini_left = gini_right = gini_gain = 0.0

        results.append({
            "feature": col,
            "best_threshold": round(best_threshold_for_col, 4),
            "information_gain": round(best_gain_for_col, 4),
            "gini_gain": round(gini_gain, 4),
            "entropy_parent": round(best_details["entropy_parent"], 4) if best_details else 0,
            "entropy_left": round(best_details["entropy_left"], 4) if best_details else 0,
            "entropy_right": round(best_details["entropy_right"], 4) if best_details else 0,
            "gini_parent": round(gini_parent, 4),
            "gini_left": round(gini_left, 4),
            "gini_right": round(gini_right, 4),
            "n_left": best_details["n_left"] if best_details else 0,
            "n_right": best_details["n_right"] if best_details else 0
        })

    # Sap xep theo Information Gain giam dan
    results.sort(key=lambda x: x["information_gain"], reverse=True)

    best = results[0] if results else None

    return results, best


def print_entropy_gain_analysis(X, y, feature_columns=None, target_names=None):
    """
    In ra phan tich Entropy va Information Gain cho tung dac trung.

    Args:
        X: DataFrame chua features
        y: Mang nhan
        feature_columns: Ten cac cot dac trung
        target_names: Ten cac lop (de hien thi)
    """
    y_arr = np.array(y)

    if feature_columns is None:
        feature_columns = X.columns.tolist() if isinstance(X, pd.DataFrame) else [f"Feature_{i}" for i in range(X.shape[1])]

    print("\n" + "=" * 60)
    print("  PHAN TICH ENTROPY & INFORMATION GAIN")
    print("=" * 60)

    # 1. Entropy va Gini cua toan bo tap du lieu
    entropy_total = calculate_entropy(y_arr)
    gini_total = calculate_gini(y_arr)

    print(f"\n  [1] Do do tap cua toan bo tap du lieu (truoc khi chia)")
    print(f"  " + "-" * 50)
    print(f"  Tong so mau : {len(y_arr)}")

    # Phan bo lop
    classes, counts = np.unique(y_arr, return_counts=True)
    for cls, cnt in zip(classes, counts):
        name = target_names[int(cls)] if target_names and int(cls) < len(target_names) else str(cls)
        p = cnt / len(y_arr)
        print(f"    Lop {cls} ({name}): {cnt} mau ({p*100:.1f}%)")

    print(f"\n  Entropy(S) = -sum(p_i * log2(p_i))")
    entropy_parts = []
    for cls, cnt in zip(classes, counts):
        p = cnt / len(y_arr)
        part = -p * np.log2(p)
        entropy_parts.append(f"(-{p:.4f}*log2({p:.4f}))")
    print(f"             = {' + '.join(entropy_parts)}")
    print(f"             = {entropy_total:.4f}")

    print(f"\n  Gini(S)    = 1 - sum(p_i^2)")
    gini_parts = [f"{(cnt/len(y_arr)):.4f}^2" for cnt in counts]
    print(f"             = 1 - ({' + '.join(gini_parts)})")
    print(f"             = {gini_total:.4f}")

    # 2. Information Gain cho tung dac trung
    print(f"\n  [2] Information Gain cho tung dac trung (nut goc)")
    print(f"  " + "-" * 50)

    results, best = find_best_split(X, y_arr, feature_columns)

    for i, r in enumerate(results):
        marker = " *** TOT NHAT ***" if i == 0 else ""
        print(f"\n  Dac trung: {r['feature']}")
        print(f"    Nguong tot nhat    : {r['feature']} <= {r['best_threshold']}")
        print(f"    Nhanh trai (<= )   : {r['n_left']} mau, Entropy = {r['entropy_left']}, Gini = {r['gini_left']}")
        print(f"    Nhanh phai (> )    : {r['n_right']} mau, Entropy = {r['entropy_right']}, Gini = {r['gini_right']}")
        print(f"    Information Gain   : {r['information_gain']}{marker}")
        print(f"    Gini Gain          : {r['gini_gain']}")

    # 3. Ket luan
    if best:
        print(f"\n  [3] Ket luan")
        print(f"  " + "-" * 50)
        print(f"  => Cay quyet dinh se chon dac trung '{best['feature']}' (nguong {best['best_threshold']})")
        print(f"     de chia tai nut goc vi co Information Gain cao nhat = {best['information_gain']}")

    # 4. Bang tong hop
    print(f"\n  [4] Bang tong hop")
    print(f"  " + "-" * 50)
    print(f"  {'Dac trung':<16} {'Nguong':>8} {'Info Gain':>12} {'Gini Gain':>12} {'Trai':>6} {'Phai':>6}")
    print(f"  {'-'*16} {'-'*8} {'-'*12} {'-'*12} {'-'*6} {'-'*6}")
    for r in results:
        print(f"  {r['feature']:<16} {r['best_threshold']:>8} {r['information_gain']:>12} {r['gini_gain']:>12} {r['n_left']:>6} {r['n_right']:>6}")

    return results, best
