"""
regressor.py - Xay dung mo hinh DecisionTreeRegressor (Cay hoi quy)

Thuc hien cac buoc tuong tu DecisionTreeClassifier nhung dung cay hoi quy.
"""

from sklearn.tree import DecisionTreeRegressor


def build_regressor(X_train, y_train, random_state=100,
                    max_depth=3, min_samples_leaf=5):
    """
    Xay dung mo hinh cay quyet dinh hoi quy (DecisionTreeRegressor).
    
    Args:
        X_train: Du lieu training (features)
        y_train: Nhan training (dang so)
        random_state: Seed cho random
        max_depth: Do sau toi da cua cay
        min_samples_leaf: So phan tu toi thieu tai nut la
    
    Returns:
        Mo hinh DecisionTreeRegressor da duoc huan luyen
    """
    print(f"\n{'='*50}")
    print(f"  DECISION TREE REGRESSOR")
    print(f"{'='*50}")
    print(f"  Max depth        : {max_depth}")
    print(f"  Min samples leaf : {min_samples_leaf}")
    print(f"  Random state     : {random_state}")
    
    reg = DecisionTreeRegressor(
        random_state=random_state,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf
    )
    
    reg.fit(X_train, y_train)
    
    print(f"\n  [OK] Mo hinh hoi quy da duoc huan luyen thanh cong!")
    print(f"  So nut trong cay: {reg.tree_.node_count}")
    print(f"  Do sau thuc te  : {reg.get_depth()}")
    
    return reg


def predict(model, X_test):
    """
    Du doan gia tri cho tap kiem tra.
    """
    y_pred = model.predict(X_test)
    return y_pred


def predict_single(model, sample):
    """
    Du doan gia tri cho mot mau don le.
    """
    result = model.predict(sample)
    print(f"\n  Du doan cho mau {sample}: {result}")
    return result
