"""
classifier.py - Xay dung mo hinh DecisionTreeClassifier

Su dung chi so Gini, do sau cay = 3, nut nhanh toi thieu 5 phan tu.
"""

from sklearn.tree import DecisionTreeClassifier


def build_classifier(X_train, y_train, criterion="gini", random_state=100,
                     max_depth=3, min_samples_leaf=5):
    """
    Xay dung mo hinh cay quyet dinh phan loai (DecisionTreeClassifier).
    
    Args:
        X_train: Du lieu training (features)
        y_train: Nhan training
        criterion: Tieu chi phan chia ("gini" hoac "entropy")
        random_state: Seed cho random
        max_depth: Do sau toi da cua cay
        min_samples_leaf: So phan tu toi thieu tai nut la
    
    Returns:
        Mo hinh DecisionTreeClassifier da duoc huan luyen
    """
    print(f"\n{'='*50}")
    print(f"  DECISION TREE CLASSIFIER")
    print(f"{'='*50}")
    print(f"  Criterion       : {criterion}")
    print(f"  Max depth        : {max_depth}")
    print(f"  Min samples leaf : {min_samples_leaf}")
    print(f"  Random state     : {random_state}")
    
    clf_gini = DecisionTreeClassifier(
        criterion=criterion,
        random_state=random_state,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf
    )
    
    clf_gini.fit(X_train, y_train)
    
    print(f"\n  [OK] Mo hinh da duoc huan luyen thanh cong!")
    print(f"  So nut trong cay: {clf_gini.tree_.node_count}")
    print(f"  Do sau thuc te  : {clf_gini.get_depth()}")
    
    return clf_gini


def predict(model, X_test):
    """
    Du doan nhan cho tap kiem tra.
    """
    y_pred = model.predict(X_test)
    return y_pred


def predict_single(model, sample):
    """
    Du doan nhan cho mot mau don le.
    
    Vi du: predict_single(model, [[4, 4, 3, 3]])
    """
    result = model.predict(sample)
    print(f"\n  Du doan cho mau {sample}: {result}")
    return result
