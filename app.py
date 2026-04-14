"""
app.py - Streamlit interface for Iris flower classification

Run: python -m streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    precision_score, recall_score, f1_score
)
from src.entropy_gain import (
    calculate_entropy, calculate_gini, find_best_split
)

# =====================================================
# PAGE CONFIG
# =====================================================
st.set_page_config(
    page_title="Iris Decision Tree",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# CSS
# =====================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    .stApp { font-family: 'Inter', sans-serif; }
    .main-header {
        text-align: center; padding: 2rem 1rem 1rem;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 16px; margin-bottom: 1.5rem;
        box-shadow: 0 10px 40px rgba(102, 126, 234, 0.3);
    }
    .main-header h1 { color: white; font-size: 2.2rem; font-weight: 700; margin: 0; }
    .main-header p { color: rgba(255,255,255,0.9); font-size: 1rem; margin-top: 0.4rem; }
    .metric-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        border-radius: 12px; padding: 1.2rem; text-align: center;
        box-shadow: 0 4px 15px rgba(0,0,0,0.08); transition: transform 0.2s ease;
    }
    .metric-card:hover { transform: translateY(-3px); }
    .metric-card .metric-value { font-size: 2rem; font-weight: 700; color: #667eea; }
    .metric-card .metric-label { font-size: 0.85rem; color: #666; margin-top: 0.3rem; }
    .accuracy-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 16px; padding: 1.5rem; text-align: center; color: white;
        box-shadow: 0 8px 30px rgba(102, 126, 234, 0.4);
    }
    .accuracy-card .acc-value { font-size: 3rem; font-weight: 700; }
    .accuracy-card .acc-label { font-size: 1rem; opacity: 0.9; }
    .section-header {
        display: flex; align-items: center; gap: 0.5rem;
        margin: 1rem 0 0.8rem; padding-bottom: 0.5rem; border-bottom: 2px solid #667eea;
    }
    .section-header h3 { margin: 0; color: #333; font-weight: 600; }
    .step-badge {
        display: inline-flex; align-items: center; justify-content: center;
        width: 32px; height: 32px; border-radius: 50%;
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white; font-weight: 700; font-size: 0.9rem; flex-shrink: 0;
    }
    .info-box {
        background: linear-gradient(135deg, #e8f0fe 0%, #d4e4ff 100%);
        border-left: 4px solid #667eea; padding: 1rem 1.2rem;
        border-radius: 0 8px 8px 0; margin: 0.8rem 0; font-size: 0.9rem;
    }
    .prediction-result {
        background: linear-gradient(135deg, #e8f5e9 0%, #c8e6c9 100%);
        border-radius: 12px; padding: 1.5rem; text-align: center;
        border: 2px solid #4caf50; margin: 1rem 0;
    }
    .prediction-result .pred-flower { font-size: 1.8rem; font-weight: 700; color: #2e7d32; }
    footer {visibility: hidden;}
    section[data-testid="stSidebar"] > div {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
    }
    section[data-testid="stSidebar"] .stMarkdown { color: #e0e0e0; }

    /* Main tabs styling */
    div[data-testid="stTabs"] > div[role="tablist"] {
        background: linear-gradient(135deg, #f0f2f6 0%, #e8eaf0 100%);
        border-radius: 12px;
        padding: 4px;
        gap: 4px;
    }
    div[data-testid="stTabs"] > div[role="tablist"] button {
        border-radius: 8px;
        font-weight: 600;
        font-size: 0.9rem;
        padding: 0.6rem 1rem;
    }
    div[data-testid="stTabs"] > div[role="tablist"] button[aria-selected="true"] {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white !important;
    }
</style>
""", unsafe_allow_html=True)

# =====================================================
# HEADER
# =====================================================
st.markdown("""
<div class="main-header">
    <h1>🌸 Iris Flower Classification</h1>
    <p>Decision Tree Classifier & Regressor | Entropy & Information Gain</p>
</div>
""", unsafe_allow_html=True)

# =====================================================
# SIDEBAR
# =====================================================
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.markdown("---")

    st.markdown("### 📊 Data Source")
    data_source = st.radio("Select source:", ["📁 CSV", "📦 Sklearn"], index=0)

    st.markdown("### 🔀 Data Split")
    test_size = st.slider("Test Ratio (%)", 10, 50, 33, 1) / 100
    random_state_split = st.number_input("Random State (split)", 0, 1000, 5)

    st.markdown("### 🌳 Decision Tree")
    max_depth = st.slider("Max Depth", 1, 20, 3)
    min_samples_leaf = st.slider("Min Samples Leaf", 1, 30, 5)
    random_state_tree = st.number_input("Random State (tree)", 0, 1000, 100)

    st.markdown("### 🔧 Preprocessing")
    remove_duplicates = st.checkbox("Remove duplicate rows", value=True)

    st.markdown("---")
    run_button = st.button("🚀 Run Model", use_container_width=True, type="primary")
    if run_button:
        st.session_state["has_run"] = True


# =====================================================
# CONSTANTS & HELPERS
# =====================================================
TARGET_NAMES = ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]
FEATURE_COLUMNS = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
FEATURE_DISPLAY = {
    "sepal_length": "Sepal Length", "sepal_width": "Sepal Width",
    "petal_length": "Petal Length", "petal_width": "Petal Width"
}
FLOWER_EMOJI = {"Iris-setosa": "🌼", "Iris-versicolor": "🌺", "Iris-virginica": "🌷"}


@st.cache_data
def load_data(source):
    if "CSV" in source:
        csv_path = os.path.join(os.path.dirname(__file__), "data", "iris.csv")
        if not os.path.exists(csv_path):
            return None, "File iris.csv not found in data/ directory"
        df = pd.read_csv(csv_path, header=None,
                         names=["sepal_length", "sepal_width", "petal_length", "petal_width", "species"])
    else:
        iris = load_iris()
        df = pd.DataFrame(data=iris.data, columns=FEATURE_COLUMNS)
        df["species"] = [["Iris-setosa", "Iris-versicolor", "Iris-virginica"][t] for t in iris.target]
    return df, None


def preprocess_data(df, remove_dup=True):
    info = {}
    missing = df.isnull().sum()
    info["missing"] = missing
    info["total_missing"] = missing.sum()
    if info["total_missing"] > 0:
        for c in df.select_dtypes(include=[np.number]).columns:
            if df[c].isnull().sum() > 0:
                df[c].fillna(df[c].mean(), inplace=True)
    n_dup = df.duplicated().sum()
    info["n_duplicates"] = n_dup
    if n_dup > 0 and remove_dup:
        df = df.drop_duplicates().reset_index(drop=True)
        info["after_dup_removal"] = len(df)
    info["describe"] = df[FEATURE_COLUMNS].describe()
    le = LabelEncoder()
    df["species_encoded"] = le.fit_transform(df["species"])
    info["label_mapping"] = dict(zip(le.classes_, le.transform(le.classes_)))
    info["label_distribution"] = df["species"].value_counts()
    return df, info


# =====================================================
# LOAD & PREPROCESS DATA (shared across tabs)
# =====================================================
df_raw, err = load_data(data_source)
if err:
    st.error(err)
    st.stop()

df_processed = df_raw.copy()
df_processed, prep_info = preprocess_data(df_processed, remove_dup=remove_duplicates)

# Prepare train/test split (shared)
X = df_processed[FEATURE_COLUMNS]
y = df_processed["species_encoded"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state_split)

# Train models if triggered
has_run = st.session_state.get("has_run", False)
if has_run:
    clf_gini = DecisionTreeClassifier(criterion="gini", max_depth=max_depth,
        min_samples_leaf=min_samples_leaf, random_state=random_state_tree)
    clf_gini.fit(X_train, y_train)
    y_pred_gini = clf_gini.predict(X_test)
    acc_gini = accuracy_score(y_test, y_pred_gini) * 100

    clf_entropy = DecisionTreeClassifier(criterion="entropy", max_depth=max_depth,
        min_samples_leaf=min_samples_leaf, random_state=random_state_tree)
    clf_entropy.fit(X_train, y_train)
    y_pred_entropy = clf_entropy.predict(X_test)
    acc_entropy = accuracy_score(y_test, y_pred_entropy) * 100

    reg = DecisionTreeRegressor(max_depth=max_depth, min_samples_leaf=min_samples_leaf,
        random_state=random_state_tree)
    reg.fit(X_train, y_train)
    y_pred_reg = np.clip(np.round(reg.predict(X_test)).astype(int), 0, 2)
    acc_reg = accuracy_score(y_test, y_pred_reg) * 100


# =====================================================
# MAIN TABS
# =====================================================
main_tab1, main_tab2, main_tab3, main_tab4, main_tab5, main_tab6, main_tab7 = st.tabs([
    "📊 Data",
    "🔧 Preprocessing",
    "📈 Visualization",
    "🧮 Entropy & IG",
    "🌳 Training",
    "🌲 Tree",
    "🔮 Prediction"
])


# =====================================================
# TAB 1: DATA
# =====================================================
with main_tab1:
    st.markdown('<div class="section-header"><span class="step-badge">1</span><h3>Load Data</h3></div>', unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{len(df_raw)}</div><div class="metric-label">Total Samples</div></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{len(FEATURE_COLUMNS)}</div><div class="metric-label">Features</div></div>', unsafe_allow_html=True)
    with col3:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{df_raw["species"].nunique()}</div><div class="metric-label">Classes</div></div>', unsafe_allow_html=True)
    with col4:
        st.markdown(f'<div class="metric-card"><div class="metric-value">📁</div><div class="metric-label">Source: {"CSV" if "CSV" in data_source else "Sklearn"}</div></div>', unsafe_allow_html=True)

    st.markdown("#### Raw Dataset")
    st.dataframe(df_raw, use_container_width=True, height=400)

    st.markdown("#### Train / Test Split")
    split_c1, split_c2, split_c3 = st.columns(3)
    with split_c1:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{len(X_train)}</div><div class="metric-label">Training Set</div></div>', unsafe_allow_html=True)
    with split_c2:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{len(X_test)}</div><div class="metric-label">Testing Set</div></div>', unsafe_allow_html=True)
    with split_c3:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{test_size*100:.0f}%</div><div class="metric-label">Test Ratio</div></div>', unsafe_allow_html=True)


# =====================================================
# TAB 2: PREPROCESSING
# =====================================================
with main_tab2:
    st.markdown('<div class="section-header"><span class="step-badge">2</span><h3>Data Preprocessing</h3></div>', unsafe_allow_html=True)

    sub_miss, sub_dup, sub_stats, sub_encode = st.tabs([
        "🔍 Missing Values", "🔁 Duplicates", "📊 Statistics", "🏷️ Label Encoding"
    ])

    with sub_miss:
        if prep_info["total_missing"] == 0:
            st.success("✅ No missing values found. Data is clean!")
        else:
            st.warning(f"⚠️ Found {prep_info['total_missing']} missing values! Filled with column mean.")
        missing_df = pd.DataFrame({
            "Column": prep_info["missing"].index,
            "Missing Count": prep_info["missing"].values,
            "Ratio (%)": ((prep_info["missing"].values / len(df_raw)) * 100).round(2)
        })
        st.dataframe(missing_df, use_container_width=True, hide_index=True)

    with sub_dup:
        if prep_info["n_duplicates"] == 0:
            st.success("✅ No duplicate rows found!")
        elif remove_duplicates:
            st.info(f"🔁 Found **{prep_info['n_duplicates']}** duplicate rows → Removed. Remaining: **{prep_info['after_dup_removal']}** rows.")
        else:
            st.warning(f"⚠️ Found **{prep_info['n_duplicates']}** duplicate rows (kept as configured).")

    with sub_stats:
        st.dataframe(prep_info["describe"].round(4), use_container_width=True)
        st.markdown("**Label Distribution:**")
        fig_dist = px.pie(values=prep_info["label_distribution"].values,
                          names=prep_info["label_distribution"].index,
                          color_discrete_sequence=["#667eea", "#764ba2", "#f093fb"], hole=0.4)
        fig_dist.update_layout(height=350, margin=dict(t=20, b=20))
        st.plotly_chart(fig_dist, use_container_width=True, key="pie_dist")

    with sub_encode:
        st.markdown("**Label Encoding**: Convert string labels → numeric")
        for name, code in prep_info["label_mapping"].items():
            st.markdown(f"{FLOWER_EMOJI.get(name, '🌸')} `{name}` → **{code}**")
        st.markdown("---")
        st.markdown("**Data after encoding (first 10 rows):**")
        st.dataframe(df_processed.head(10), use_container_width=True)


# =====================================================
# TAB 3: VISUALIZATION
# =====================================================
with main_tab3:
    st.markdown('<div class="section-header"><span class="step-badge">📈</span><h3>Data Visualization</h3></div>', unsafe_allow_html=True)

    viz_tab1, viz_tab2, viz_tab3 = st.tabs(["📊 Scatter Plot", "📦 Box Plot", "📈 Histogram"])

    with viz_tab1:
        sc1, sc2 = st.columns(2)
        with sc1:
            col_x = st.selectbox("X Axis", FEATURE_COLUMNS, index=2, key="scatter_x")
        with sc2:
            col_y = st.selectbox("Y Axis", FEATURE_COLUMNS, index=3, key="scatter_y")
        fig_scatter = px.scatter(df_processed, x=col_x, y=col_y, color="species",
            color_discrete_sequence=["#667eea", "#f093fb", "#43e97b"],
            title=f"{FEATURE_DISPLAY[col_x]} vs {FEATURE_DISPLAY[col_y]}",
            template="plotly_white")
        fig_scatter.update_traces(marker=dict(size=10, line=dict(width=1, color='white')))
        fig_scatter.update_layout(height=550)
        st.plotly_chart(fig_scatter, use_container_width=True, key="scatter_main")

    with viz_tab2:
        fig_box = make_subplots(rows=1, cols=4, subplot_titles=[FEATURE_DISPLAY[c] for c in FEATURE_COLUMNS])
        colors = ["#667eea", "#f093fb", "#43e97b"]
        for i, col in enumerate(FEATURE_COLUMNS):
            for j, sp in enumerate(TARGET_NAMES):
                fig_box.add_trace(go.Box(y=df_processed[df_processed["species"]==sp][col],
                    name=sp, marker_color=colors[j], showlegend=(i==0)), row=1, col=i+1)
        fig_box.update_layout(height=500, template="plotly_white")
        st.plotly_chart(fig_box, use_container_width=True, key="box_main")

    with viz_tab3:
        hist_col = st.selectbox("Select Feature", FEATURE_COLUMNS, index=0, key="hist_col")
        fig_hist = px.histogram(df_processed, x=hist_col, color="species", barmode="overlay", nbins=25, opacity=0.7,
            color_discrete_sequence=["#667eea", "#f093fb", "#43e97b"],
            title=f"Distribution of {FEATURE_DISPLAY[hist_col]}",
            template="plotly_white")
        fig_hist.update_layout(height=450)
        st.plotly_chart(fig_hist, use_container_width=True, key="hist_main")


# =====================================================
# TAB 4: ENTROPY & INFORMATION GAIN
# =====================================================
with main_tab4:
    st.markdown('<div class="section-header"><span class="step-badge">4</span><h3>Entropy &amp; Information Gain</h3></div>', unsafe_allow_html=True)

    y_train_arr = np.array(y_train)
    entropy_total = calculate_entropy(y_train_arr)
    gini_total = calculate_gini(y_train_arr)

    # Impurity of the entire training set (before any split)
    st.markdown("#### Impurity of Entire Training Set (before split)")
    st.markdown(f'<div class="info-box">These values measure the <b>overall disorder</b> of the target label (species) across all <b>{len(y_train_arr)} training samples</b> — not any specific feature.</div>', unsafe_allow_html=True)

    eg_col1, eg_col2 = st.columns(2)
    with eg_col1:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{entropy_total:.4f}</div><div class="metric-label">Entropy(S) — Target: species<br><small style="color:#999">−Σ(p_i × log₂(p_i))</small></div></div>', unsafe_allow_html=True)
    with eg_col2:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{gini_total:.4f}</div><div class="metric-label">Gini(S) — Target: species<br><small style="color:#999">1 − Σ(p_i²)</small></div></div>', unsafe_allow_html=True)

    # Class distribution
    st.markdown("#### Class Distribution (Training Set)")
    classes, counts = np.unique(y_train_arr, return_counts=True)
    class_info = []
    for cls, cnt in zip(classes, counts):
        name = TARGET_NAMES[int(cls)]
        p = cnt / len(y_train_arr)
        class_info.append({"Class": f"{int(cls)} ({name})", "Samples": int(cnt),
                           "Ratio": f"{p*100:.1f}%", "p_i": round(p, 4)})
    st.dataframe(pd.DataFrame(class_info), use_container_width=True, hide_index=True)

    # Information Gain per feature
    st.markdown("#### Information Gain & Gini Gain per Feature")

    results, best = find_best_split(X_train, y_train_arr, FEATURE_COLUMNS)

    ig_data = []
    for r in results:
        ig_data.append({
            "Feature": r["feature"],
            "Threshold": r["best_threshold"],
            "Information Gain": r["information_gain"],
            "Gini Gain": r["gini_gain"],
            "Entropy Left": r["entropy_left"],
            "Entropy Right": r["entropy_right"],
            "Samples Left": r["n_left"],
            "Samples Right": r["n_right"]
        })
    ig_df = pd.DataFrame(ig_data)
    st.dataframe(ig_df, use_container_width=True, hide_index=True)

    # Bar chart
    fig_ig = px.bar(ig_df, x="Feature", y=["Information Gain", "Gini Gain"],
                    barmode="group",
                    color_discrete_sequence=["#667eea", "#f093fb"],
                    title="Information Gain vs Gini Gain Comparison",
                    template="plotly_white")
    fig_ig.update_layout(height=420, yaxis_title="Gain", legend_title="Metric")
    st.plotly_chart(fig_ig, use_container_width=True, key="ig_chart")

    if best:
        st.success(f"🎯 **Best feature to split**: `{best['feature']}` (threshold {best['best_threshold']}) "
                   f"— Info Gain = **{best['information_gain']}**, Gini Gain = **{best['gini_gain']}**")

    # Formula reference
    with st.expander("📝 Formula Reference"):
        st.markdown("""
**Entropy** measures disorder / uncertainty:
```
H(S) = −Σ(p_i × log₂(p_i))
```
- H = 0 → perfectly pure (single class)
- H = log₂(n) → evenly distributed (n classes)

**Gini Index** measures impurity:
```
Gini(S) = 1 − Σ(p_i²)
```

**Information Gain** = reduction in Entropy after splitting by feature A:
```
IG(S, A) = H(S) − Σ(|Sᵥ|/|S| × H(Sᵥ))
```
- Choose the feature with the **highest IG** to split on.
        """)

    st.info("💡 Decision Tree **does not need Feature Scaling** — it splits by thresholds, independent of feature magnitude.")


# =====================================================
# TAB 5: TRAINING & EVALUATION
# =====================================================
with main_tab5:
    if not has_run:
        st.warning("⚠️ Click **🚀 Run Model** in the sidebar to train the models.")
    else:
        st.markdown('<div class="section-header"><span class="step-badge">5</span><h3>Training &amp; Evaluation</h3></div>', unsafe_allow_html=True)

        # Sub-tabs for each model
        m_tab1, m_tab2, m_tab3 = st.tabs(["🌳 Gini Classifier", "📐 Entropy Classifier", "📈 Regressor"])

        models_info = [
            (m_tab1, "Classifier (Gini)", y_pred_gini, acc_gini, clf_gini, "gini"),
            (m_tab2, "Classifier (Entropy)", y_pred_entropy, acc_entropy, clf_entropy, "entropy"),
            (m_tab3, "Regressor", y_pred_reg, acc_reg, reg, "reg")
        ]

        for tab, model_name, y_pred, acc, model_obj, tab_key in models_info:
            with tab:
                res_col1, res_col2 = st.columns([1, 2])
                with res_col1:
                    st.markdown(f'<div class="accuracy-card"><div class="acc-value">{acc:.2f}%</div><div class="acc-label">Accuracy</div></div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="metric-card" style="margin-top:1rem"><div class="metric-value">{model_obj.tree_.node_count}</div><div class="metric-label">Nodes</div></div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="metric-card" style="margin-top:0.5rem"><div class="metric-value">{model_obj.get_depth()}</div><div class="metric-label">Depth</div></div>', unsafe_allow_html=True)

                with res_col2:
                    cm = confusion_matrix(y_test, y_pred)
                    fig_cm = px.imshow(cm, labels=dict(x="Predicted", y="Actual", color="Count"),
                        x=TARGET_NAMES, y=TARGET_NAMES, color_continuous_scale="Purples",
                        text_auto=True, title=f"Confusion Matrix — {model_name}")
                    fig_cm.update_layout(height=380, margin=dict(t=40, b=20))
                    st.plotly_chart(fig_cm, use_container_width=True, key=f"cm_{tab_key}")

                with st.expander(f"📋 Classification Report — {model_name}", expanded=False):
                    report = classification_report(y_test, y_pred, target_names=TARGET_NAMES, output_dict=True)
                    st.dataframe(pd.DataFrame(report).transpose().round(4), use_container_width=True)

                with st.expander(f"🎯 Feature Importance — {model_name}"):
                    fi_df = pd.DataFrame({"Feature": [FEATURE_DISPLAY[c] for c in FEATURE_COLUMNS],
                        "Importance": model_obj.feature_importances_}).sort_values("Importance", ascending=True)
                    fig_fi = px.bar(fi_df, x="Importance", y="Feature", orientation="h",
                        color="Importance", color_continuous_scale=["#c3cfe2", "#667eea", "#764ba2"],
                        template="plotly_white")
                    fig_fi.update_layout(height=300, showlegend=False, margin=dict(t=20, b=20))
                    st.plotly_chart(fig_fi, use_container_width=True, key=f"fi_{tab_key}")

        # Model Comparison
        st.markdown('<div class="section-header"><span class="step-badge">⚡</span><h3>Model Comparison</h3></div>', unsafe_allow_html=True)

        compare_df = pd.DataFrame({
            "Model": ["Classifier (Gini)", "Classifier (Entropy)", "Regressor"],
            "Criterion": ["gini", "entropy", "mse"],
            "Accuracy (%)": [round(acc_gini, 2), round(acc_entropy, 2), round(acc_reg, 2)],
            "Precision": [
                round(precision_score(y_test, y_pred_gini, average="macro"), 4),
                round(precision_score(y_test, y_pred_entropy, average="macro"), 4),
                round(precision_score(y_test, y_pred_reg, average="macro"), 4)
            ],
            "Recall": [
                round(recall_score(y_test, y_pred_gini, average="macro"), 4),
                round(recall_score(y_test, y_pred_entropy, average="macro"), 4),
                round(recall_score(y_test, y_pred_reg, average="macro"), 4)
            ],
            "F1-Score": [
                round(f1_score(y_test, y_pred_gini, average="macro"), 4),
                round(f1_score(y_test, y_pred_entropy, average="macro"), 4),
                round(f1_score(y_test, y_pred_reg, average="macro"), 4)
            ]
        })
        st.dataframe(compare_df, use_container_width=True, hide_index=True)

        fig_compare = px.bar(compare_df, x="Model", y="Accuracy (%)", color="Model",
            color_discrete_sequence=["#667eea", "#43e97b", "#f093fb"],
            text="Accuracy (%)", template="plotly_white")
        fig_compare.update_traces(textposition="outside", textfont_size=16)
        fig_compare.update_layout(height=350, showlegend=False, yaxis_range=[0, 110])
        st.plotly_chart(fig_compare, use_container_width=True, key="compare_chart")


# =====================================================
# TAB 6: TREE VISUALIZATION
# =====================================================
with main_tab6:
    if not has_run:
        st.warning("⚠️ Click **🚀 Run Model** in the sidebar to train the models first.")
    else:
        st.markdown('<div class="section-header"><span class="step-badge">🌲</span><h3>Decision Tree Visualization</h3></div>', unsafe_allow_html=True)

        tree_tab1, tree_tab2, tree_tab3 = st.tabs(["🌳 Gini Classifier", "📐 Entropy Classifier", "📈 Regressor"])

        tree_models = [
            (tree_tab1, "Classifier (Gini)", clf_gini, "tree_gini"),
            (tree_tab2, "Classifier (Entropy)", clf_entropy, "tree_entropy"),
            (tree_tab3, "Regressor", reg, "tree_reg")
        ]

        for t_tab, t_name, t_model, t_key in tree_models:
            with t_tab:
                # Tree info
                tc1, tc2, tc3 = st.columns(3)
                with tc1:
                    st.markdown(f'<div class="metric-card"><div class="metric-value">{t_model.get_depth()}</div><div class="metric-label">Depth</div></div>', unsafe_allow_html=True)
                with tc2:
                    st.markdown(f'<div class="metric-card"><div class="metric-value">{t_model.tree_.node_count}</div><div class="metric-label">Nodes</div></div>', unsafe_allow_html=True)
                with tc3:
                    st.markdown(f'<div class="metric-card"><div class="metric-value">{t_model.get_n_leaves()}</div><div class="metric-label">Leaves</div></div>', unsafe_allow_html=True)

                st.markdown("---")

                # Plot tree
                fig_tree, ax = plt.subplots(1, 1, figsize=(20, 10), dpi=120)
                plot_tree(
                    t_model,
                    feature_names=FEATURE_COLUMNS,
                    class_names=TARGET_NAMES if isinstance(t_model, DecisionTreeClassifier) else None,
                    filled=True,
                    rounded=True,
                    fontsize=10,
                    proportion=True,
                    impurity=True,
                    ax=ax
                )
                ax.set_title(f"Decision Tree — {t_name}", fontsize=16, fontweight="bold", pad=20)
                fig_tree.patch.set_facecolor("white")
                fig_tree.tight_layout()
                st.pyplot(fig_tree)
                plt.close(fig_tree)

                # Text rules
                with st.expander(f"📜 Decision Rules — {t_name}"):
                    from sklearn.tree import export_text
                    rules = export_text(
                        t_model,
                        feature_names=FEATURE_COLUMNS,
                        show_weights=True
                    )
                    st.code(rules, language="text")


# =====================================================
# TAB 7: PREDICTION
# =====================================================
with main_tab7:
    st.markdown('<div class="section-header"><span class="step-badge">🔮</span><h3>Predict New Sample</h3></div>', unsafe_allow_html=True)
    st.markdown('<div class="info-box">Enter 4 feature values of a flower to predict its species</div>', unsafe_allow_html=True)

    pc1, pc2, pc3, pc4 = st.columns(4)
    with pc1: sl = st.number_input("Sepal Length (cm)", 0.0, 10.0, 5.1, 0.1)
    with pc2: sw = st.number_input("Sepal Width (cm)", 0.0, 10.0, 3.5, 0.1)
    with pc3: pl = st.number_input("Petal Length (cm)", 0.0, 10.0, 1.4, 0.1)
    with pc4: pw = st.number_input("Petal Width (cm)", 0.0, 10.0, 0.2, 0.1)

    if st.button("🔮 Predict", use_container_width=True):
        if has_run:
            sample = pd.DataFrame([[sl, sw, pl, pw]], columns=FEATURE_COLUMNS)
            p_gini = TARGET_NAMES[clf_gini.predict(sample)[0]]
            p_entropy = TARGET_NAMES[clf_entropy.predict(sample)[0]]
            p_reg = TARGET_NAMES[int(np.clip(np.round(reg.predict(sample)[0]), 0, 2))]

            rc1, rc2, rc3 = st.columns(3)
            with rc1:
                st.markdown(f'<div class="prediction-result"><div style="font-size:0.9rem;color:#666">Gini</div><div class="pred-flower">{FLOWER_EMOJI.get(p_gini)} {p_gini}</div></div>', unsafe_allow_html=True)
            with rc2:
                st.markdown(f'<div class="prediction-result"><div style="font-size:0.9rem;color:#666">Entropy</div><div class="pred-flower">{FLOWER_EMOJI.get(p_entropy)} {p_entropy}</div></div>', unsafe_allow_html=True)
            with rc3:
                st.markdown(f'<div class="prediction-result"><div style="font-size:0.9rem;color:#666">Regressor</div><div class="pred-flower">{FLOWER_EMOJI.get(p_reg)} {p_reg}</div></div>', unsafe_allow_html=True)
        else:
            st.warning("⚠️ Please click **🚀 Run Model** in the sidebar first!")


# =====================================================
# FOOTER
# =====================================================
st.markdown("---")
st.markdown('<div style="text-align:center;color:#999;font-size:0.85rem">🌸 Iris Decision Tree | Entropy & Information Gain | Introduction to AI</div>', unsafe_allow_html=True)
