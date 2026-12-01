import io
import hashlib
import warnings

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import plotly.express as px

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_absolute_error, mean_squared_error, r2_score,
    confusion_matrix, classification_report, roc_curve, auc
)
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC
import joblib

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="ML AutoPilot",
    page_icon="🤖",
    layout="wide"
)


# ------------------------- PROFESSIONAL THEME -------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root { --navy:#101d33; --blue:#246fca; --ink:#17243a; --muted:#64748b; --line:#e2e8f0; }
html, body, [class*="css"] { font-family:'Inter',sans-serif; }
.stApp { background:#f4f7fb; color:var(--ink); }
.block-container { max-width:1480px; padding-top:1.8rem; padding-bottom:3rem; }
section[data-testid="stSidebar"] { background:linear-gradient(180deg,#101d33 0%,#0b1425 100%); border-right:1px solid #243653; }
section[data-testid="stSidebar"] * { color:#edf4ff; }
section[data-testid="stSidebar"] [data-testid="stRadio"] label { background:transparent; border-radius:9px; padding:5px 8px; }
section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background:#1d3454; }
h1,h2,h3 { color:#17243a !important; letter-spacing:-.02em; }
p, label, .stMarkdown { color:#42526b; }
.hero { padding:30px 34px; border-radius:18px; background:linear-gradient(110deg,#1759a6 0%,#287fce 58%,#459fe0 100%); box-shadow:0 12px 28px rgba(30,91,155,.16); margin-bottom:24px; }
.hero-kicker { color:#d8ebff; font-size:12px; font-weight:800; letter-spacing:.15em; text-transform:uppercase; }
.hero-title { color:#fff; font-size:32px; font-weight:800; margin:8px 0; }
.hero-sub { color:#edf6ff; font-size:15px; max-width:850px; }
.section-label { color:#246fca; font-size:12px; font-weight:800; letter-spacing:.13em; text-transform:uppercase; margin:22px 0 10px; }
.metric-card { background:#fff; border:1px solid #e3eaf3; border-radius:14px; padding:18px 20px; min-height:112px; box-shadow:0 4px 14px rgba(28,48,76,.04); }
.metric-label { color:#64748b; font-size:12px; font-weight:700; letter-spacing:.08em; text-transform:uppercase; }
.metric-value { color:#17243a; font-size:28px; font-weight:800; margin-top:8px; }
.metric-note { color:#8290a5; font-size:12px; margin-top:3px; }
.step-card { background:#fff; border:1px solid #e3eaf3; border-radius:14px; padding:17px; min-height:135px; box-shadow:0 4px 14px rgba(28,48,76,.035); }
.step-num { color:#2878c8; font-size:12px; font-weight:800; letter-spacing:.1em; }
.step-title { color:#17243a; font-weight:750; font-size:16px; margin:8px 0 5px; }
.step-desc { color:#64748b; font-size:12px; line-height:1.5; }
div[data-testid="stMetric"] { background:#fff; border:1px solid #e3eaf3; padding:13px 16px; border-radius:12px; }
.stButton > button { border-radius:9px; border:1px solid #246fca; background:#246fca; color:white; font-weight:700; padding:.55rem 1rem; }
.stButton > button:hover { border-color:#174f91; background:#174f91; color:white; }
.stDownloadButton > button { border-radius:9px; }
[data-testid="stDataFrame"] { border:1px solid #e3eaf3; border-radius:10px; overflow:hidden; }
hr { border-color:#e2e8f0; }
.small-muted { color:#8290a5; font-size:12px; }
</style>
""", unsafe_allow_html=True)

# ------------------------- SESSION STATE -------------------------
DEFAULTS = {
    "dataset": None,
    "dataset_name": None,
    "dataset_hash": None,
    "cleaned_dataset": None,
    "split_data": None,
    "trained_models": {},
    "model_results": {},
    "optimized_model": None,
    "optimized_model_name": None,
    "best_model_name": None,
    "best_model": None,
    "prediction_df": None,
}
for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


def clear_downstream():
    """Clear all results that depend on the current dataset."""
    st.session_state.cleaned_dataset = None
    st.session_state.split_data = None
    st.session_state.trained_models = {}
    st.session_state.model_results = {}
    st.session_state.optimized_model = None
    st.session_state.optimized_model_name = None
    st.session_state.best_model_name = None
    st.session_state.best_model = None
    st.session_state.prediction_df = None


def get_working_df():
    if st.session_state.cleaned_dataset is not None:
        return st.session_state.cleaned_dataset.copy()
    if st.session_state.dataset is not None:
        return st.session_state.dataset.copy()
    return None


def make_preprocessor(X):
    numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=np.number).columns.tolist()

    transformers = []
    if numeric_cols:
        numeric_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
        transformers.append(("numeric", numeric_pipe, numeric_cols))

    if categorical_cols:
        categorical_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ])
        transformers.append(("categorical", categorical_pipe, categorical_cols))

    if not transformers:
        raise ValueError("No usable input features were found.")

    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_pipeline(model, X):
    return Pipeline([
        ("preprocessor", make_preprocessor(X)),
        ("model", model)
    ])


def get_models(problem_type):
    if problem_type == "Classification":
        return {
            "Logistic Regression": LogisticRegression(max_iter=2000),
            "Decision Tree": DecisionTreeClassifier(random_state=42),
            "Random Forest": RandomForestClassifier(
                n_estimators=150, random_state=42, n_jobs=-1
            ),
            "Support Vector Machine": SVC(probability=True, random_state=42)
        }
    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(),
        "Decision Tree Regressor": DecisionTreeRegressor(random_state=42),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=150, random_state=42, n_jobs=-1
        )
    }


def evaluate_model(model, X_test, y_test, problem_type):
    predictions = model.predict(X_test)
    if problem_type == "Classification":
        average = "weighted"
        return {
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions, average=average, zero_division=0),
            "Recall": recall_score(y_test, predictions, average=average, zero_division=0),
            "F1 Score": f1_score(y_test, predictions, average=average, zero_division=0)
        }
    return {
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "R2 Score": r2_score(y_test, predictions)
    }


def invalidate_after_cleaning():
    clear_downstream()


# ------------------------- SIDEBAR -------------------------
st.sidebar.title("🤖 ML AutoPilot")
st.sidebar.caption("INTELLIGENT ML PLATFORM  •  v2.0")
pages = [
    "01 · Dashboard",
    "02 · Upload Dataset",
    "03 · EDA",
    "04 · Data Cleaning",
    "05 · Preprocessing",
    "06 · Train-Test Split",
    "07 · Model Selection",
    "08 · Model Optimization",
    "09 · Results & Download"
]
page_names = [item.split(" · ", 1)[1] for item in pages]
if "nav_target" in st.session_state and st.session_state["nav_target"] in page_names:
    default_page_index = page_names.index(st.session_state.pop("nav_target"))
else:
    default_page_index = 0
selected_navigation = st.sidebar.radio("WORKFLOW", pages, index=default_page_index)
page = selected_navigation.split(" · ", 1)[1]
st.sidebar.divider()
st.sidebar.caption("Version 2.0.0")
st.sidebar.success("System Online")

df_current = get_working_df()

# ------------------------- DASHBOARD -------------------------
if page == "Dashboard":
    st.markdown("""
    <div class="hero">
      <div class="hero-kicker">Intelligent machine learning workspace</div>
      <div class="hero-title">Build models. Discover insights. Move faster.</div>
      <div class="hero-sub">A guided, end-to-end machine-learning workspace. Upload a CSV, explore your data, prepare features, train models and download your results — all in one place.</div>
    </div>
    """, unsafe_allow_html=True)

    dataset = st.session_state.dataset
    cleaned = st.session_state.cleaned_dataset
    if dataset is None:
        st.markdown('<div class="section-label">Get started</div>', unsafe_allow_html=True)
        left, right = st.columns([1.35, 1])
        with left:
            st.markdown("### Your ML workspace is ready")
            st.write("Start with a CSV dataset. ML AutoPilot will guide you through every stage of the workflow.")
            if st.button("＋  Upload your first dataset", type="primary", use_container_width=True):
                st.session_state["nav_target"] = "Upload Dataset"
                st.rerun()
        with right:
            st.markdown("""
            <div class="step-card">
              <div class="step-num">QUICK START</div>
              <div class="step-title">What you need</div>
              <div class="step-desc">• A CSV file with feature columns<br>• One column to predict (target)<br>• Both classification and regression datasets are supported</div>
            </div>
            """, unsafe_allow_html=True)
    else:
        rows, cols = dataset.shape
        missing = int(dataset.isna().sum().sum())
        duplicates = int(dataset.duplicated().sum())
        numeric_count = len(dataset.select_dtypes(include=np.number).columns)
        categorical_count = cols - numeric_count

        st.markdown('<div class="section-label">Workspace overview</div>', unsafe_allow_html=True)
        metrics = st.columns(4)
        metric_data = [
            ("RECORDS", f"{rows:,}", "Rows in uploaded dataset"),
            ("COLUMNS", f"{cols:,}", f"{numeric_count} numeric · {categorical_count} categorical"),
            ("MISSING VALUES", f"{missing:,}", "Values requiring attention"),
            ("DUPLICATE ROWS", f"{duplicates:,}", "Potential repeated records"),
        ]
        for col, (label, value, note) in zip(metrics, metric_data):
            with col:
                st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>', unsafe_allow_html=True)

        st.markdown('<div class="section-label">Current dataset</div>', unsafe_allow_html=True)
        a, b = st.columns([1.2, 1])
        with a:
            st.markdown(f"### 📄 {st.session_state.dataset_name or 'Uploaded dataset'}")
            st.dataframe(dataset.head(6), use_container_width=True, height=250)
        with b:
            st.markdown("### Data profile")
            profile = pd.DataFrame({
                "Data type": ["Numeric", "Categorical", "Date/time", "Other"],
                "Columns": [
                    numeric_count,
                    categorical_count,
                    len(dataset.select_dtypes(include=["datetime"]).columns),
                    0
                ]
            })
            st.dataframe(profile, hide_index=True, use_container_width=True)
            st.caption("Tip: choose your prediction/target column in the Train-Test Split or Model Selection stage, depending on the workflow prompts.")

        st.markdown('<div class="section-label">Project progress</div>', unsafe_allow_html=True)
        stages = [
            ("01", "Upload", "Bring in a CSV dataset"),
            ("02", "Explore", "Understand patterns and columns"),
            ("03", "Clean", "Handle missing and duplicate data"),
            ("04", "Prepare", "Encode and scale features"),
            ("05", "Split", "Create training and test sets"),
            ("06", "Train", "Compare machine-learning models"),
            ("07", "Optimize", "Tune model parameters"),
            ("08", "Evaluate", "Review metrics and download results"),
        ]
        stage_cols = st.columns(4)
        for i, (num, title, desc) in enumerate(stages):
            with stage_cols[i % 4]:
                st.markdown(f'<div class="step-card"><div class="step-num">STEP {num}</div><div class="step-title">{title}</div><div class="step-desc">{desc}</div></div>', unsafe_allow_html=True)
        st.markdown("")
        if st.button("Continue to EDA  →", use_container_width=False):
            st.session_state["nav_target"] = "EDA"
            st.rerun()

    st.markdown('<div class="section-label">Platform capabilities</div>', unsafe_allow_html=True)
    cap_cols = st.columns(3)
    capabilities = [
        ("📊", "Explore data", "Interactive summaries, distributions and feature relationships."),
        ("🧠", "Train models", "Classification and regression algorithms in a guided workflow."),
        ("📦", "Export results", "Download trained models, predictions and evaluation reports."),
    ]
    for col, (icon, title, desc) in zip(cap_cols, capabilities):
        with col:
            st.markdown(f'<div class="step-card"><div style="font-size:24px">{icon}</div><div class="step-title">{title}</div><div class="step-desc">{desc}</div></div>', unsafe_allow_html=True)

# ------------------------- UPLOAD DATASET -------------------------
elif page == "Upload Dataset":
    st.title("📥 Upload Dataset")
    st.write("Upload a CSV file to begin your machine-learning workflow.")
    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded_file is not None:
        try:
            raw_bytes = uploaded_file.getvalue()
            new_hash = hashlib.sha256(raw_bytes).hexdigest()
            new_df = pd.read_csv(io.BytesIO(raw_bytes))

            if new_df.empty:
                st.error("The uploaded CSV file is empty.")
            elif new_df.shape[1] < 2:
                st.error("The CSV must contain at least one feature column and one target column.")
            else:
                if new_hash != st.session_state.dataset_hash:
                    clear_downstream()
                    st.session_state.dataset = new_df.copy()
                    st.session_state.dataset_hash = new_hash
                st.session_state.dataset_name = uploaded_file.name
                st.success(f"Successfully uploaded: {uploaded_file.name}")
                a, b, c, d = st.columns(4)
                a.metric("Rows", f"{len(new_df):,}")
                b.metric("Columns", new_df.shape[1])
                c.metric("Missing Values", int(new_df.isna().sum().sum()))
                d.metric("Duplicate Rows", int(new_df.duplicated().sum()))
                st.subheader("Dataset Preview")
                st.dataframe(new_df.head(10), use_container_width=True)
                st.subheader("Column Information")
                info_df = pd.DataFrame({
                    "Column": new_df.columns,
                    "Data Type": [str(t) for t in new_df.dtypes],
                    "Missing Values": new_df.isna().sum().values,
                    "Unique Values": new_df.nunique(dropna=True).values
                })
                st.dataframe(info_df, use_container_width=True)
        except Exception as exc:
            st.error(f"Could not read this CSV file: {exc}")

# ------------------------- EDA -------------------------
elif page == "EDA":
    st.title("📊 Exploratory Data Analysis")
    if df_current is None:
        st.warning("Please upload a dataset first.")
    else:
        st.write("Explore dataset structure, distributions and feature relationships with interactive charts.")
        a, b, c, d = st.columns(4)
        a.metric("Total Records", f"{len(df_current):,}")
        b.metric("Total Features", df_current.shape[1])
        numeric_cols = df_current.select_dtypes(include=np.number).columns.tolist()
        categorical_cols = df_current.select_dtypes(exclude=np.number).columns.tolist()
        c.metric("Numerical Features", len(numeric_cols))
        d.metric("Categorical Features", len(categorical_cols))

        overview_tab, distribution_tab, relationship_tab, missing_tab = st.tabs([
            "Data Overview", "Distributions", "Relationships", "Missing Values"
        ])
        with overview_tab:
            st.subheader("Statistical Summary")
            st.dataframe(df_current.describe(include="all").transpose(), use_container_width=True)
            st.subheader("Dataset Preview")
            st.dataframe(df_current.head(20), use_container_width=True)
        with distribution_tab:
            if numeric_cols:
                chosen_numeric = st.selectbox("Choose a numerical column", numeric_cols, key="eda_numeric")
                fig = px.histogram(df_current, x=chosen_numeric, nbins=35, marginal="box",
                                   title=f"Distribution of {chosen_numeric}", template="plotly_white")
                fig.update_layout(height=430)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No numerical columns are available for a distribution chart.")
            if categorical_cols:
                chosen_category = st.selectbox("Choose a categorical column", categorical_cols, key="eda_category")
                counts = df_current[chosen_category].fillna("Missing").astype(str).value_counts().head(20).rename_axis("Category").reset_index(name="Count")
                fig = px.bar(counts, x="Category", y="Count", title=f"Top categories in {chosen_category}", template="plotly_white")
                fig.update_layout(height=430)
                st.plotly_chart(fig, use_container_width=True)
        with relationship_tab:
            if len(numeric_cols) >= 2:
                x_col, y_col = st.columns(2)
                with x_col:
                    x_feature = st.selectbox("X-axis", numeric_cols, index=0, key="eda_x")
                with y_col:
                    y_feature = st.selectbox("Y-axis", numeric_cols, index=1, key="eda_y")
                color_options = [None] + categorical_cols
                color_feature = st.selectbox("Colour points by (optional)", color_options, key="eda_color")
                fig = px.scatter(df_current, x=x_feature, y=y_feature, color=color_feature,
                                 title=f"{x_feature} vs {y_feature}", template="plotly_white", opacity=.75)
                fig.update_layout(height=480)
                st.plotly_chart(fig, use_container_width=True)
                corr = df_current[numeric_cols].corr(numeric_only=True)
                fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                                title="Numerical Feature Correlation", template="plotly_white")
                fig.update_layout(height=550)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("At least two numerical columns are required for relationship charts.")
        with missing_tab:
            missing = df_current.isna().sum().reset_index()
            missing.columns = ["Column", "Missing Values"]
            missing = missing[missing["Missing Values"] > 0]
            if missing.empty:
                st.success("No missing values found in this dataset.")
            else:
                fig = px.bar(missing, x="Column", y="Missing Values", title="Missing Values by Column", template="plotly_white")
                fig.update_layout(height=420)
                st.plotly_chart(fig, use_container_width=True)
                st.dataframe(missing, use_container_width=True)

# ------------------------- DATA CLEANING -------------------------
elif page == "Data Cleaning":
    st.title("🧹 Data Cleaning")
    if st.session_state.dataset is None:
        st.warning("Please upload a dataset first.")
    else:
        if st.session_state.cleaned_dataset is None:
            st.session_state.cleaned_dataset = st.session_state.dataset.copy()
        clean_df = st.session_state.cleaned_dataset.copy()
        a, b, c, d = st.columns(4)
        a.metric("Original Rows", f"{len(st.session_state.dataset):,}")
        b.metric("Current Rows", f"{len(clean_df):,}")
        c.metric("Missing Values", int(clean_df.isna().sum().sum()))
        d.metric("Duplicate Rows", int(clean_df.duplicated().sum()))

        st.subheader("Missing Value Handling")
        missing_cols = clean_df.columns[clean_df.isna().any()].tolist()
        if missing_cols:
            strategy = st.selectbox("Choose missing-value strategy", [
                "Drop rows with missing values",
                "Fill numerical with median and categorical with mode"
            ])
            if st.button("Apply Missing Value Handling"):
                if strategy == "Drop rows with missing values":
                    clean_df = clean_df.dropna()
                else:
                    for col in clean_df.columns:
                        if clean_df[col].isna().any():
                            if pd.api.types.is_numeric_dtype(clean_df[col]):
                                clean_df[col] = clean_df[col].fillna(clean_df[col].median())
                            else:
                                mode = clean_df[col].mode(dropna=True)
                                if not mode.empty:
                                    clean_df[col] = clean_df[col].fillna(mode.iloc[0])
                st.session_state.cleaned_dataset = clean_df
                invalidate_after_cleaning()
                st.success("Missing values handled.")
                st.rerun()
        else:
            st.success("No missing values found!")

        st.subheader("Duplicate Rows")
        if clean_df.duplicated().any():
            if st.button("Remove Duplicate Rows"):
                st.session_state.cleaned_dataset = clean_df.drop_duplicates().reset_index(drop=True)
                invalidate_after_cleaning()
                st.success("Duplicate rows removed.")
                st.rerun()
        else:
            st.success("No duplicate rows found!")
        st.subheader("Columns")
        columns_to_drop = st.multiselect("Select unwanted columns to remove", clean_df.columns)
        if st.button("Remove Selected Columns"):
            if columns_to_drop:
                if len(columns_to_drop) >= len(clean_df.columns):
                    st.error("At least one column must remain.")
                else:
                    st.session_state.cleaned_dataset = clean_df.drop(columns=columns_to_drop)
                    invalidate_after_cleaning()
                    st.success("Selected columns removed.")
                    st.rerun()
        st.subheader("Cleaned Dataset Preview")
        st.dataframe(st.session_state.cleaned_dataset, use_container_width=True)

# ------------------------- PREPROCESSING -------------------------
elif page == "Preprocessing":
    st.title("⚙️ Data Preprocessing")
    if df_current is None:
        st.warning("Please upload a dataset first.")
    else:
        st.info("Preprocessing is applied inside the model pipeline after the train-test split. This prevents data leakage.")
        st.write("Numerical columns are median-imputed and standardized. Categorical columns are mode-imputed and one-hot encoded.")
        st.write(f"Rows: {len(df_current)} | Columns: {df_current.shape[1]}")
        st.success("Preprocessing configuration is ready. Choose your target in Train-Test Split.")

# ------------------------- TRAIN-TEST SPLIT -------------------------
elif page == "Train-Test Split":
    st.title("✂️ Train-Test Split")
    if df_current is None:
        st.warning("Please upload a dataset first.")
    else:
        target = st.selectbox("Select target column", df_current.columns)
        task = st.radio("Problem type", ["Classification", "Regression"], horizontal=True)
        test_size = st.slider("Test data percentage", 10, 40, 20, 5)
        random_state = st.number_input("Random state", min_value=0, max_value=99999, value=42)
        if st.button("Create Train-Test Split", type="primary"):
            try:
                work = df_current.dropna(subset=[target]).copy()
                X = work.drop(columns=[target])
                y = work[target]
                if X.empty or X.shape[1] == 0:
                    raise ValueError("No feature columns remain after selecting the target.")
                if y.nunique() < 2:
                    raise ValueError("The target column must contain at least two distinct values.")
                stratify = None
                if task == "Classification":
                    if y.value_counts().min() >= 2:
                        stratify = y
                    else:
                        st.warning("Some target classes have fewer than 2 rows. Using a non-stratified split.")
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size / 100,
                    random_state=int(random_state), stratify=stratify
                )
                st.session_state.split_data = {
                    "X_train": X_train, "X_test": X_test,
                    "y_train": y_train, "y_test": y_test,
                    "target": target, "task": task
                }
                st.session_state.trained_models = {}
                st.session_state.model_results = {}
                st.session_state.optimized_model = None
                st.session_state.best_model = None
                st.success("Train-test split completed successfully.")
            except Exception as exc:
                st.error(f"Could not create split: {exc}")

        split = st.session_state.split_data
        if split is not None:
            a, b, c = st.columns(3)
            a.metric("Training Rows", len(split["X_train"]))
            b.metric("Testing Rows", len(split["X_test"]))
            c.metric("Input Features", split["X_train"].shape[1])
            st.write("Training data preview")
            st.dataframe(split["X_train"].head(), use_container_width=True)

# ------------------------- MODEL SELECTION -------------------------
elif page == "Model Selection":
    st.title("🤖 Model Selection")
    split = st.session_state.split_data
    if split is None:
        st.warning("Complete Train-Test Split first.")
    else:
        models = get_models(split["task"])
        st.write("Train and compare several machine-learning algorithms.")
        selected_models = st.multiselect(
            "Choose models to train",
            list(models.keys()),
            default=list(models.keys())[:3]
        )
        if st.button("Train Selected Models", type="primary"):
            if not selected_models:
                st.error("Select at least one model.")
            else:
                trained = {}
                results = {}
                progress = st.progress(0)
                for i, name in enumerate(selected_models):
                    try:
                        pipe = build_pipeline(models[name], split["X_train"])
                        pipe.fit(split["X_train"], split["y_train"])
                        metrics = evaluate_model(
                            pipe, split["X_test"], split["y_test"], split["task"]
                        )
                        trained[name] = pipe
                        results[name] = metrics
                    except Exception as exc:
                        st.warning(f"{name} could not be trained: {exc}")
                    progress.progress((i + 1) / len(selected_models))
                st.session_state.trained_models = trained
                st.session_state.model_results = results
                if results:
                    score_key = "F1 Score" if split["task"] == "Classification" else "R2 Score"
                    reverse = True
                    st.session_state.best_model_name = max(
                        results, key=lambda name: results[name][score_key]
                    )
                    st.session_state.best_model = trained[st.session_state.best_model_name]
                    st.success(f"Best model: {st.session_state.best_model_name}")

        if st.session_state.model_results:
            st.subheader("Model Comparison")
            result_table = pd.DataFrame(st.session_state.model_results).T
            st.dataframe(result_table, use_container_width=True)
            st.bar_chart(result_table)

# ------------------------- MODEL OPTIMIZATION -------------------------
elif page == "Model Optimization":
    st.title("🚀 Model Optimization")
    split = st.session_state.split_data
    trained = st.session_state.trained_models
    if split is None or not trained:
        st.warning("Complete Train-Test Split and Model Selection first.")
    else:
        model_name = st.selectbox("Select model to optimize", list(trained.keys()))
        if st.button("Run GridSearchCV Optimization", type="primary"):
            try:
                base_model = get_models(split["task"])[model_name]
                pipeline = build_pipeline(base_model, split["X_train"])
                if split["task"] == "Classification":
                    min_class = int(split["y_train"].value_counts().min())
                    cv = min(5, min_class)
                    if cv < 2:
                        raise ValueError("Not enough examples per class for cross-validation.")
                    param_grid = {"model__max_depth": [None, 5, 10]}
                    if model_name == "Logistic Regression":
                        param_grid = {"model__C": [0.1, 1, 10]}
                    elif model_name == "Random Forest":
                        param_grid = {
                            "model__n_estimators": [100, 150],
                            "model__max_depth": [None, 10]
                        }
                    elif model_name == "Support Vector Machine":
                        param_grid = {"model__C": [0.1, 1, 10], "model__kernel": ["rbf", "linear"]}
                    scoring = "f1_weighted"
                else:
                    cv = min(5, len(split["X_train"]))
                    if cv < 2:
                        raise ValueError("Not enough rows for cross-validation.")
                    if model_name == "Ridge Regression":
                        param_grid = {"model__alpha": [0.1, 1, 10, 100]}
                    elif model_name == "Random Forest Regressor":
                        param_grid = {
                            "model__n_estimators": [100, 150],
                            "model__max_depth": [None, 10]
                        }
                    elif model_name == "Decision Tree Regressor":
                        param_grid = {"model__max_depth": [None, 5, 10]}
                    else:
                        param_grid = {}
                    scoring = "r2"
                search = GridSearchCV(
                    pipeline, param_grid, cv=cv, scoring=scoring,
                    n_jobs=-1, error_score="raise"
                )
                search.fit(split["X_train"], split["y_train"])
                st.session_state.optimized_model = search.best_estimator_
                st.session_state.optimized_model_name = model_name
                st.success("Optimization completed.")
                st.write("Best parameters:", search.best_params_)
                st.metric("Best cross-validation score", f"{search.best_score_:.4f}")
            except Exception as exc:
                st.error(f"Optimization failed: {exc}")

        if st.session_state.optimized_model is not None:
            st.info(f"Optimized model: {st.session_state.optimized_model_name}")

# ------------------------- RESULTS & DOWNLOAD -------------------------
elif page == "Results & Download":
    st.title("📥 Results & Download")
    split = st.session_state.split_data
    if split is None or not st.session_state.trained_models:
        st.warning("Train at least one model first.")
    else:
        choices = list(st.session_state.trained_models.keys())
        if st.session_state.optimized_model is not None:
            optimized_label = f"{st.session_state.optimized_model_name} (Optimized)"
            choices.append(optimized_label)
        chosen = st.selectbox("Select model to evaluate", choices)
        if chosen.endswith("(Optimized)"):
            model = st.session_state.optimized_model
        else:
            model = st.session_state.trained_models[chosen]

        metrics = evaluate_model(
            model, split["X_test"], split["y_test"], split["task"]
        )
        st.subheader("Model Performance")
        cols = st.columns(len(metrics))
        for col, (label, value) in zip(cols, metrics.items()):
            col.metric(label, f"{value:.4f}")

        predictions = model.predict(split["X_test"])
        pred_df = pd.DataFrame({
            "Actual": split["y_test"].reset_index(drop=True),
            "Predicted": pd.Series(predictions)
        })
        st.session_state.prediction_df = pred_df

        if split["task"] == "Classification":
            st.subheader("Confusion Matrix")
            labels = np.unique(np.concatenate([
                np.asarray(split["y_test"]), np.asarray(predictions)
            ]))
            cm = confusion_matrix(split["y_test"], predictions, labels=labels)
            fig, ax = plt.subplots()
            ax.imshow(cm)
            ax.set_xticks(range(len(labels)))
            ax.set_yticks(range(len(labels)))
            ax.set_xticklabels(labels, rotation=45, ha="right")
            ax.set_yticklabels(labels)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    ax.text(j, i, str(cm[i, j]), ha="center", va="center")
            st.pyplot(fig)
            plt.close(fig)
            st.subheader("Classification Report")
            report = classification_report(
                split["y_test"], predictions, zero_division=0, output_dict=True
            )
            st.dataframe(pd.DataFrame(report).transpose(), use_container_width=True)

            if len(labels) == 2 and hasattr(model, "predict_proba"):
                try:
                    probabilities = model.predict_proba(split["X_test"])[:, 1]
                    positive_label = model.classes_[1]
                    binary_actual = (split["y_test"] == positive_label).astype(int)
                    fpr, tpr, _ = roc_curve(binary_actual, probabilities)
                    st.subheader("ROC Curve")
                    fig, ax = plt.subplots()
                    ax.plot(fpr, tpr, label=f"AUC = {auc(fpr, tpr):.3f}")
                    ax.plot([0, 1], [0, 1], linestyle="--")
                    ax.set_xlabel("False Positive Rate")
                    ax.set_ylabel("True Positive Rate")
                    ax.legend()
                    st.pyplot(fig)
                    plt.close(fig)
                except Exception:
                    st.info("ROC curve could not be generated for this target.")
            elif len(labels) > 2:
                st.info("ROC curve is not displayed for multiclass targets in this version.")
        else:
            st.subheader("Actual vs Predicted")
            st.dataframe(pred_df.head(30), use_container_width=True)
            fig, ax = plt.subplots()
            ax.scatter(split["y_test"], predictions)
            ax.set_xlabel("Actual")
            ax.set_ylabel("Predicted")
            ax.set_title("Actual vs Predicted")
            st.pyplot(fig)
            plt.close(fig)

        st.subheader("Prediction Preview")
        st.dataframe(pred_df.head(20), use_container_width=True)
        csv_bytes = pred_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Predictions CSV",
            data=csv_bytes,
            file_name="ml_autopilot_predictions.csv",
            mime="text/csv"
        )

        model_buffer = io.BytesIO()
        joblib.dump(model, model_buffer)
        st.download_button(
            "Download Trained Model",
            data=model_buffer.getvalue(),
            file_name="ml_autopilot_model.joblib",
            mime="application/octet-stream"
        )

        report_buffer = io.BytesIO()
        report_buffer.write(pd.DataFrame([metrics]).to_csv(index=False).encode("utf-8"))
        st.download_button(
            "Download Metrics CSV",
            data=report_buffer.getvalue(),
            file_name="ml_autopilot_metrics.csv",
            mime="text/csv"
        )

st.sidebar.divider()
if st.session_state.dataset is not None:
    st.sidebar.caption(f"Loaded: {st.session_state.dataset_name}")
else:
    st.sidebar.caption("No dataset uploaded yet.")
