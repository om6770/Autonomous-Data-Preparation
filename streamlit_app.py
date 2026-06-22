"""
Streamlit Leak-Proof ML Pipeline App — Multi-User, Multi-Model Edition
========================================================================
Features:
  • SQLite-backed multi-user login & registration
  • Multiple preprocessing pipeline strategies (Standard / Robust / MinMax / Full)
  • Multiple feature extraction methods (PCA / SelectKBest / TruncatedSVD / None)
  • Cleaned & transformed CSV downloads
  • Multiple free HuggingFace LLM models for data insights
  • Admin user-management panel
"""

import hashlib
import io
import traceback

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    PowerTransformer,
    RobustScaler,
    StandardScaler,
)

# ---------------------------------------------------------------------------
# Optional imports with graceful fallbacks
# ---------------------------------------------------------------------------
try:
    from sklearn.preprocessing import TargetEncoder
    HAS_TARGET_ENCODER = True
except ImportError:
    HAS_TARGET_ENCODER = False

try:
    from huggingface_hub import InferenceClient
    HAS_HF = True
except ImportError:
    HAS_HF = False

try:
    from faker import Faker
    HAS_FAKER = True
except ImportError:
    HAS_FAKER = False

# Local database module
from database import (
    add_user,
    delete_user,
    get_all_users,
    get_user_count,
    init_db,
    update_password,
    update_role,
    verify_user,
)

# ============================================================================
# CONFIGURATION — HUGGING FACE
# ============================================================================
# TODO: Paste your HuggingFace API token below.
# Get a free token at https://huggingface.co/settings/tokens
# ---------------------------------------------------------------------------
HF_API_KEY: str = ""  # <-- YOUR TOKEN HERE

# Free models available on HuggingFace Inference API
FREE_MODELS: dict[str, str] = {
    "Llama 3.3 70B Instruct": "meta-llama/Llama-3.3-70B-Instruct",
    "Llama 3.1 8B Instruct": "meta-llama/Llama-3.1-8B-Instruct",
    "Llama 3.2 3B Instruct": "meta-llama/Llama-3.2-3B-Instruct",
    "Gemma 2 9B IT": "google/gemma-2-9b-it",
    "Gemma 2 27B IT": "google/gemma-2-27b-it",
    "Mistral 7B Instruct v0.3": "mistralai/Mistral-7B-Instruct-v0.3",
    "Qwen 2.5 72B Instruct": "Qwen/Qwen2.5-72B-Instruct",
    "Qwen 2.5 7B Instruct": "Qwen/Qwen2.5-7B-Instruct",
    "Phi-3 Mini 4K": "microsoft/Phi-3-mini-4k-instruct",
}

# ============================================================================
# PAGE CONFIG
# ============================================================================
st.set_page_config(
    page_title="Insight Gen - ML Pipeline Builder",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================================
# CUSTOM CSS — Premium dark glassmorphism theme
# ============================================================================
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ---- Global ---- */
.stApp { font-family: 'Inter', sans-serif; }

/* ---- Hero banner ---- */
.hero-banner {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
    border-radius: 16px;
    padding: 2.2rem 2rem;
    margin-bottom: 1.8rem;
    color: white;
    text-align: center;
    box-shadow: 0 8px 32px rgba(102, 126, 234, 0.35);
    position: relative;
    overflow: hidden;
}
.hero-banner::before {
    content: '';
    position: absolute;
    top: -50%;
    left: -50%;
    width: 200%;
    height: 200%;
    background: radial-gradient(circle, rgba(255,255,255,0.08) 0%, transparent 60%);
    animation: shimmer 8s ease-in-out infinite;
}
@keyframes shimmer {
    0%, 100% { transform: translate(0, 0) rotate(0deg); }
    50% { transform: translate(10%, 10%) rotate(5deg); }
}
.hero-banner h1 {
    font-size: 2rem;
    font-weight: 800;
    margin: 0 0 0.25rem 0;
    letter-spacing: -0.5px;
    position: relative;
}
.hero-banner p {
    opacity: 0.9;
    font-size: 0.95rem;
    margin: 0;
    position: relative;
}

/* ---- Glass cards ---- */
.glass-card {
    background: rgba(255, 255, 255, 0.05);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 14px;
    padding: 1.5rem;
    margin-bottom: 1rem;
    box-shadow: 0 4px 24px rgba(0, 0, 0, 0.1);
    transition: transform 0.3s ease, box-shadow 0.3s ease;
}
.glass-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 36px rgba(102, 126, 234, 0.2);
}

/* ---- Stat pills ---- */
.stat-pill {
    display: inline-block;
    background: linear-gradient(135deg, #667eea, #764ba2);
    color: white;
    padding: 0.3rem 0.9rem;
    border-radius: 20px;
    font-weight: 600;
    font-size: 0.82rem;
    margin: 0.15rem 0.25rem;
}

/* ---- Section titles ---- */
.section-title {
    font-size: 1.1rem;
    font-weight: 600;
    color: #a78bfa;
    margin-bottom: 0.5rem;
    letter-spacing: 0.3px;
}

/* ---- Login container ---- */
.login-container {
    max-width: 460px;
    margin: 6vh auto;
    background: rgba(255, 255, 255, 0.06);
    backdrop-filter: blur(18px);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 22px;
    padding: 2.5rem 2rem;
    box-shadow: 0 16px 56px rgba(0, 0, 0, 0.3);
    text-align: center;
}
.login-container h2 {
    font-weight: 700;
    margin-bottom: 0.2rem;
}

/* ---- Success badge ---- */
.badge-success {
    background: linear-gradient(135deg, #10b981, #059669);
    color: white;
    padding: 0.6rem 1.2rem;
    border-radius: 10px;
    font-weight: 600;
    display: inline-block;
    margin: 0.3rem 0;
}

/* ---- Model card ---- */
.model-card {
    background: linear-gradient(135deg, rgba(102,126,234,0.15), rgba(118,75,162,0.15));
    border: 1px solid rgba(167, 139, 250, 0.3);
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.6rem;
}

/* ---- User table styling ---- */
.user-role-admin {
    background: linear-gradient(135deg, #f59e0b, #d97706);
    color: white;
    padding: 0.2rem 0.6rem;
    border-radius: 8px;
    font-size: 0.75rem;
    font-weight: 600;
}
.user-role-user {
    background: linear-gradient(135deg, #6366f1, #4f46e5);
    color: white;
    padding: 0.2rem 0.6rem;
    border-radius: 8px;
    font-size: 0.75rem;
    font-weight: 600;
}

/* ---- Footer ---- */
.footer-text {
    text-align: center;
    opacity: 0.4;
    font-size: 0.75rem;
    margin-top: 3rem;
    padding-bottom: 1rem;
}
</style>
""",
    unsafe_allow_html=True,
)

# ============================================================================
# INITIALIZE DATABASE
# ============================================================================
init_db()

# ============================================================================
# HELPERS — HuggingFace LLM
# ============================================================================
def _ask_llm(prompt: str, model_id: str) -> str:
    """Send a prompt to a HuggingFace model and return the response."""
    if not HAS_HF:
        return "⚠️ `huggingface-hub` is not installed. Run `pip install huggingface-hub`."
    if not HF_API_KEY:
        return "⚠️ No HuggingFace API key configured. Set `HF_API_KEY` in `streamlit_app.py`."
    try:
        client = InferenceClient(token=HF_API_KEY)
        messages = [{"role": "user", "content": prompt}]
        response = client.chat_completion(
            messages=messages,
            model=model_id,
            max_tokens=512,
            temperature=0.7,
        )
        return response.choices[0].message.content
    except Exception as exc:
        return f"⚠️ LLM call failed: {exc}"


# ============================================================================
# HELPERS — Pipeline builders
# ============================================================================
CARDINALITY_THRESHOLD = 10


def _detect_columns(X: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    """Detect numeric, low-cardinality categorical, and high-cardinality categorical columns."""
    numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    low_card = [c for c in categorical_cols if X[c].nunique() <= CARDINALITY_THRESHOLD]
    high_card = [c for c in categorical_cols if X[c].nunique() > CARDINALITY_THRESHOLD]
    return numeric_cols, low_card, high_card


def _high_card_encoder(cv: int = 5):
    """Return TargetEncoder if available (with safe cv), else OneHotEncoder as fallback."""
    if HAS_TARGET_ENCODER and cv >= 2:
        return TargetEncoder(cv=cv, smooth="auto")
    return OneHotEncoder(handle_unknown="ignore", sparse_output=False)


def _build_standard_pipeline(numeric_cols, low_card, high_card, cv=5):
    """Standard: KNNImputer → StandardScaler for numerics."""
    transformers = []
    if numeric_cols:
        transformers.append((
            "num",
            Pipeline([("imputer", KNNImputer()), ("scaler", StandardScaler())]),
            numeric_cols,
        ))
    if low_card:
        transformers.append((
            "cat_low",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            low_card,
        ))
    if high_card:
        transformers.append((
            "cat_high",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", _high_card_encoder(cv)),
            ]),
            high_card,
        ))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def _build_robust_pipeline(numeric_cols, low_card, high_card, cv=5):
    """Robust: SimpleImputer(median) → RobustScaler for numerics. Better for outliers."""
    transformers = []
    if numeric_cols:
        transformers.append((
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", RobustScaler()),
            ]),
            numeric_cols,
        ))
    if low_card:
        transformers.append((
            "cat_low",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            low_card,
        ))
    if high_card:
        transformers.append((
            "cat_high",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", _high_card_encoder(cv)),
            ]),
            high_card,
        ))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def _build_minmax_pipeline(numeric_cols, low_card, high_card, cv=5):
    """MinMax: SimpleImputer(mean) → MinMaxScaler for numerics. Good for bounded data."""
    transformers = []
    if numeric_cols:
        transformers.append((
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="mean")),
                ("scaler", MinMaxScaler()),
            ]),
            numeric_cols,
        ))
    if low_card:
        transformers.append((
            "cat_low",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            low_card,
        ))
    if high_card:
        transformers.append((
            "cat_high",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
            ]),
            high_card,
        ))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def _build_power_pipeline(numeric_cols, low_card, high_card, cv=5):
    """Full: KNNImputer → PowerTransformer → StandardScaler. Normalizes skewed features."""
    transformers = []
    if numeric_cols:
        transformers.append((
            "num",
            Pipeline([
                ("imputer", KNNImputer()),
                ("power", PowerTransformer(method="yeo-johnson", standardize=False)),
                ("scaler", StandardScaler()),
            ]),
            numeric_cols,
        ))
    if low_card:
        transformers.append((
            "cat_low",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            low_card,
        ))
    if high_card:
        transformers.append((
            "cat_high",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", _high_card_encoder(cv)),
            ]),
            high_card,
        ))
    return ColumnTransformer(transformers=transformers, remainder="drop")


PIPELINE_STRATEGIES = {
    "🔵 Standard (KNN + StandardScaler)": _build_standard_pipeline,
    "🟢 Robust (Median + RobustScaler)": _build_robust_pipeline,
    "🟡 MinMax (Mean + MinMaxScaler)": _build_minmax_pipeline,
    "🟣 Full Power (KNN + PowerTransform + Scaler)": _build_power_pipeline,
}

PIPELINE_DESCRIPTIONS = {
    "🔵 Standard (KNN + StandardScaler)": "Best general-purpose pipeline. KNN imputation preserves local structure; StandardScaler centres and normalises.",
    "🟢 Robust (Median + RobustScaler)": "Resistant to outliers. Uses median imputation and interquartile-range scaling.",
    "🟡 MinMax (Mean + MinMaxScaler)": "Scales features to [0, 1]. Good for algorithms sensitive to feature magnitude (e.g. neural nets).",
    "🟣 Full Power (KNN + PowerTransform + Scaler)": "Applies Yeo-Johnson power transform to reduce skewness before scaling. Most thorough normalisation.",
}


def _build_feature_extractor(method: str, n_components: int | None):
    """Return the chosen feature extraction / dimensionality reduction step."""
    if method == "PCA (95% variance)":
        return ("feature_extract", PCA(n_components=0.95, svd_solver="full"))
    elif method == "PCA (custom components)":
        return ("feature_extract", PCA(n_components=n_components, svd_solver="full"))
    elif method == "SelectKBest (f_classif)":
        k = n_components if n_components else 10
        return ("feature_extract", SelectKBest(score_func=f_classif, k=k))
    elif method == "SelectKBest (mutual_info)":
        k = n_components if n_components else 10
        return ("feature_extract", SelectKBest(score_func=mutual_info_classif, k=k))
    elif method == "TruncatedSVD":
        n = n_components if n_components else 10
        return ("feature_extract", TruncatedSVD(n_components=n))
    else:  # "None"
        return None


def _build_clean_pipeline(X: pd.DataFrame):
    """Build a simple impute-only pipeline for generating a cleaned CSV."""
    numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    transformers = []
    if numeric_cols:
        transformers.append(("num", SimpleImputer(strategy="mean"), numeric_cols))
    if categorical_cols:
        transformers.append(("cat", SimpleImputer(strategy="most_frequent"), categorical_cols))
    return ColumnTransformer(transformers=transformers, remainder="passthrough")


def _safe_cv_for_target(y: pd.Series) -> int:
    """
    Compute the largest safe cv value for TargetEncoder's internal
    stratified k-fold.  Returns min(5, smallest_class_count), clamped
    to at least 2.  Returns 0 when even 2-fold is impossible (class
    with < 2 samples) — the caller should then fall back to
    OneHotEncoder.
    """
    class_counts = y.value_counts()
    min_count = int(class_counts.min()) if len(class_counts) > 0 else 0
    if min_count < 2:
        return 0  # signals "cannot use TargetEncoder at all"
    return min(5, min_count)


def build_final_pipeline(
    df: pd.DataFrame,
    target_col: str,
    strategy_name: str,
    fe_method: str,
    fe_components: int | None,
) -> tuple[Pipeline, pd.DataFrame, pd.Series]:
    """
    Build, return (pipeline, X, y) for the chosen strategy and feature extractor.
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]

    numeric_cols, low_card, high_card = _detect_columns(X)

    if not numeric_cols and not low_card and not high_card:
        raise ValueError("No numeric or categorical feature columns detected.")

    # Compute a safe cv for TargetEncoder based on smallest target class
    safe_cv = _safe_cv_for_target(y)

    builder_fn = PIPELINE_STRATEGIES[strategy_name]
    col_transformer = builder_fn(numeric_cols, low_card, high_card, cv=safe_cv)

    steps = [("preprocessor", col_transformer)]

    fe_step = _build_feature_extractor(fe_method, fe_components)
    if fe_step is not None:
        steps.append(fe_step)

    final_pipeline = Pipeline(steps)
    return final_pipeline, X, y


# ============================================================================
# LOGIN / REGISTER PAGE
# ============================================================================
def _render_auth():
    """Render login and registration forms."""
    st.markdown(
        """
        <div class="login-container">
            <div style="font-size:3.2rem; margin-bottom:0.4rem;">🔬</div>
            <h2>ML Pipeline Builder</h2>
            <p style="opacity:0.65; margin-bottom:0.5rem; font-size:0.9rem;">Multi-Model · Multi-User · Leak-Proof</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _, col, _ = st.columns([1, 1.3, 1])
    with col:
        login_tab, register_tab = st.tabs(["🔑  Sign In", "📝  Register"])

        # ---- Login ----
        with login_tab:
            with st.form("login_form"):
                username = st.text_input("Username", placeholder="admin", key="login_user")
                password = st.text_input("Password", type="password", placeholder="••••••••", key="login_pass")
                submitted = st.form_submit_button("🔓  Sign In", use_container_width=True)
            if submitted:
                if not username or not password:
                    st.warning("Please fill in both fields.")
                else:
                    user = verify_user(username, password)
                    if user:
                        st.session_state["logged_in"] = True
                        st.session_state["username"] = user["username"]
                        st.session_state["role"] = user["role"]
                        st.rerun()
                    else:
                        st.error("Invalid username or password.")

        # ---- Register ----
        with register_tab:
            with st.form("register_form"):
                new_user = st.text_input("Choose a username", placeholder="johndoe", key="reg_user")
                new_pass = st.text_input("Choose a password", type="password", placeholder="min 6 characters", key="reg_pass")
                confirm_pass = st.text_input("Confirm password", type="password", placeholder="re-enter password", key="reg_confirm")
                reg_submitted = st.form_submit_button("📝  Create Account", use_container_width=True)
            if reg_submitted:
                if not new_user or not new_pass:
                    st.warning("Username and password are required.")
                elif len(new_pass) < 6:
                    st.warning("Password must be at least 6 characters.")
                elif new_pass != confirm_pass:
                    st.error("Passwords do not match.")
                else:
                    if add_user(new_user, new_pass):
                        st.success(f"✅ Account **{new_user}** created! You can now sign in.")
                    else:
                        st.error("Username already taken. Choose another.")


# ============================================================================
# SIDEBAR
# ============================================================================
def _render_sidebar():
    """Render sidebar with user info and controls."""
    with st.sidebar:
        role = st.session_state.get("role", "user")
        role_emoji = "👑" if role == "admin" else "👤"
        st.markdown(f"### {role_emoji}  {st.session_state.get('username', 'User')}")
        st.caption(f"Role: **{role.upper()}**")
        st.divider()

        # ---- Change password ----
        with st.expander("🔒  Change Password"):
            with st.form("change_pass_form"):
                new_pw = st.text_input("New password", type="password", key="sidebar_new_pw")
                confirm_pw = st.text_input("Confirm", type="password", key="sidebar_confirm_pw")
                change_btn = st.form_submit_button("Update", use_container_width=True)
            if change_btn:
                if not new_pw or len(new_pw) < 6:
                    st.warning("Min 6 characters.")
                elif new_pw != confirm_pw:
                    st.error("Passwords don't match.")
                else:
                    update_password(st.session_state["username"], new_pw)
                    st.success("Password updated!")

        st.divider()

        # ---- LLM status ----
        if HAS_HF and HF_API_KEY:
            st.success("🤖  LLM Connected")
        elif not HF_API_KEY:
            st.warning("🤖  LLM key not set")
        else:
            st.info("🤖  huggingface-hub missing")

        st.divider()
        st.caption(f"📊  Registered users: **{get_user_count()}**")
        st.caption("v2.0 — Multi-Model Edition")

        st.divider()
        if st.button("🚪  Logout", use_container_width=True, type="primary"):
            for key in ["logged_in", "username", "role", "uploaded_df"]:
                st.session_state.pop(key, None)
            st.rerun()


# ============================================================================
# TAB 1 — DATA UPLOAD & PREVIEW
# ============================================================================
def _tab_data():
    """Upload CSV, preview, stats, and download options."""
    st.markdown('<p class="section-title">📁  Upload Dataset</p>', unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"],
        help="Upload any CSV. Column types will be auto-detected.",
    )

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.session_state["uploaded_df"] = df
        except Exception as exc:
            st.error(f"Failed to read CSV: {exc}")
            return

    df = st.session_state.get("uploaded_df")
    if df is None:
        st.info("⬆️  Upload a CSV file to get started.")
        return

    if df.empty:
        st.warning("The uploaded CSV is empty.")
        return

    # ---- Preview ----
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<p class="section-title">👁️  Data Preview</p>', unsafe_allow_html=True)
        st.dataframe(df.head(10), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown('<p class="section-title">📊  Dataset Statistics</p>', unsafe_allow_html=True)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Rows", f"{df.shape[0]:,}")
        m2.metric("Columns", f"{df.shape[1]:,}")
        m3.metric("Missing", f"{int(df.isnull().sum().sum()):,}")
        m4.metric("Duplicates", f"{int(df.duplicated().sum()):,}")
        st.markdown("</div>", unsafe_allow_html=True)

    # ---- Column types ----
    with st.expander("🔎  Column Types & Missing Values", expanded=False):
        info_df = pd.DataFrame({
            "dtype": df.dtypes.astype(str),
            "missing": df.isnull().sum(),
            "missing_%": (df.isnull().sum() / len(df) * 100).round(1),
            "unique": df.nunique(),
        })
        st.dataframe(info_df, use_container_width=True)

    # ---- Data description ----
    with st.expander("📈  Numeric Summary (describe)", expanded=False):
        st.dataframe(df.describe(), use_container_width=True)

    # ---- Download cleaned CSV ----
    st.divider()
    st.markdown('<p class="section-title">⬇️  Download Options</p>', unsafe_allow_html=True)

    dl_col1, dl_col2 = st.columns(2)

    with dl_col1:
        csv_original = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "📄  Download Original CSV",
            data=csv_original,
            file_name="original_data.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with dl_col2:
        if st.button("🧹  Generate Cleaned CSV (imputed)", use_container_width=True):
            try:
                clean_ct = _build_clean_pipeline(df)
                cleaned_array = clean_ct.fit_transform(df)
                # Reconstruct column order
                num_cols = df.select_dtypes(include=["number"]).columns.tolist()
                cat_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
                other_cols = [c for c in df.columns if c not in num_cols and c not in cat_cols]
                ordered_cols = num_cols + cat_cols + other_cols
                cleaned_df = pd.DataFrame(cleaned_array, columns=ordered_cols)
                st.session_state["cleaned_csv"] = cleaned_df.to_csv(index=False).encode("utf-8")
                st.success("Cleaned CSV ready for download!")
            except Exception as exc:
                st.error(f"Cleaning failed: {exc}")

        if "cleaned_csv" in st.session_state:
            st.download_button(
                "⬇️  Download Cleaned CSV",
                data=st.session_state["cleaned_csv"],
                file_name="cleaned_data.csv",
                mime="text/csv",
                use_container_width=True,
            )


# ============================================================================
# TAB 2 — PIPELINE BUILDER
# ============================================================================
def _tab_pipeline():
    """Build, fit, and download preprocessing pipeline."""
    df = st.session_state.get("uploaded_df")
    if df is None:
        st.info("📁  Please upload a dataset in the **Data Upload** tab first.")
        return

    st.markdown('<p class="section-title">🎯  Configure Pipeline</p>', unsafe_allow_html=True)

    columns = df.columns.tolist()
    default_idx = columns.index("target") if "target" in columns else 0
    target_col = st.selectbox("Select target column", columns, index=default_idx)

    # ---- Column summary pills ----
    X_temp = df.drop(columns=[target_col])
    num_cols, low_card, high_card = _detect_columns(X_temp)

    pills = ""
    if num_cols:
        pills += f'<span class="stat-pill">🔢 {len(num_cols)} Numeric</span>'
    if low_card:
        pills += f'<span class="stat-pill">🏷️ {len(low_card)} Low-Card</span>'
    if high_card:
        pills += f'<span class="stat-pill">🔠 {len(high_card)} High-Card</span>'
    if pills:
        st.markdown(pills, unsafe_allow_html=True)

    st.divider()

    # ---- Pipeline strategy ----
    st.markdown('<p class="section-title">⚙️  Pipeline Strategy</p>', unsafe_allow_html=True)

    strategy = st.selectbox(
        "Preprocessing strategy",
        list(PIPELINE_STRATEGIES.keys()),
        help="Each strategy uses different imputation and scaling methods.",
    )
    st.markdown(
        f'<div class="model-card">ℹ️ {PIPELINE_DESCRIPTIONS[strategy]}</div>',
        unsafe_allow_html=True,
    )

    # ---- Feature extraction ----
    st.markdown('<p class="section-title">🧬  Feature Extraction</p>', unsafe_allow_html=True)

    fe_methods = [
        "PCA (95% variance)",
        "PCA (custom components)",
        "SelectKBest (f_classif)",
        "SelectKBest (mutual_info)",
        "TruncatedSVD",
        "None (keep all features)",
    ]
    fe_method = st.selectbox("Dimensionality reduction / feature selection", fe_methods)

    fe_components = None
    if fe_method in ("PCA (custom components)", "TruncatedSVD"):
        total_features = len(num_cols) + len(low_card) + len(high_card)
        fe_components = st.slider(
            "Number of components",
            min_value=1,
            max_value=max(total_features, 2),
            value=min(10, max(total_features, 1)),
        )
    elif "SelectKBest" in fe_method:
        total_features = len(num_cols) + len(low_card) + len(high_card)
        fe_components = st.slider(
            "Number of top features (k)",
            min_value=1,
            max_value=max(total_features, 2),
            value=min(10, max(total_features, 1)),
        )

    st.divider()

    # ---- Build & fit ----
    if st.button("🚀  Build & Fit Pipeline", use_container_width=True, type="primary"):
        try:
            with st.spinner("Building and fitting pipeline…"):
                final_pipeline, X, y = build_final_pipeline(
                    df, target_col, strategy, fe_method, fe_components
                )
                final_pipeline.fit(X, y)

            st.balloons()
            st.markdown(
                '<div class="badge-success">✅  Pipeline fitted successfully!</div>',
                unsafe_allow_html=True,
            )

            # ---- Pipeline summary ----
            with st.expander("🔧  Pipeline Architecture", expanded=True):
                st.code(str(final_pipeline), language="text")
                transformed = final_pipeline.transform(X)
                st.markdown(f"Input shape: **{X.shape}** → Output shape: **{transformed.shape}**")

            # ---- Save transformed CSV to session ----
            transformed_df = pd.DataFrame(
                transformed,
                columns=[f"feature_{i}" for i in range(transformed.shape[1])],
            )
            st.session_state["transformed_csv"] = transformed_df.to_csv(index=False).encode("utf-8")

            # ---- Serialize ----
            buffer = io.BytesIO()
            joblib.dump(final_pipeline, buffer)
            buffer.seek(0)
            st.session_state["pipeline_bytes"] = buffer.getvalue()

        except Exception:
            st.error("Pipeline fitting failed. Details:")
            st.code(traceback.format_exc(), language="text")

    # ---- Download buttons ----
    if "pipeline_bytes" in st.session_state:
        st.divider()
        st.markdown('<p class="section-title">⬇️  Downloads</p>', unsafe_allow_html=True)
        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "⬇️  Download pipeline.pkl",
                data=st.session_state["pipeline_bytes"],
                file_name="pipeline.pkl",
                mime="application/octet-stream",
                use_container_width=True,
            )
        with d2:
            if "transformed_csv" in st.session_state:
                st.download_button(
                    "📊  Download Transformed CSV",
                    data=st.session_state["transformed_csv"],
                    file_name="transformed_data.csv",
                    mime="text/csv",
                    use_container_width=True,
                )


# ============================================================================
# TAB 3 — AI INSIGHTS (Multiple Free Models)
# ============================================================================
def _tab_ai():
    """LLM-powered data insights using multiple HuggingFace models."""
    df = st.session_state.get("uploaded_df")
    if df is None:
        st.info("📁  Please upload a dataset in the **Data Upload** tab first.")
        return

    if not HAS_HF:
        st.error("Install `huggingface-hub`: `pip install huggingface-hub`")
        return
    if not HF_API_KEY:
        st.warning(
            "⚠️  Set your HuggingFace API key in `streamlit_app.py` → `HF_API_KEY` "
            "to enable LLM insights. Get a free key at https://huggingface.co/settings/tokens"
        )
        return

    st.markdown('<p class="section-title">🤖  Choose a Model</p>', unsafe_allow_html=True)

    model_name = st.selectbox("Select LLM model", list(FREE_MODELS.keys()))
    model_id = FREE_MODELS[model_name]

    st.markdown(
        f'<div class="model-card">🔗 <code>{model_id}</code> — Free Inference API</div>',
        unsafe_allow_html=True,
    )

    # ---- Preset prompts ----
    st.markdown('<p class="section-title">💡  Quick Insights</p>', unsafe_allow_html=True)

    columns_str = ", ".join(df.columns[:25])
    dtypes_str = ", ".join([f"{c}({t})" for c, t in zip(df.columns[:15], df.dtypes[:15])])
    dataset_ctx = (
        f"Dataset: {df.shape[0]} rows, {df.shape[1]} columns. "
        f"Columns: {columns_str}. "
        f"Types: {dtypes_str}. "
        f"Missing cells: {int(df.isnull().sum().sum())}. "
        f"Duplicates: {int(df.duplicated().sum())}."
    )

    preset_prompts = {
        "📊 Data Quality Report": (
            f"You are a data quality analyst. Analyze this dataset and provide a brief "
            f"data quality report covering completeness, consistency, and potential issues:\n\n{dataset_ctx}"
        ),
        "🔧 Preprocessing Suggestions": (
            f"You are an ML engineer. Suggest the best preprocessing steps for this "
            f"dataset. Cover imputation, encoding, scaling, and feature engineering:\n\n{dataset_ctx}"
        ),
        "🧬 Feature Engineering Ideas": (
            f"You are a senior data scientist. Suggest 5 creative feature engineering "
            f"ideas for this dataset that could improve model performance:\n\n{dataset_ctx}"
        ),
        "⚠️ Data Leakage Risks": (
            f"You are an MLOps expert. Identify potential data leakage risks in this "
            f"dataset and suggest how to prevent them in the preprocessing pipeline:\n\n{dataset_ctx}"
        ),
        "📈 Model Recommendations": (
            f"You are an ML consultant. Based on this dataset, recommend the top 3 "
            f"machine learning models to try and explain why:\n\n{dataset_ctx}"
        ),
    }

    selected_preset = st.selectbox("Choose an analysis", list(preset_prompts.keys()))

    if st.button("✨  Run Analysis", use_container_width=True, type="primary"):
        with st.spinner(f"Asking {model_name}…"):
            result = _ask_llm(preset_prompts[selected_preset], model_id)
        st.markdown(f'<div class="glass-card">{result}</div>', unsafe_allow_html=True)

    # ---- Custom prompt ----
    st.divider()
    st.markdown('<p class="section-title">✏️  Custom Prompt</p>', unsafe_allow_html=True)

    custom_q = st.text_area(
        "Ask anything about your dataset",
        placeholder="e.g. What are the most important features for predicting the target?",
        height=100,
    )
    if st.button("🔮  Ask Model", use_container_width=True) and custom_q:
        full_prompt = (
            f"You are a helpful data science assistant. "
            f"Dataset context: {dataset_ctx}\n\n"
            f"User question: {custom_q}"
        )
        with st.spinner(f"Thinking ({model_name})…"):
            result = _ask_llm(full_prompt, model_id)
        st.markdown(f'<div class="glass-card">{result}</div>', unsafe_allow_html=True)


# ============================================================================
# TAB 4 — USER MANAGEMENT (admin only)
# ============================================================================
def _tab_users():
    """Admin panel for managing users."""
    if st.session_state.get("role") != "admin":
        st.warning("🔒  Admin access required.")
        return

    st.markdown('<p class="section-title">👥  Registered Users</p>', unsafe_allow_html=True)

    users = get_all_users()
    if users:
        user_df = pd.DataFrame(users)
        st.dataframe(user_df, use_container_width=True, hide_index=True)
    else:
        st.info("No users found.")

    st.divider()

    # ---- Add user ----
    st.markdown('<p class="section-title">➕  Add New User</p>', unsafe_allow_html=True)
    with st.form("admin_add_user"):
        a_col1, a_col2, a_col3 = st.columns(3)
        with a_col1:
            new_username = st.text_input("Username", key="admin_new_user")
        with a_col2:
            new_password = st.text_input("Password", type="password", key="admin_new_pass")
        with a_col3:
            new_role = st.selectbox("Role", ["user", "admin"], key="admin_new_role")
        add_btn = st.form_submit_button("➕  Add User", use_container_width=True)

    if add_btn:
        if not new_username or not new_password:
            st.warning("Username and password required.")
        elif len(new_password) < 6:
            st.warning("Password must be at least 6 characters.")
        else:
            if add_user(new_username, new_password, new_role):
                st.success(f"✅ User **{new_username}** created!")
                st.rerun()
            else:
                st.error("Username already exists.")

    st.divider()

    # ---- Delete user ----
    st.markdown('<p class="section-title">🗑️  Remove User</p>', unsafe_allow_html=True)
    non_admin_users = [u["username"] for u in users if u["username"] != "admin"]
    if non_admin_users:
        del_user = st.selectbox("Select user to remove", non_admin_users, key="admin_del_user")
        if st.button("🗑️  Delete User", use_container_width=True):
            if delete_user(del_user):
                st.success(f"User **{del_user}** removed.")
                st.rerun()
            else:
                st.error("Failed to delete user.")
    else:
        st.info("No non-admin users to remove.")

    st.divider()

    # ---- Change role ----
    st.markdown('<p class="section-title">🔄  Change User Role</p>', unsafe_allow_html=True)
    all_usernames = [u["username"] for u in users if u["username"] != "admin"]
    if all_usernames:
        role_user = st.selectbox("Select user", all_usernames, key="admin_role_user")
        role_new = st.selectbox("New role", ["user", "admin"], key="admin_role_new")
        if st.button("🔄  Update Role", use_container_width=True):
            update_role(role_user, role_new)
            st.success(f"Role of **{role_user}** updated to **{role_new}**.")
            st.rerun()
    else:
        st.info("No users to modify.")


# ============================================================================
# TAB 5 — FAKE DATASET GENERATOR (Faker)
# ============================================================================

# Pre-defined column type templates with their Faker providers
FAKER_COLUMN_TYPES: dict[str, dict] = {
    "Name (Full)": {"faker_method": "name", "dtype": "categorical"},
    "First Name": {"faker_method": "first_name", "dtype": "categorical"},
    "Last Name": {"faker_method": "last_name", "dtype": "categorical"},
    "Email": {"faker_method": "email", "dtype": "categorical"},
    "Phone": {"faker_method": "phone_number", "dtype": "categorical"},
    "Address": {"faker_method": "address", "dtype": "categorical"},
    "City": {"faker_method": "city", "dtype": "categorical"},
    "Country": {"faker_method": "country", "dtype": "categorical"},
    "Company": {"faker_method": "company", "dtype": "categorical"},
    "Job Title": {"faker_method": "job", "dtype": "categorical"},
    "Date (ISO)": {"faker_method": "date", "dtype": "categorical"},
    "Date-Time": {"faker_method": "date_time", "dtype": "categorical"},
    "Age (18-80)": {"faker_method": "random_int", "kwargs": {"min": 18, "max": 80}, "dtype": "numeric"},
    "Salary (30k-150k)": {"faker_method": "random_int", "kwargs": {"min": 30000, "max": 150000, "step": 1000}, "dtype": "numeric"},
    "Score (0-100)": {"faker_method": "random_int", "kwargs": {"min": 0, "max": 100}, "dtype": "numeric"},
    "Rating (1.0-5.0)": {"faker_method": "pyfloat", "kwargs": {"min_value": 1.0, "max_value": 5.0, "right_digits": 1}, "dtype": "numeric"},
    "Percentage (0-100%)": {"faker_method": "pyfloat", "kwargs": {"min_value": 0, "max_value": 100, "right_digits": 1}, "dtype": "numeric"},
    "Price ($1-$999)": {"faker_method": "pyfloat", "kwargs": {"min_value": 1, "max_value": 999, "right_digits": 2}, "dtype": "numeric"},
    "Boolean (Yes/No)": {"faker_method": "boolean", "dtype": "boolean"},
    "Gender (M/F)": {"faker_method": "random_element", "kwargs": {"elements": ["Male", "Female"]}, "dtype": "categorical"},
    "Department": {"faker_method": "random_element", "kwargs": {"elements": ["Engineering", "Marketing", "Sales", "Support", "HR", "Finance"]}, "dtype": "categorical"},
    "Education Level": {"faker_method": "random_element", "kwargs": {"elements": ["High School", "Bachelors", "Masters", "PhD"]}, "dtype": "categorical"},
    "Status": {"faker_method": "random_element", "kwargs": {"elements": ["Active", "Inactive", "Pending", "Suspended"]}, "dtype": "categorical"},
    "Product Category": {"faker_method": "random_element", "kwargs": {"elements": ["Electronics", "Clothing", "Food", "Books", "Home", "Sports", "Toys"]}, "dtype": "categorical"},
    "Binary Target (0/1)": {"faker_method": "random_element", "kwargs": {"elements": [0, 1]}, "dtype": "target"},
    "Multi-Class Target (A/B/C/D)": {"faker_method": "random_element", "kwargs": {"elements": ["A", "B", "C", "D"]}, "dtype": "target"},
    "UUID": {"faker_method": "uuid4", "dtype": "categorical"},
    "IP Address": {"faker_method": "ipv4", "dtype": "categorical"},
    "URL": {"faker_method": "url", "dtype": "categorical"},
    "Text (Sentence)": {"faker_method": "sentence", "dtype": "categorical"},
    "Text (Paragraph)": {"faker_method": "paragraph", "dtype": "categorical"},
    "Credit Card Number": {"faker_method": "credit_card_number", "dtype": "categorical"},
    "SSN": {"faker_method": "ssn", "dtype": "categorical"},
    "License Plate": {"faker_method": "license_plate", "dtype": "categorical"},
    "Color": {"faker_method": "color_name", "dtype": "categorical"},
}

# Quick-start presets that populate columns automatically
DATASET_PRESETS: dict[str, list[tuple[str, str]]] = {
    "👤 Customer Data": [
        ("name", "Name (Full)"),
        ("email", "Email"),
        ("city", "City"),
        ("age", "Age (18-80)"),
        ("salary", "Salary (30k-150k)"),
        ("department", "Department"),
        ("satisfaction", "Rating (1.0-5.0)"),
        ("churned", "Binary Target (0/1)"),
    ],
    "🛒 E-Commerce Orders": [
        ("customer_name", "Name (Full)"),
        ("email", "Email"),
        ("product_category", "Product Category"),
        ("price", "Price ($1-$999)"),
        ("rating", "Rating (1.0-5.0)"),
        ("city", "City"),
        ("order_date", "Date (ISO)"),
        ("returned", "Binary Target (0/1)"),
    ],
    "👨‍💼 HR / Employee Data": [
        ("name", "Name (Full)"),
        ("department", "Department"),
        ("education", "Education Level"),
        ("age", "Age (18-80)"),
        ("salary", "Salary (30k-150k)"),
        ("performance_score", "Score (0-100)"),
        ("status", "Status"),
        ("promoted", "Binary Target (0/1)"),
    ],
    "🏥 Healthcare Records": [
        ("patient_name", "Name (Full)"),
        ("age", "Age (18-80)"),
        ("gender", "Gender (M/F)"),
        ("city", "City"),
        ("blood_pressure", "Score (0-100)"),
        ("cholesterol", "Score (0-100)"),
        ("bmi", "Rating (1.0-5.0)"),
        ("diagnosis", "Multi-Class Target (A/B/C/D)"),
    ],
    "📱 App Analytics": [
        ("user_id", "UUID"),
        ("country", "Country"),
        ("device_ip", "IP Address"),
        ("session_score", "Score (0-100)"),
        ("time_spent_min", "Age (18-80)"),
        ("pages_viewed", "Score (0-100)"),
        ("subscription", "Status"),
        ("converted", "Binary Target (0/1)"),
    ],
}


def _generate_faker_dataset(
    column_configs: list[tuple[str, str]],
    n_rows: int,
    missing_pct: float,
    seed: int | None,
) -> pd.DataFrame:
    """
    Generate a synthetic dataset using Faker.

    Args:
        column_configs: list of (column_name, column_type_key) tuples
        n_rows: number of rows to generate
        missing_pct: percentage of cells to randomly set to NaN (0-30)
        seed: random seed for reproducibility
    """
    fake = Faker()
    if seed is not None:
        Faker.seed(seed)
        np.random.seed(seed)

    data: dict[str, list] = {}

    for col_name, col_type_key in column_configs:
        type_info = FAKER_COLUMN_TYPES[col_type_key]
        method_name = type_info["faker_method"]
        kwargs = type_info.get("kwargs", {})

        faker_method = getattr(fake, method_name)
        values = [faker_method(**kwargs) for _ in range(n_rows)]
        data[col_name] = values

    df = pd.DataFrame(data)

    # Inject missing values (skip target columns)
    if missing_pct > 0:
        target_cols = [
            col_name
            for col_name, col_type_key in column_configs
            if FAKER_COLUMN_TYPES[col_type_key]["dtype"] == "target"
        ]
        injectable_cols = [c for c in df.columns if c not in target_cols]
        if injectable_cols:
            mask = np.random.random(size=(n_rows, len(injectable_cols))) < (missing_pct / 100)
            for i, col in enumerate(injectable_cols):
                df.loc[mask[:, i], col] = np.nan

    return df


def _tab_generator():
    """Faker-based synthetic dataset generator."""
    if not HAS_FAKER:
        st.error(
            "The `faker` library is not installed. "
            "Run `pip install faker` to enable dataset generation."
        )
        return

    st.markdown('<p class="section-title">🎲  Synthetic Dataset Generator</p>', unsafe_allow_html=True)
    st.markdown(
        '<div class="glass-card">'
        "Generate realistic fake datasets with Faker. Choose a preset or build your own "
        "column structure. The generated data can be used directly in the Pipeline Builder tab."
        "</div>",
        unsafe_allow_html=True,
    )

    # ---- Preset or Custom ----
    mode = st.radio(
        "How would you like to create your dataset?",
        ["📋  Use a Preset", "✏️  Build Custom"],
        horizontal=True,
    )

    column_configs: list[tuple[str, str]] = []

    if mode == "📋  Use a Preset":
        preset_name = st.selectbox("Choose a dataset preset", list(DATASET_PRESETS.keys()))
        column_configs = DATASET_PRESETS[preset_name]

        # Show what columns will be generated
        st.markdown("**Columns in this preset:**")
        preset_df = pd.DataFrame(
            [(name, ctype, FAKER_COLUMN_TYPES[ctype]["dtype"]) for name, ctype in column_configs],
            columns=["Column Name", "Data Type", "Category"],
        )
        st.dataframe(preset_df, use_container_width=True, hide_index=True)

    else:  # Custom
        st.markdown('<p class="section-title">✏️  Define Your Columns</p>', unsafe_allow_html=True)

        # Dynamic column builder
        n_cols = st.slider("Number of columns", min_value=2, max_value=20, value=5)

        for i in range(n_cols):
            c1, c2 = st.columns([1, 1])
            with c1:
                col_name = st.text_input(
                    f"Column {i + 1} name",
                    value=f"column_{i + 1}",
                    key=f"gen_col_name_{i}",
                )
            with c2:
                col_type = st.selectbox(
                    f"Column {i + 1} type",
                    list(FAKER_COLUMN_TYPES.keys()),
                    key=f"gen_col_type_{i}",
                )
            column_configs.append((col_name, col_type))

    st.divider()

    # ---- Generation settings ----
    st.markdown('<p class="section-title">⚙️  Generation Settings</p>', unsafe_allow_html=True)

    s1, s2, s3 = st.columns(3)
    with s1:
        n_rows = st.number_input("Number of rows", min_value=10, max_value=100000, value=100, step=10)
    with s2:
        missing_pct = st.slider("Missing values (%)", min_value=0, max_value=30, value=5)
    with s3:
        seed = st.number_input("Random seed (0 = random)", min_value=0, max_value=99999, value=42)

    st.divider()

    # ---- Generate button ----
    if st.button("🎲  Generate Dataset", use_container_width=True, type="primary"):
        if not column_configs:
            st.warning("Please define at least one column.")
            return

        with st.spinner(f"Generating {n_rows:,} rows…"):
            try:
                generated_df = _generate_faker_dataset(
                    column_configs,
                    n_rows,
                    missing_pct,
                    seed if seed != 0 else None,
                )

                st.session_state["generated_df"] = generated_df
                st.success(f"✅  Generated dataset with **{generated_df.shape[0]:,}** rows × **{generated_df.shape[1]}** columns")
            except Exception:
                st.error("Generation failed:")
                st.code(traceback.format_exc(), language="text")
                return

    # ---- Display & download generated data ----
    generated_df = st.session_state.get("generated_df")
    if generated_df is not None:
        st.markdown('<p class="section-title">👁️  Generated Data Preview</p>', unsafe_allow_html=True)
        st.dataframe(generated_df.head(20), use_container_width=True)

        # Stats
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Rows", f"{generated_df.shape[0]:,}")
        m2.metric("Columns", f"{generated_df.shape[1]}")
        m3.metric("Missing", f"{int(generated_df.isnull().sum().sum()):,}")
        m4.metric("Memory", f"{generated_df.memory_usage(deep=True).sum() / 1024:.1f} KB")

        st.divider()

        # ---- Actions ----
        d1, d2 = st.columns(2)
        with d1:
            csv_data = generated_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️  Download Generated CSV",
                data=csv_data,
                file_name="generated_dataset.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with d2:
            if st.button("📊  Use in Pipeline Builder →", use_container_width=True):
                st.session_state["uploaded_df"] = generated_df
                st.success("✅  Dataset loaded! Switch to the **Pipeline Builder** tab.")


# ============================================================================
# MAIN APP — Tab layout
# ============================================================================
def _render_app():
    """Render the full application with tabs."""
    _render_sidebar()

    # ---- Hero ----
    st.markdown(
        """
        <div class="hero-banner">
            <h1>🔬 ML Pipeline Builder</h1>
            <p>Multi-Model · Multi-User · Leak-Proof Preprocessing · AI Insights</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---- Tabs ----
    role = st.session_state.get("role", "user")
    if role == "admin":
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "📊  Data Upload",
            "🔧  Pipeline Builder",
            "🎲  Dataset Generator",
            "🤖  AI Insights",
            "👥  User Management",
        ])
    else:
        tab1, tab2, tab3, tab4 = st.tabs([
            "📊  Data Upload",
            "🔧  Pipeline Builder",
            "🎲  Dataset Generator",
            "🤖  AI Insights",
        ])
        tab5 = None

    with tab1:
        _tab_data()
    with tab2:
        _tab_pipeline()
    with tab3:
        _tab_generator()
    with tab4:
        _tab_ai()
    if tab5 is not None:
        with tab5:
            _tab_users()

    # ---- Footer ----
    st.markdown(
        '<p class="footer-text">Built with Streamlit · scikit-learn · Faker · HuggingFace 🤗</p>',
        unsafe_allow_html=True,
    )


# ============================================================================
# ENTRY POINT
# ============================================================================
def main():
    if st.session_state.get("logged_in", False):
        _render_app()
    else:
        _render_auth()


if __name__ == "__main__":
    main()
