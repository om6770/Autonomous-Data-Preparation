# 🔬 Leak-Proof ML Pipeline Builder — Multi-Model, Multi-User Edition

A Streamlit application that builds **dynamic, leak-proof scikit-learn preprocessing pipelines** from any uploaded CSV. Features multi-user SQLite authentication, multiple pipeline strategies, multiple feature extraction methods, CSV download options, and optional **HuggingFace LLM-powered data insights** with 5 free models.

---

## ✅ TODO — Setup Checklist

| #  | Task | Where | Status |
|----|------|-------|--------|
| 1  | **Add your HuggingFace API key** | `streamlit_app.py` → `HF_API_KEY = ""` (line ~62) | ⬜ |
| 2  | *(Optional)* Change default admin password | Login as admin → Sidebar → Change Password | ⬜ |
| 3  | *(Optional)* Change default LLM model | `streamlit_app.py` → `FREE_MODELS` dict | ⬜ |
| 4  | Install dependencies | `pip install -r requirements.txt` | ⬜ |
| 5  | Launch the app | `streamlit run streamlit_app.py` | ⬜ |

### Getting a Free HuggingFace API Key
1. Go to [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
2. Click **"New token"** → name it → select **Read** access
3. Copy the token and paste it into `HF_API_KEY` in `streamlit_app.py`

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the app
streamlit run streamlit_app.py
```

**Default login:** `admin` / `admin123`  
New users can self-register via the **Register** tab.

---

## 🏗️ Architecture

### Authentication & Database
- **SQLite** database (`users.db`) stores users with SHA-256 hashed passwords
- Roles: `admin` (full access + user management) and `user`
- Self-registration with password validation
- Password change from sidebar

### Pipeline Strategies (4 options)

| Strategy | Numeric Pipeline | Best For |
|----------|-----------------|----------|
| 🔵 Standard | KNNImputer → StandardScaler | General purpose |
| 🟢 Robust | SimpleImputer(median) → RobustScaler | Outlier-heavy data |
| 🟡 MinMax | SimpleImputer(mean) → MinMaxScaler | Bounded/neural-net data |
| 🟣 Full Power | KNNImputer → PowerTransform → StandardScaler | Skewed distributions |

### Feature Extraction Methods (6 options)
- PCA (95% variance auto)
- PCA (custom components)
- SelectKBest (f_classif)
- SelectKBest (mutual_info)
- TruncatedSVD
- None (keep all)

### Free LLM Models (5 options)
- Mistral 7B Instruct
- Zephyr 7B Beta
- Gemma 2 2B
- Phi-3 Mini 4K
- Qwen 2.5 7B

### CSV Downloads
- **Original CSV** — as uploaded
- **Cleaned CSV** — missing values imputed, structure preserved
- **Transformed CSV** — fully preprocessed numeric matrix

---

## 📁 Project Structure

```
.
├── streamlit_app.py    # Main Streamlit application
├── database.py         # SQLite user management module
├── requirements.txt    # Python dependencies
├── README.md           # This file
└── users.db            # Auto-created SQLite database (gitignore this)
```

---

## ⚠️ Production Notes

- **Change default admin credentials** immediately after first launch
- **Do not commit** `users.db` or your HuggingFace API key to version control
- Consider using `st.secrets` or environment variables for the API key in production
- The `users.db` file is auto-created on first run
