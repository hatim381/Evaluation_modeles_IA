import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# ---------------------------
# Page config
# ---------------------------
st.set_page_config(
    page_title="LLM Benchmark Dashboard",
    page_icon="📊",
    layout="wide",
)


# ---------------------------
# Helpers
# ---------------------------
@st.cache_data(show_spinner=False)
def load_data(path: str) -> pd.DataFrame:
    """Load CSV data into a DataFrame with error handling."""
    try:
        df = pd.read_csv(path)
        return df
    except FileNotFoundError:
        return pd.DataFrame()
    except Exception as e:
        st.error(f"Error loading CSV: {e}")
        return pd.DataFrame()


def sanitize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Sanitize and standardize DataFrame columns for consistency."""
    # Create clean, code-friendly column aliases while preserving original names
    rename_map = {
        "llama3.2_answer": "llama_answer",
        "llama3.2_response_time": "llama_response_time",
        "gemma_response_time": "gemma_response_time",
        "gemma_answer": "gemma_answer",
        "llama3.2_correct": "llama_correct",
        "gemma_correct": "gemma_correct",
        "correct_answer_label": "correct_label",
        "question_with_choices": "question_choices",
    }
    existing = {k: v for k, v in rename_map.items() if k in df.columns}
    df = df.rename(columns=existing)

    # Standardize difficulty/name capitalizations
    if "difficulty" in df.columns:
        df["difficulty"] = df["difficulty"].astype(str).str.strip().str.title()
    if "category" in df.columns:
        df["category"] = df["category"].astype(str).str.strip().str.title()

    # Coerce correctness to boolean
    for col in ["llama_correct", "gemma_correct"]:
        if col in df.columns:
            if df[col].dtype == bool:
                continue
            if df[col].dtype == object:
                df[col] = (
                    df[col]
                    .astype(str)
                    .str.lower()
                    .map({"true": True, "false": False, "1": True, "0": False})
                )
            df[col] = df[col].astype("boolean")
    # Coerce response times to numeric (seconds or ms assumed numeric)
    for col in ["llama_response_time", "gemma_response_time"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def compute_accuracy(series: pd.Series) -> float:
    """Compute accuracy as a percentage from a Series."""
    if series.dropna().empty:
        return np.nan
    return float(series.mean() * 100.0)


def accuracy_by_group(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Compute accuracy by group (e.g., category or difficulty)."""
    parts = []
    for model, col in [("LLaMA 3.2", "llama_correct"), ("Gemma", "gemma_correct")]:
        if col in df.columns:
            g = (
                df.groupby(group_col, dropna=False)[col]
                .mean()
                .mul(100.0)
                .rename("accuracy")
                .reset_index()
            )
            g["model"] = model
            parts.append(g)
    if parts:
        out = pd.concat(parts, ignore_index=True)
        out[group_col] = out[group_col].fillna("Unknown")
        return out
    return pd.DataFrame(columns=[group_col, "accuracy", "model"])


def average_time_by_model(df: pd.DataFrame) -> pd.DataFrame:
    """Compute average response time by model."""
    rows = []
    if "llama_response_time" in df.columns:
        rows.append(
            {"model": "LLaMA 3.2", "avg_time": df["llama_response_time"].mean()}
        )
    if "gemma_response_time" in df.columns:
        rows.append({"model": "Gemma", "avg_time": df["gemma_response_time"].mean()})
    return pd.DataFrame(rows)


def subset_by_filters(df: pd.DataFrame, category_sel, difficulty_sel) -> pd.DataFrame:
    """Subset DataFrame by selected category and difficulty filters."""
    mask = pd.Series(True, index=df.index)
    if category_sel:
        mask &= df["category"].isin(category_sel)
    if difficulty_sel:
        mask &= df["difficulty"].isin(difficulty_sel)
    return df[mask].copy()


def safe_percent(x):
    """Format percentage values for display."""
    return "—" if pd.isna(x) else f"{x:.1f}%"


def safe_time(x):
    """Format time values for display."""
    return "—" if pd.isna(x) else f"{x:.2f}"


# ---------------------------
# Data
# ---------------------------
DATA_PATH = "data/benchmark_results.csv"
with st.spinner("Chargement des données..."):
    df_raw = load_data(DATA_PATH)
if df_raw.empty:
    st.error(
        "benchmark_results.csv non trouvé ou vide. Veuillez placer le fichier dans le même dossier que app.py."
    )
    st.stop()

df = sanitize_columns(df_raw)

required_cols = [
    "type",
    "difficulty",
    "category",
    "question",
    "correct_answer",
    "incorrect_answers",
    "question_choices",
    "correct_label",
    "llama_answer",
    "llama_response_time",
    "gemma_answer",
    "gemma_response_time",
    "llama_correct",
    "gemma_correct",
]
missing = [c for c in required_cols if c not in df.columns]
if missing:
    st.warning(f"Colonnes manquantes : {', '.join(missing)}")

# ---------------------------
# Sidebar
# ---------------------------
st.sidebar.title("Filtres")
st.sidebar.info(
    "Utilisez ces filtres pour explorer les résultats par catégorie, difficulté ou modèle."
)

# Model filter - used for some visuals and table emphasis
model_options = ["LLaMA 3.2", "Gemma", "Both"]
model_choice = st.sidebar.selectbox(
    "Modèle", options=model_options, index=2, help="Choisissez le modèle à afficher."
)

# Category and Difficulty filters
all_categories = (
    sorted(df["category"].dropna().unique().tolist())
    if "category" in df.columns
    else []
)
all_difficulties = (
    sorted(df["difficulty"].dropna().unique().tolist())
    if "difficulty" in df.columns
    else []
)

category_sel = st.sidebar.multiselect(
    "Catégorie", options=all_categories, default=all_categories
)
difficulty_sel = st.sidebar.multiselect(
    "Difficulté", options=all_difficulties, default=all_difficulties
)

# Apply filters
filtered = subset_by_filters(df, category_sel, difficulty_sel)

# No data warning
if filtered.empty:
    st.warning("Aucune donnée pour les filtres sélectionnés.")
    st.stop()

# Ajout bouton de téléchargement
st.sidebar.markdown("---")
csv = filtered.to_csv(index=False).encode("utf-8")
st.sidebar.download_button(
    label="Télécharger les données filtrées (CSV)",
    data=csv,
    file_name="filtered_benchmark_results.csv",
    mime="text/csv",
)

# ---------------------------
# Header
# ---------------------------
st.title("LLM Benchmark : LLaMA 3.2 vs Gemma")
st.caption(
    "Tableau de bord interactif pour comparer la performance et la rapidité de deux modèles LLM sur différents jeux de questions."
)

# ---------------------------
# KPIs (Global Performance + Speed)
# ---------------------------
col1, col2, col3, col4 = st.columns(4)

llama_acc = (
    compute_accuracy(filtered["llama_correct"])
    if "llama_correct" in filtered.columns
    else np.nan
)
gemma_acc = (
    compute_accuracy(filtered["gemma_correct"])
    if "gemma_correct" in filtered.columns
    else np.nan
)

llama_time = (
    filtered["llama_response_time"].mean()
    if "llama_response_time" in filtered.columns
    else np.nan
)
gemma_time = (
    filtered["gemma_response_time"].mean()
    if "gemma_response_time" in filtered.columns
    else np.nan
)

col1.metric("LLaMA 3.2 · Précision", safe_percent(llama_acc))
col2.metric("Gemma · Précision", safe_percent(gemma_acc))
col3.metric("LLaMA 3.2 · Temps moyen", safe_time(llama_time))
col4.metric("Gemma · Temps moyen", safe_time(gemma_time))

# Palette de couleurs cohérente
COLOR_MAP = {"LLaMA 3.2": "#636EFA", "Gemma": "#EF553B"}

# ---------------------------
# Tabs
# ---------------------------
tab_overview, tab_category, tab_difficulty, tab_time, tab_explorer = st.tabs(
    [
        "Vue d'ensemble",
        "Par catégorie",
        "Par difficulté",
        "Temps de réponse",
        "Explorateur",
    ]
)

# ---------------------------
# Overview
# ---------------------------
with tab_overview:
    # Global accuracy bar (modern style)
    acc_data = pd.DataFrame(
        {
            "model": ["LLaMA 3.2", "Gemma"],
            "accuracy": [llama_acc, gemma_acc],
        }
    ).dropna()

    if not acc_data.empty:
        fig_acc = go.Figure()
        for idx, row in acc_data.iterrows():
            fig_acc.add_trace(
                go.Bar(
                    x=[row["model"]],
                    y=[row["accuracy"]],
                    marker=dict(
                        color=COLOR_MAP.get(row["model"], "#888"),
                        line=dict(width=0),
                    ),
                    width=0.5,
                    name=row["model"],
                    text=f"{row['accuracy']:.1f}%",
                    textposition="outside",
                    hovertemplate=f"{row['model']}<br>Précision: {row['accuracy']:.1f}%<extra></extra>",
                )
            )
        fig_acc.update_layout(
            title="Précision globale (%)",
            yaxis=dict(range=[0, 100], title="Précision (%)", gridcolor="#eee"),
            xaxis=dict(title=""),
            bargap=0.4,
            plot_bgcolor="#fafbfc",
            showlegend=False,
        )
        st.plotly_chart(fig_acc, use_container_width=True)

    # Global speed bar (modern style)
    time_df = average_time_by_model(filtered)
    if not time_df.empty:
        fig_time = go.Figure()
        for idx, row in time_df.iterrows():
            fig_time.add_trace(
                go.Bar(
                    x=[row["model"]],
                    y=[row["avg_time"]],
                    marker=dict(
                        color=COLOR_MAP.get(row["model"], "#888"),
                        line=dict(width=0),
                    ),
                    width=0.5,
                    name=row["model"],
                    text=f"{row['avg_time']:.2f}",
                    textposition="outside",
                    hovertemplate=f"{row['model']}<br>Temps moyen: {row['avg_time']:.2f}s<extra></extra>",
                )
            )
        fig_time.update_layout(
            title="Temps de réponse moyen",
            yaxis=dict(title="Temps (s)", gridcolor="#eee"),
            xaxis=dict(title=""),
            bargap=0.4,
            plot_bgcolor="#fafbfc",
            showlegend=False,
        )
        st.plotly_chart(fig_time, use_container_width=True)

# ---------------------------
# By Category
# ---------------------------
with tab_category:
    if "category" in filtered.columns:
        cat_acc = accuracy_by_group(filtered, "category")
        if not cat_acc.empty:
            if model_choice != "Both":
                cat_acc = cat_acc[cat_acc["model"] == model_choice]
            fig_cat = go.Figure()
            for model in cat_acc["model"].unique():
                sub = cat_acc[cat_acc["model"] == model]
                fig_cat.add_trace(
                    go.Bar(
                        x=sub["category"],
                        y=sub["accuracy"],
                        name=model,
                        marker=dict(
                            color=COLOR_MAP.get(model, "#888"),
                            line=dict(width=0),
                        ),
                        text=[f"{v:.1f}%" for v in sub["accuracy"]],
                        textposition="outside",
                        hovertemplate="%{x}<br>Précision: %{y:.1f}%<extra></extra>",
                    )
                )
            fig_cat.update_layout(
                barmode="group",
                title="Précision par catégorie",
                yaxis=dict(range=[0, 100], title="Précision (%)", gridcolor="#eee"),
                xaxis=dict(title="Catégorie", tickangle=-30),
                plot_bgcolor="#fafbfc",
            )
            st.plotly_chart(fig_cat, use_container_width=True)
        else:
            st.info("Précision par catégorie indisponible.")
    else:
        st.info("Colonne catégorie absente.")

# ---------------------------
# By Difficulty
# ---------------------------
with tab_difficulty:
    if "difficulty" in filtered.columns:
        diff_acc = accuracy_by_group(filtered, "difficulty")
        if not diff_acc.empty:
            if model_choice != "Both":
                diff_acc = diff_acc[diff_acc["model"] == model_choice]
            fig_diff = go.Figure()
            for model in diff_acc["model"].unique():
                sub = diff_acc[diff_acc["model"] == model]
                fig_diff.add_trace(
                    go.Bar(
                        x=sub["difficulty"],
                        y=sub["accuracy"],
                        name=model,
                        marker=dict(
                            color=COLOR_MAP.get(model, "#888"),
                            line=dict(width=0),
                        ),
                        text=[f"{v:.1f}%" for v in sub["accuracy"]],
                        textposition="outside",
                        hovertemplate="%{x}<br>Précision: %{y:.1f}%<extra></extra>",
                    )
                )
            fig_diff.update_layout(
                barmode="group",
                title="Précision par difficulté",
                yaxis=dict(range=[0, 100], title="Précision (%)", gridcolor="#eee"),
                xaxis=dict(title="Difficulté"),
                plot_bgcolor="#fafbfc",
            )
            st.plotly_chart(fig_diff, use_container_width=True)
        else:
            st.info("Précision par difficulté indisponible.")
    else:
        st.info("Colonne difficulté absente.")

# ---------------------------
# Response Time
# ---------------------------
with tab_time:
    # Average response time by model (modern style)
    time_df = average_time_by_model(filtered)
    if not time_df.empty:
        if model_choice != "Both":
            time_df = time_df[time_df["model"] == model_choice]
        fig_time2 = go.Figure()
        for idx, row in time_df.iterrows():
            fig_time2.add_trace(
                go.Bar(
                    x=[row["model"]],
                    y=[row["avg_time"]],
                    marker=dict(
                        color=COLOR_MAP.get(row["model"], "#888"),
                        line=dict(width=0),
                    ),
                    width=0.5,
                    name=row["model"],
                    text=f"{row['avg_time']:.2f}",
                    textposition="outside",
                    hovertemplate=f"{row['model']}<br>Temps moyen: {row['avg_time']:.2f}s<extra></extra>",
                )
            )
        fig_time2.update_layout(
            title="Temps de réponse moyen (plus bas = mieux)",
            yaxis=dict(title="Temps (s)", gridcolor="#eee"),
            xaxis=dict(title="Modèle"),
            bargap=0.4,
            plot_bgcolor="#fafbfc",
            showlegend=False,
        )
        st.plotly_chart(fig_time2, use_container_width=True)

    # Box plot of response time distribution (modern style)
    long_time = []
    if "llama_response_time" in filtered.columns:
        long_time.append(
            pd.DataFrame(
                {"model": "LLaMA 3.2", "response_time": filtered["llama_response_time"]}
            )
        )
    if "gemma_response_time" in filtered.columns:
        long_time.append(
            pd.DataFrame(
                {"model": "Gemma", "response_time": filtered["gemma_response_time"]}
            )
        )
    if long_time:
        long_time = pd.concat(long_time, ignore_index=True)
        long_time = long_time.dropna(subset=["response_time"])
        if not long_time.empty:
            if model_choice != "Both":
                long_time = long_time[long_time["model"] == model_choice]
            fig_box = px.box(
                long_time,
                x="model",
                y="response_time",
                points="suspectedoutliers",
                title="Distribution des temps de réponse",
                labels={"response_time": "Temps (s)", "model": "Modèle"},
                color="model",
                color_discrete_map=COLOR_MAP,
                template="plotly_white",
            )
            fig_box.update_traces(marker=dict(opacity=0.7))
            fig_box.update_layout(plot_bgcolor="#fafbfc")
            st.plotly_chart(fig_box, use_container_width=True)

# ---------------------------
# Question Explorer
# ---------------------------
with tab_explorer:
    # Build a table view with correctness per selected model
    if model_choice == "LLaMA 3.2":
        correct_col = "llama_correct"
        answer_col = "llama_answer"
        time_col = "llama_response_time"
    elif model_choice == "Gemma":
        correct_col = "gemma_correct"
        answer_col = "gemma_answer"
        time_col = "gemma_response_time"
    else:
        # default to both, show two correctness columns side by side
        correct_col = None

    cols = ["category", "difficulty", "question", "correct_answer"]
    if "question_choices" in filtered.columns:
        cols.insert(2, "question_choices")

    if model_choice == "Both":
        extra = []
        for c in [
            "llama_answer",
            "gemma_answer",
            "llama_correct",
            "gemma_correct",
            "llama_response_time",
            "gemma_response_time",
        ]:
            if c in filtered.columns:
                extra.append(c)
        show_cols = [c for c in cols + extra if c in filtered.columns]
    else:
        extras = [answer_col, time_col, correct_col]
        show_cols = [c for c in cols + extras if c in filtered.columns]

    table = filtered[show_cols].copy()
    if "llama_correct" in table.columns:
        table["llama_correct"] = table["llama_correct"].map(
            {True: "✅", False: "❌", pd.NA: "—"}
        )
    if "gemma_correct" in table.columns:
        table["gemma_correct"] = table["gemma_correct"].map(
            {True: "✅", False: "❌", pd.NA: "—"}
        )
    if correct_col in table.columns:
        table[correct_col] = table[correct_col].map(
            {True: "✅", False: "❌", pd.NA: "—"}
        )

    st.dataframe(table, use_container_width=True, height=450)

    # Optional: highlight hardest categories (lowest accuracy) under current filters
    hard_cat = accuracy_by_group(filtered, "category")
    if not hard_cat.empty:
        hard_cat = hard_cat.sort_values("accuracy").head(10)
        fig_hard = px.bar(
            hard_cat,
            x="category",
            y="accuracy",
            color="model",
            title="Catégories les plus difficiles (Top 10)",
            labels={"accuracy": "Précision (%)", "category": "Catégorie"},
            color_discrete_map=COLOR_MAP,
        )
        fig_hard.update_layout(xaxis_tickangle=-30, yaxis=dict(range=[0, 100]))
        st.plotly_chart(fig_hard, use_container_width=True, key="hard_cat_bar")

# ---------------------------
# Footer Note
# ---------------------------
st.caption(
    "Tableau de bord interactif pour évaluer la performance des LLM par catégorie, difficulté et temps de réponse."
)
