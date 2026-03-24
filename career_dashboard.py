import streamlit as st
import joblib
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
import plotly.graph_objects as go
import xgboost as xgb
from io import BytesIO

# ===== PAGE CONFIG =====
st.set_page_config(
    page_title="Career Path Dashboard",
    page_icon="📊",
    layout="wide"
)

# ===== LOAD MODELS =====
@st.cache_resource
def load_all_models():
    career_mapping = joblib.load("career_mapping.pkl")
    scaler = joblib.load("scaler.pkl")
    xgb_model = joblib.load("xgb_model.pkl")
    nn_model = load_model("nn_model.keras")
    return career_mapping, scaler, xgb_model, nn_model

career_mapping, scaler, xgb_model, nn_model = load_all_models()

# ===== TOP HEADER =====
st.markdown("""
    <div style="
        text-align: center; 
        padding: 25px 0; 
        background: linear-gradient(90deg, #0078ff, #4da8ff);
        border-radius: 15px;
        margin-bottom: 30px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    ">
        <h1 style="color: white; font-weight: 800; font-size: 2.2em; margin-bottom: 5px;">
            🎓 Career Path Recommendation Dashboard
        </h1>
        <p style="color: #eaf4ff; font-size: 1.1em; margin-top: 0;">
            AI-Powered Insights to Discover Your Ideal Career Path
        </p>
    </div>
""", unsafe_allow_html=True)

# ===== BLUE THEME + STYLING =====
st.markdown("""
    <style>
        /* Smooth animated blue gradient background */
        body {
            background: linear-gradient(120deg, #0a0f2a 0%, #0e3a6f 40%, #1473e6 100%);
            background-size: 300% 300%;
            animation: GradientBG 18s ease infinite;
            color: #f0f6ff !important;
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        }
        @keyframes GradientBG {
            0%{background-position:0% 50%}
            50%{background-position:100% 50%}
            100%{background-position:0% 50%}
        }

        /* Glassmorphic card style */
        .glass-card {
            background: rgba(255,255,255,0.08);
            backdrop-filter: blur(12px);
            border-radius: 16px;
            padding: 22px;
            margin-bottom: 25px;
            box-shadow: 0 8px 30px rgba(0,0,0,0.3);
            color: #f0f6ff !important;
        }
        .glass-card h1, .glass-card h2, .glass-card h3, .glass-card p {
            color: #f0f6ff !important;
        }

        /* Tabs */
        /* Tabs - black text with light hover */
.stTabs [data-baseweb="tab-list"] {
    gap: 14px;
}
.stTabs [data-baseweb="tab"] {
    background-color: rgba(255,255,255,0.7);
    color: #000000 !important;
    border-radius: 10px 10px 0 0;
    padding: 8px 18px;
    font-weight: 600;
    transition: all 0.3s ease;
    border: 1px solid rgba(0,0,0,0.1);
}
.stTabs [data-baseweb="tab"]:hover {
    background-color: rgba(255,255,255,0.9);
    color: #000000 !important;
}
.stTabs [data-baseweb="tab"][aria-selected="true"] {
    background-color: #ffffff;
    color: #000000 !important;
    border-bottom: 3px solid #0078ff;
    box-shadow: 0 -2px 8px rgba(0,0,0,0.1);
}


        /* DataFrame text color fix */
        .stDataFrame, .stDataFrame div, .stDataFrame table, .stDataFrame td, .stDataFrame th {
            color: #f5f9ff !important;
            background: rgba(255,255,255,0.04) !important;
        }
        .stDataFrame thead th {
            background: rgba(255,255,255,0.12) !important;
            color: #ffffff !important;
            font-weight: 600;
        }

        /* Charts and text improvements */
        .stPlotlyChart {
            color: #f0f6ff !important;
        }
        .plotly .modebar-btn {
            color: #ffffff !important;
        }

        /* Divider and accent fixes */
        .stDivider, hr {
            border-color: rgba(255,255,255,0.15);
        }
        .stProgress > div > div {
            background: linear-gradient(90deg,#66b2ff,#1e90ff);
        }

        /* Sidebar readable text */
        section[data-testid="stSidebar"] {
            background: rgba(20, 30, 50, 0.8);
            color: #f0f6ff !important;
        }
        section[data-testid="stSidebar"] * {
            color: #f0f6ff !important;
        }
    </style>
""", unsafe_allow_html=True)


# ===== NAVIGATION TABS =====
tabs = st.tabs(["Home", "About", "Predict Career", "Dataset Insights"])

# ===== HOME TAB =====
with tabs[0]:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.title("Unlock Your Future: Discover Your Ideal Career")
    st.subheader("Leverage AI to find careers that match your unique strengths.")
    st.markdown("<p>Use the Predict tab to input your Multiple Intelligence scores or upload a batch file.</p>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

# ===== ABOUT TAB =====
with tabs[1]:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.header("About the Project")
    st.markdown("""
        This app predicts potential career paths using a hybrid of **XGBoost** and a **Keras neural network**,
        taking Multiple Intelligence (MI) scores as input.
    """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

# ===== PREDICT TAB =====
with tabs[2]:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.header("Predict Your Career Path")
    st.markdown("Enter your Multiple Intelligence scores (1-10) or upload a batch file (CSV/XLSX).", unsafe_allow_html=True)

    # Single-entry sliders
    col1, col2 = st.columns(2)
    with col1:
        linguistic = st.slider("Linguistic", 1, 10, 5)
        musical = st.slider("Musical", 1, 10, 5)
        bodily = st.slider("Bodily", 1, 10, 5)
        logical = st.slider("Logical-Mathematical", 1, 10, 5)
    with col2:
        spatial = st.slider("Spatial-Visual", 1, 10, 5)
        interpersonal = st.slider("Interpersonal", 1, 10, 5)
        intrapersonal = st.slider("Intrapersonal", 1, 10, 5)
        naturalist = st.slider("Naturalist", 1, 10, 5)

    if st.button("Get My Top 3 Career Predictions"):
        user_input = {
            "linguistic": linguistic, "musical": musical, "bodily": bodily, "logical": logical,
            "spatial": spatial, "interpersonal": interpersonal, "intrapersonal": intrapersonal, "naturalist": naturalist
        }
        input_df = pd.DataFrame([user_input])

        # Ensure all 16 features expected by the model are present, fill missing with 0
        all_features = [
            "linguistic", "musical", "bodily", "logical",
            "spatial", "interpersonal", "intrapersonal", "naturalist",
            "feature9", "feature10", "feature11", "feature12",
            "feature13", "feature14", "feature15", "feature16"
        ]
        for f in all_features:
            if f not in input_df.columns:
                input_df[f] = 0
        input_df = input_df[all_features]

        scaled_input = scaler.transform(input_df)
        xgb_pred = xgb_model.predict_proba(scaled_input)
        nn_pred = nn_model.predict(scaled_input)
        hybrid_output = (xgb_pred + nn_pred) / 2

        top3_indices = np.argsort(hybrid_output[0])[::-1][:3]

        st.markdown("---")
        st.subheader("Top 3 Recommendations")
        for i, idx in enumerate(top3_indices, start=1):
            career = career_mapping[idx]
            prob = hybrid_output[0][idx]
            st.markdown(f"**{i}. {career}** — {prob:.2%}")
            fig = go.Figure(go.Bar(
                x=[prob], y=[career], orientation='h',
                marker=dict(color=f"rgba({80 + i*30}, {140 + i*20}, {240 - i*30}, 0.9)"),
                text=[f"{prob:.2%}"], textposition="auto",
                hovertemplate='<b>%{y}</b>: %{x:.2%}<extra></extra>'
            ))
            fig.update_layout(
                xaxis=dict(range=[0,1], showgrid=False, showticklabels=False),
                yaxis=dict(showticklabels=False),
                margin=dict(l=0, r=0, t=0, b=0),
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)'
            )
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.markdown("### Batch Prediction (Upload Excel/CSV)")
    uploaded_file = st.file_uploader("Upload your dataset", type=["xlsx", "csv"])
    if uploaded_file:
        # read file
        if uploaded_file.name.lower().endswith(".csv"):
            batch_df = pd.read_csv(uploaded_file)
        else:
            batch_df = pd.read_excel(uploaded_file)

        # normalize column names: lower, strip spaces, replace spaces with underscore
        cols_map = {c.strip().lower().replace(" ", "_"): c for c in batch_df.columns}
        required_norm = ["linguistic","musical","bodily","logical","spatial","interpersonal","intrapersonal","naturalist"]
        missing = [c for c in required_norm if c not in cols_map]
        if missing:
            st.error(f"Your file is missing required columns (case-insensitive). Missing: {', '.join(missing)}")
        else:
            # build batch_input using original column names from dataset
            selected_cols = [cols_map[c] for c in required_norm]
            # ensure filler features exist
            for f in [f"feature{i}" for i in range(9,17)]:
                if f not in batch_df.columns:
                    batch_df[f] = 0
            batch_input = batch_df[selected_cols + [f"feature{i}" for i in range(9,17)]]
            # rename batch_input columns to expected model feature names (normalize to match all_features)
            batch_input.columns = required_norm + [f"feature{i}" for i in range(9,17)]

            scaled_batch = scaler.transform(batch_input)
            xgb_pred = xgb_model.predict_proba(scaled_batch)
            nn_pred = nn_model.predict(scaled_batch)
            hybrid_pred = (xgb_pred + nn_pred) / 2

            top3_careers_list = []
            top3_probs_list = []

            st.success("Batch prediction completed!")

            for idx_row, probs in enumerate(hybrid_pred):
                top3_idx = np.argsort(probs)[::-1][:3]
                top3_careers = [career_mapping[i] for i in top3_idx]
                top3_probs = [probs[i] for i in top3_idx]

                top3_careers_list.append(", ".join(top3_careers))
                top3_probs_list.append(", ".join([f"{p:.2%}" for p in top3_probs]))

                st.markdown(f"#### Row {idx_row+1}")
                # display original inputs for this row (use selected original column names)
                display_row = batch_df.iloc[idx_row][selected_cols].rename(index=dict(zip(selected_cols, required_norm)))
                st.dataframe(pd.DataFrame([display_row]), use_container_width=True)

                fig = go.Figure(go.Bar(
                    x=top3_probs,
                    y=top3_careers,
                    orientation='h',
                    marker=dict(
                        color=['rgba(108,172,228,0.9)', 'rgba(80,150,200,0.85)', 'rgba(60,120,160,0.8)'],
                        line=dict(color='rgba(0,0,0,0.06)', width=1)
                    ),
                    text=[f"{p:.2%}" for p in top3_probs],
                    textposition="auto",
                    hovertemplate='<b>%{y}</b>: %{x:.2%}<extra></extra>'
                ))
                fig.update_layout(
                    xaxis=dict(range=[0,1], showgrid=False, showline=False, showticklabels=True),
                    yaxis=dict(showgrid=False, showline=False, autorange='reversed'),
                    height=260, margin=dict(l=0, r=0, t=10, b=10),
                    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)'
                )
                st.plotly_chart(fig, use_container_width=True)
                st.markdown("---")

            batch_df["Top 3 Careers"] = top3_careers_list
            batch_df["Probabilities"] = top3_probs_list

            towrite = BytesIO()
            batch_df.to_excel(towrite, index=False, engine='openpyxl')
            towrite.seek(0)
            st.download_button(
                label="Download All Predictions as Excel",
                data=towrite,
                file_name="career_predictions_batch.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )

    st.markdown("</div>", unsafe_allow_html=True)

# ===== DATASET INSIGHTS TAB =====
with tabs[3]:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.header("Dataset Insights")
    st.markdown("Explore training data distributions (if dataset file is present).", unsafe_allow_html=True)

    # Load dataset for display (ensure "Dataset Project 404.xlsx" is available)
    try:
        dataset = pd.read_excel("Dataset Project 404.xlsx")
        st.subheader("Raw Dataset Preview")
        st.dataframe(dataset.head(), use_container_width=True)

        st.markdown("### Career Distribution in the Dataset")
        if "Job profession" in dataset.columns:
            career_counts = dataset["Job profession"].value_counts().reset_index()
            career_counts.columns = ["Career", "Count"]
            fig = go.Figure(go.Bar(
                x=career_counts["Career"], y=career_counts["Count"],
                marker_color="#6cace4",
                hovertemplate='<b>%{x}</b>: %{y}<extra></extra>'
            ))
            fig.update_layout(
                xaxis_title="Career", yaxis_title="Count", xaxis_tickangle=-45,
                plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                height=420
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("Column 'Job profession' not found in dataset; skipping career distribution chart.")

        st.markdown("---")
        st.subheader("Multiple Intelligence Score Distributions")

        # normalize dataset column names map
        norm_map = {c.strip().lower().replace(" ", "_"): c for c in dataset.columns}
        mi_cols_norm = ["linguistic", "musical", "bodily", "logical", "spatial", "interpersonal", "intrapersonal", "naturalist"]

        present_cols = [norm_map[c] for c in mi_cols_norm if c in norm_map]
        missing_cols = [c for c in mi_cols_norm if c not in norm_map]

        if missing_cols:
            st.info(f"The following MI columns are missing from the dataset and will be skipped: {', '.join(missing_cols)}")

        if present_cols:
            # show histograms in two-column grid
            cols_per_row = 2
            cols = st.columns(cols_per_row)
            for i, orig_col in enumerate(present_cols):
                with cols[i % cols_per_row]:
                    mi_label = orig_col.replace("_", " ").title()
                    hist_fig = go.Figure(go.Histogram(x=dataset[orig_col].dropna(), marker_color="#4682b4"))
                    hist_fig.update_layout(
                        title=f'Distribution of {mi_label}',
                        xaxis_title="Score", yaxis_title="Frequency",
                        plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                        height=300, margin=dict(l=30, r=10, t=40, b=30)
                    )
                    st.plotly_chart(hist_fig, use_container_width=True)
        else:
            st.warning("No MI columns found in dataset to plot.")

    except FileNotFoundError:
        st.error("Dataset file 'Dataset Project 404.xlsx' not found. Please ensure it's in the same directory.")
    except Exception as e:
        st.error(f"Error loading dataset: {e}")

    st.markdown("</div>", unsafe_allow_html=True)
