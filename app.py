# app.py
import streamlit as st
import numpy as np
import pandas as pd
import joblib
import pickle
import tensorflow as tf
import xgboost as xgb
import matplotlib.pyplot as plt

# ===============================
# Load models and assets
# ===============================
@st.cache_resource
def load_models():
    nn_model = tf.keras.models.load_model("nn_model.keras")
    xgb_model = joblib.load("xgb_model.pkl")
    scaler = joblib.load("scaler.pkl")
    with open("career_mapping.pkl", "rb") as f:
        career_mapping = pickle.load(f)
    return nn_model, xgb_model, scaler, career_mapping

nn_model, xgb_model, scaler, career_mapping = load_models()

career_mapping = dict(sorted(career_mapping.items()))

# ===============================
# Sidebar Navigation
# ===============================
st.sidebar.title("🎓 Career Path Dashboard")
page = st.sidebar.radio(
    "Navigate to:",
    ["🏠 Home", "🤖 Predict", "📊 Dataset Insights", "ℹ️ About"]
)

# ===============================
# HOME TAB
# ===============================
if page == "🏠 Home":
    st.title("🎯 Career Path Prediction System")
    st.markdown("""
    Welcome to the **AI Career Path Prediction Dashboard**!  
    This system uses a hybrid deep learning model (Neural Network + XGBoost) trained on cognitive,
    personality, and skill-based data to recommend the **Top 3 career paths** tailored to your profile.

    ---
    ### 🚀 What you can do:
    - Use the **Predict** tab to explore your best-fit career.
    - Learn about the **dataset insights** used to train the model.
    - Visit the **About** tab for details about this project.
    ---
    """)

    st.image(
        "https://cdn.pixabay.com/photo/2020/04/14/15/04/career-5048307_1280.jpg",
        use_container_width=True
    )

# ===============================
# PREDICT TAB
# ===============================
elif page == "🤖 Predict":
    st.title("🧠 Predict Your Ideal Career")

    st.markdown("Adjust the sliders to match your skills and self-assessment (1–20).")

    # Input sliders
    linguistic = st.slider("Linguistic", 1, 20, 10)
    musical = st.slider("Musical", 1, 20, 10)
    bodily = st.slider("Bodily", 1, 20, 10)
    logical = st.slider("Logical–Mathematical", 1, 20, 10)
    spatial = st.slider("Spatial–Visualization", 1, 20, 10)
    interpersonal = st.slider("Interpersonal", 1, 20, 10)
    intrapersonal = st.slider("Intrapersonal", 1, 20, 10)
    naturalist = st.slider("Naturalist", 1, 20, 10)

    input_data = np.array([[linguistic, musical, bodily, logical, spatial,
                            interpersonal, intrapersonal, naturalist]])

    if st.button("🔍 Predict My Career Path"):
        # Scale input
        input_scaled = scaler.transform(input_data)

        # Model predictions
        nn_probs = nn_model.predict(input_scaled)
        xgb_probs = xgb_model.predict_proba(input_scaled)

        # Combine hybrid probabilities
        hybrid_probs = (nn_probs + xgb_probs) / 2
        top_indices = np.argsort(hybrid_probs[0])[::-1][:3]

        top_careers = [(career_mapping.get(idx, f"Career {idx}"), float(hybrid_probs[0][idx])) for idx in top_indices]

        st.subheader("🏆 Top 3 Career Suggestions:")
        for i, (career, prob) in enumerate(top_careers, 1):
            st.write(f"**{i}. {career}** — Probability: {prob:.3f}")

        # Bar Chart
        st.markdown("### 📈 Probability Comparison")
        fig, ax = plt.subplots()
        labels = [c[0] for c in top_careers]
        probs = [c[1] for c in top_careers]
        ax.barh(labels[::-1], probs[::-1])
        ax.set_xlabel("Probability")
        ax.set_title("Top Career Predictions")
        st.pyplot(fig)

        st.success("✅ Prediction completed successfully!")

# ===============================
# DATASET INSIGHTS TAB
# ===============================
elif page == "📊 Dataset Insights":
    st.title("📊 Dataset Insights")
    st.markdown("Explore the dataset used for model training:")

    try:
        df = pd.read_excel("Dataset Project 404.xlsx")
        st.dataframe(df.head(10))

        st.markdown("### Career Distribution")
        fig, ax = plt.subplots()
        df["Job profession"] = df["Job profession"].astype(str).str.strip()
        df["Job profession"].value_counts().head(15).plot(kind="bar", ax=ax)
        ax.set_xlabel("Career")
        ax.set_ylabel("Count")
        ax.set_title("Top 15 Career Frequency")
        st.pyplot(fig)

    except Exception as e:
        st.error(f"Could not load dataset: {e}")

# ===============================
# ABOUT TAB
# ===============================
elif page == "ℹ️ About":
    st.title("ℹ️ About This Project")
    st.markdown("""
    ### Project Overview
    This dashboard is part of an intelligent system that predicts **career paths**
    using a hybrid model combining:
    - 🧩 **Deep Neural Network (TensorFlow/Keras)**
    - 🌲 **XGBoost Classifier**
    - 📊 **StandardScaler** for normalization

    ### Key Features
    - Predicts top 3 career recommendations.
    - Visual probability chart.
    - Interactive multi-tab UI built with **Streamlit**.
    - Data-driven insights from real skill-based datasets.

    ---
    Developed with ❤️ by **[Maryam]**
    """)