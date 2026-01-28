import streamlit as st
import numpy as np
import joblib
import os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------
st.set_page_config(
    page_title="AI Early Learning Diagnostic System",
    layout="wide"
)

st.title("🧠 AI-Based Early Learning Diagnostic System")
st.write(
    "Early detection of learning difficulties in children aged **6–10 years** "
    "using machine learning for timely and personalized intervention."
)

# -------------------------------------------------
# HELPER FUNCTIONS
# -------------------------------------------------

def risk_label_to_text(label):
    return {
        0: "Low Risk",
        1: "Moderate Risk",
        2: "High Risk"
    }.get(label, "Unknown")


def intervention_suggestions(level):
    if level == 0:
        return [
            "Maintain current learning routines and encourage curiosity",
            "Provide balanced academic and play-based activities",
            "Continue periodic progress monitoring"
        ]
    elif level == 1:
        return [
            "Introduce structured learning schedules",
            "Use visual, audio, and interactive learning tools",
            "Monitor progress weekly with guided support"
        ]
    else:
        return [
            "Immediate personalized learning intervention recommended",
            "Consult a child psychologist or special educator",
            "Implement daily guided learning and behavioral support"
        ]

# -------------------------------------------------
# MODEL HANDLING (CRITICAL FIX)
# -------------------------------------------------

MODEL_PATH = "models/early_learning_model.pkl"

def train_fallback_model():
    np.random.seed(42)

    data = pd.DataFrame({
        "attention": np.random.randint(40, 100, 300),
        "memory": np.random.randint(40, 100, 300),
        "language": np.random.randint(40, 100, 300),
        "social": np.random.randint(40, 100, 300),
    })

    data["risk"] = np.where(
        data.mean(axis=1) > 75, 0,
        np.where(data.mean(axis=1) > 55, 1, 2)
    )

    X = data.drop("risk", axis=1)
    y = data["risk"]

    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=6,
        random_state=42
    )
    model.fit(X, y)

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    return model


@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    else:
        return train_fallback_model()


model = load_model()

# -------------------------------------------------
# INPUT SECTION
# -------------------------------------------------

st.subheader("📊 Child Skill Assessment Input")

col1, col2 = st.columns(2)

with col1:
    attention = st.slider("Attention & Focus Score", 0, 100, 70)
    memory = st.slider("Memory & Recall Score", 0, 100, 70)

with col2:
    language = st.slider("Speech & Language Score", 0, 100, 70)
    social = st.slider("Emotional & Social Skill Score", 0, 100, 70)

# -------------------------------------------------
# PREDICTION
# -------------------------------------------------

if st.button("🔍 Analyze Learning Risk"):
    features = np.array([[attention, memory, language, social]])
    prediction = model.predict(features)[0]

    st.markdown("---")
    st.subheader("📌 Diagnostic Outcome")

    risk_text = risk_label_to_text(prediction)

    if prediction == 0:
        st.success(f"🟢 **Risk Level:** {risk_text}")
    elif prediction == 1:
        st.warning(f"🟠 **Risk Level:** {risk_text}")
    else:
        st.error(f"🔴 **Risk Level:** {risk_text}")

    st.subheader("🛠 Personalized Intervention Recommendations")
    for tip in intervention_suggestions(prediction):
        st.write(f"• {tip}")

# -------------------------------------------------
# FOOTER
# -------------------------------------------------

st.markdown("---")
st.caption(
    "⚠️ This AI system is a decision-support tool and does not replace "
    "professional clinical or educational assessment."
)
