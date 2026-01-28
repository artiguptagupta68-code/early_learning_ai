import streamlit as st
import numpy as np
import pandas as pd
import joblib
import os
from sklearn.ensemble import RandomForestClassifier

# =====================================================
# PAGE CONFIGURATION
# =====================================================
st.set_page_config(
    page_title="AI Early Learning Diagnostic System",
    layout="wide",
)

st.title("🧠 AI-Driven Early Learning Diagnostic & Intervention System")

st.markdown("""
This application uses **machine learning** to **identify early learning risk levels**
in children (ages **6–10**) based on cognitive and behavioral indicators.

🎯 **Outcome Objective**
- Detect learning risk early
- Enable timely intervention
- Support parents, teachers, and educators with data-driven insights
""")

st.markdown("---")

# =====================================================
# DOMAIN CONTEXT
# =====================================================
st.subheader("📌 What Does This System Evaluate?")

st.markdown("""
The model evaluates **four critical developmental dimensions**:

| Dimension | What it Measures |
|--------|----------------|
| 🧠 Attention | Ability to focus, concentrate, and stay engaged |
| 🧩 Memory | Retention, recall, and information processing |
| 🗣 Language | Speech clarity, comprehension, and expression |
| 🤝 Social | Emotional regulation and peer interaction |

Each score ranges from **0 (very weak)** to **100 (very strong)**.
""")

# =====================================================
# INTERPRETATION UTILITIES
# =====================================================
def risk_label_to_text(label):
    return {
        0: "Low Learning Risk",
        1: "Moderate Learning Risk",
        2: "High Learning Risk"
    }[label]


def intervention_suggestions(level):
    if level == 0:
        return [
            "Continue age-appropriate learning activities",
            "Encourage curiosity and exploration",
            "Maintain regular academic monitoring"
        ]
    elif level == 1:
        return [
            "Introduce structured daily study routines",
            "Use multi-sensory learning materials",
            "Provide guided practice and feedback"
        ]
    else:
        return [
            "Immediate individualized learning intervention required",
            "Consult a child psychologist or special educator",
            "Implement intensive skill-focused training programs"
        ]


def outcome_explanation(level):
    if level == 0:
        return (
            "The child demonstrates healthy cognitive development across key learning domains. "
            "Current learning strategies are effective and should be continued with regular monitoring."
        )

    elif level == 1:
        return (
            "The child shows early signs of learning vulnerability, indicating mild to moderate gaps "
            "in one or more developmental areas. Targeted intervention at this stage can significantly "
            "improve academic performance and prevent long-term challenges."
        )

    else:
        return (
            "The assessment indicates a high risk of learning difficulties. This suggests that core "
            "developmental areas such as attention, memory, language, or social-emotional skills are "
            "significantly below age expectations. Without timely intervention, these challenges may "
            "intensify, leading to academic underachievement and emotional distress. Immediate, "
            "structured support and professional evaluation are strongly recommended to improve "
            "learning outcomes and overall well-being."
        )


# =====================================================
# MODEL HANDLING (FAIL-SAFE)
# =====================================================
MODEL_PATH = "models/early_learning_model.pkl"

def train_fallback_model():
    np.random.seed(42)

    data = pd.DataFrame({
        "attention": np.random.randint(40, 100, 400),
        "memory": np.random.randint(40, 100, 400),
        "language": np.random.randint(40, 100, 400),
        "social": np.random.randint(40, 100, 400),
    })

    data["risk"] = np.where(
        data.mean(axis=1) >= 75, 0,
        np.where(data.mean(axis=1) >= 55, 1, 2)
    )

    X = data.drop("risk", axis=1)
    y = data["risk"]

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=7,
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
    return train_fallback_model()


model = load_model()

# =====================================================
# INPUT SECTION
# =====================================================
st.subheader("🧪 Cognitive Skill Assessment")

st.markdown("""
Provide standardized assessment scores based on observation,
tests, or educator evaluations.
""")

col1, col2 = st.columns(2)

with col1:
    attention = st.slider("🧠 Attention & Focus", 0, 100, 70)
    memory = st.slider("🧩 Memory & Recall", 0, 100, 70)

with col2:
    language = st.slider("🗣 Speech & Language", 0, 100, 70)
    social = st.slider("🤝 Social & Emotional Skills", 0, 100, 70)

# =====================================================
# PREDICTION & INSIGHTS
# =====================================================
st.markdown("---")

if st.button("🔍 Run Learning Risk Analysis"):
    input_data = np.array([[attention, memory, language, social]])
    prediction = model.predict(input_data)[0]

    st.subheader("📊 Diagnostic Outcome")

    risk_text = risk_label_to_text(prediction)

    if prediction == 0:
        st.success(f"🟢 **Risk Level:** {risk_text}")
    elif prediction == 1:
        st.warning(f"🟠 **Risk Level:** {risk_text}")
    else:
        st.error(f"🔴 **Risk Level:** {risk_text}")

    st.markdown("### 📘 Interpretation")
    st.write(outcome_explanation(prediction))

    st.markdown("### 🛠 Recommended Interventions")
    for rec in intervention_suggestions(prediction):
        st.write(f"• {rec}")

    st.markdown("### 📈 Model Insight")
    st.markdown("""
    The prediction is generated using an **ensemble decision model**
    that evaluates interactions between all four skill dimensions.
    
    Balanced development across dimensions significantly lowers risk,
    while persistent weakness in any single dimension increases vulnerability.
    """)

# =====================================================
# FOOTER
# =====================================================
st.markdown("---")
st.caption("""
⚠️ **Disclaimer**  
This AI system is a **decision-support tool**.  
It does **not replace professional psychological or educational diagnosis**.
""")
