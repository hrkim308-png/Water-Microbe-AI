import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(
    page_title="Water Microbe AI",
    page_icon="🦠",
    layout="centered"
)

st.title("🦠💧 Water Microbe AI")

st.write(
    "정수기에서 분리된 미생물의 특성을 이용하여 "
    "AI가 미생물 위험도를 예측합니다."
)

# 데이터 불러오기
data = pd.read_csv("water_microbe.csv")

X = data[["CFU", "Biofilm", "Gram", "Pathogen"]]
y = data["Risk"]

# Random Forest 모델 학습
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X, y)

st.header("🔬 Sample Information")

cfu = st.number_input(
    "CFU 값을 입력하세요",
    min_value=0,
    value=100
)

biofilm_text = st.selectbox(
    "Biofilm formation",
    ["Negative", "Positive"]
)

gram_text = st.selectbox(
    "Gram stain",
    ["Negative", "Positive"]
)

pathogen_text = st.selectbox(
    "Pathogenic potential",
    ["Low", "High"]
)

# 문자 → 숫자 변환
biofilm = 1 if biofilm_text == "Positive" else 0
gram = 1 if gram_text == "Positive" else 0
pathogen = 1 if pathogen_text == "High" else 0

if st.button("🔍 Predict Microbial Risk"):

    new_sample = pd.DataFrame({
        "CFU": [cfu],
        "Biofilm": [biofilm],
        "Gram": [gram],
        "Pathogen": [pathogen]
    })

    prediction = model.predict(new_sample)[0]
    probabilities = model.predict_proba(new_sample)[0]

    st.header("AI Prediction")

    if prediction == "High":
        st.error("🔴 HIGH RISK")
    elif prediction == "Medium":
        st.warning("🟠 MEDIUM RISK")
    else:
        st.success("🟢 LOW RISK")

    st.subheader("Prediction Probability")

    probability_df = pd.DataFrame({
        "Risk": model.classes_,
        "Probability": probabilities
    })

    st.bar_chart(
        probability_df.set_index("Risk")
    )

    for risk, probability in zip(
        model.classes_,
        probabilities
    ):
        st.write(
            f"{risk}: {probability * 100:.1f}%"
        )