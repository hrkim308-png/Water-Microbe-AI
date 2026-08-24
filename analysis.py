import pandas as pd

# 1. 데이터 불러오기
data = pd.read_csv("water_microbe.csv")

# 2. 데이터 확인
print("=== Water Microbe Dataset ===")
print(data)

# 3. 데이터 크기 확인
print("\n=== Data Shape ===")
print(data.shape)

# 4. 각 위험도별 샘플 개수 확인
print("\n=== Risk Distribution ===")
print(data["Risk"].value_counts())

# 5. Biofilm 양성/음성 개수 확인
print("\n=== Biofilm Distribution ===")
print(data["Biofilm"].value_counts())

# 6. CFU 기본 통계 확인
print("\n=== CFU Statistics ===")
print(data["CFU"].describe())

# ==========================================
# 데이터 시각화
# ==========================================

import matplotlib.pyplot as plt

# 위험도별 CFU 분포
data.boxplot(column="CFU", by="Risk")

plt.title("CFU Distribution by Microbial Risk")
plt.suptitle("")
plt.xlabel("Microbial Risk")
plt.ylabel("CFU")

plt.savefig("cfu_risk.png")
plt.close()

# Biofilm 분포
biofilm_counts = data["Biofilm"].value_counts().sort_index()

biofilm_counts.plot(kind="bar")

plt.title("Biofilm Formation")
plt.xlabel("Biofilm (0 = Negative, 1 = Positive)")
plt.ylabel("Number of Samples")

plt.savefig("biofilm_distribution.png")
plt.close()

print("\n그래프 생성 완료!")
print("- cfu_risk.png")
print("- biofilm_distribution.png")

# ==========================================
# AI 기반 미생물 위험도 예측
# Random Forest
# ==========================================

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

print("\n==============================")
print("AI Microbial Risk Prediction")
print("==============================")

# AI 입력 변수
X = data[["CFU", "Biofilm", "Gram", "Pathogen"]]

# AI가 예측할 결과
y = data["Risk"]

# 데이터를 학습용과 테스트용으로 분리
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# Random Forest 모델 생성
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# AI 학습
model.fit(X_train, y_train)

# 테스트 데이터 예측
y_pred = model.predict(X_test)

# 정확도 계산
accuracy = accuracy_score(y_test, y_pred)

print("\nAI Prediction Accuracy")
print(f"{accuracy * 100:.1f}%")

# 실제 결과와 AI 예측 비교
results = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred
})

print("\nActual vs Predicted")
print(results)

# Confusion Matrix
print("\nConfusion Matrix")
print(confusion_matrix(y_test, y_pred))
# ==========================================
# Feature Importance 분석
# ==========================================

print("\n==============================")
print("Feature Importance")
print("==============================")

# 변수 이름
features = X.columns

# Random Forest에서 변수 중요도 가져오기
importances = model.feature_importances_

# 표로 정리
importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": importances
})

# 중요도가 높은 순서대로 정렬
importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print(importance_df)

# 그래프 생성
plt.figure(figsize=(8, 5))

plt.bar(
    importance_df["Feature"],
    importance_df["Importance"]
)

plt.title("Feature Importance for Microbial Risk Prediction")
plt.xlabel("Microbial Features")
plt.ylabel("Importance")

plt.tight_layout()

# 그래프 저장
plt.savefig("feature_importance.png")
plt.close()

print("\nFeature importance graph created!")
print("- feature_importance.png")

# ==========================================
# 새로운 정수기 검체 위험도 예측
# ==========================================

print("\n==============================")
print("New Sample Risk Prediction")
print("==============================")

# 새로운 검체 예시
new_sample = pd.DataFrame({
    "CFU": [140],
    "Biofilm": [1],
    "Gram": [0],
    "Pathogen": [1]
})

# 위험도 예측
new_prediction = model.predict(new_sample)

# 각 위험도별 예측 확률
new_probability = model.predict_proba(new_sample)

print("\nNew sample information")
print(new_sample)

print("\nPredicted Risk:")
print(new_prediction[0])

print("\nPrediction Probability")

for risk, probability in zip(model.classes_, new_probability[0]):