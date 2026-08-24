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
