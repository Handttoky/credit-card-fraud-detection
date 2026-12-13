"""2023 coursework baseline, with a portable CSV argument."""

import argparse
from pathlib import Path

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score
)

# 1. CSV 파일 로드
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("csv", type=Path, help="Path to creditcard_2023.csv")
args = parser.parse_args()
df = pd.read_csv(args.csv)

# 2. 불필요한 열 'id' 제거
df = df.drop(columns=['id'], errors='ignore')

# 3. X, y 분리 (Class 열이 타겟)
X = df.drop(columns=['Class'])
y = df['Class']

# 4. 학습/테스트 분할 (80:20, 층화 추출)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 5. StandardScaler로 정규화
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# 6. 랜덤 포레스트 모델 정의 (기본 하이퍼파라미터)
rf_model = RandomForestClassifier(random_state=42)

# 7. 모델 학습
rf_model.fit(X_train_scaled, y_train)

# 8. 예측
y_pred = rf_model.predict(X_test_scaled)
y_pred_proba = rf_model.predict_proba(X_test_scaled)[:, 1]

# 9. 평가 지표 계산
accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall    = recall_score(y_test, y_pred)
f1        = f1_score(y_test, y_pred)
auc       = roc_auc_score(y_test, y_pred_proba)

# 10. 출력
print("\n[테스트 세트 성능]")
print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")
print(f"AUC      : {auc:.4f}")
