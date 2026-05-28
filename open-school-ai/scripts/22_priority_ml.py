"""
Phase 2-5: ML 개방 우선순위 모델
- target: 룰 기반 우선순위 점수 (회귀)
- features: 학교 특성 + 시군구 수요/공급 + 시설/안전
- 모델: XGBoost
- SHAP으로 학교별 개방 사유 추출
"""
import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import xgboost as xgb

BASE = Path(__file__).resolve().parents[1]
PHASE2 = BASE / "outputs" / "phase2"
MODELS = BASE / "models"

print("[1] 데이터 로드")
df = pd.read_csv(PHASE2 / "school_facility_priority.csv", low_memory=False)
print(f"  {len(df):,}건 학교×시설 후보")

# ===== Features =====
cat_cols = ["학교급", "설립구분", "시도교육청", "시설"]
num_cols = ["격차점수", "수요_월간", "공급_현재", "학교_친화성", "안전점검"]

# 원핫
X_cat = pd.get_dummies(df[cat_cols], prefix=cat_cols)
X_num = df[num_cols].fillna(0)
X = pd.concat([X_num, X_cat], axis=1)
y = df["우선순위"]
print(f"  features: {X.shape[1]}")

# ===== 학습 =====
print("\n[2] XGBoost 학습")
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
reg = xgb.XGBRegressor(
    n_estimators=400, max_depth=6, learning_rate=0.05,
    subsample=0.85, colsample_bytree=0.85,
    random_state=42, n_jobs=-1, tree_method="hist",
)
reg.fit(X_tr, y_tr, eval_set=[(X_te, y_te)], verbose=False)
pred = reg.predict(X_te)
print(f"  MAE: {mean_absolute_error(y_te, pred):.4f}")
print(f"  R^2: {r2_score(y_te, pred):.4f}")

# 전체 예측
df["ML_score"] = reg.predict(X)

# ===== Feature importance =====
imp = pd.DataFrame({"feature": X.columns, "importance": reg.feature_importances_}
                   ).sort_values("importance", ascending=False)
print("\n[Top 15 features]")
print(imp.head(15).to_string(index=False))

# ===== SHAP 값 (XGBoost native) =====
print("\n[3] SHAP 사유 추출")
booster = reg.get_booster()
dmat = xgb.DMatrix(X)
contribs = booster.predict(dmat, pred_contribs=True)
shap_vals = contribs[:, :-1]
base_value = float(contribs[0, -1])

# Top 3 양의 기여 feature → 자연어 사유
def humanize(feat, val, shap):
    sign = "↑" if shap > 0 else "↓"
    imp_str = f"({sign}{abs(shap):.2f})"
    if feat == "격차점수":
        return f"지역 수요-공급 격차 {val:.1f} {imp_str}"
    if feat == "수요_월간":
        return f"월 검색 {int(val)}건 {imp_str}"
    if feat == "공급_현재":
        return f"인근 개방 학교 {int(val)}곳뿐 {imp_str}"
    if feat == "학교_친화성":
        return f"기존 시설 개방률 {val:.0%} {imp_str}"
    if feat == "안전점검":
        return f"안전점검 점수 {val:.2f} {imp_str}"
    if feat.startswith("시설_"):
        return f"시설 유형: {feat.replace('시설_','')} {imp_str}" if val > 0 else None
    if feat.startswith("시도교육청_"):
        return f"지역: {feat.replace('시도교육청_','').replace('교육청','')} {imp_str}" if val > 0 else None
    if feat.startswith("학교급_"):
        return f"학교급: {feat.replace('학교급_','')} {imp_str}" if val > 0 else None
    if feat.startswith("설립구분_"):
        return f"{feat.replace('설립구분_','')} 학교 {imp_str}" if val > 0 else None
    return None

reasons_all = []
for i in range(len(X)):
    s = shap_vals[i]
    top = np.argsort(-s)[:5]
    rs = []
    for idx in top:
        if s[idx] <= 0.001: break
        text = humanize(X.columns[idx], X.iloc[i, idx], s[idx])
        if text: rs.append(text)
    reasons_all.append(" · ".join(rs[:4]))

df["ML_reasons"] = reasons_all
df = df.sort_values("ML_score", ascending=False).reset_index(drop=True)
df["순위"] = df.index + 1

# 저장
out_path = PHASE2 / "ml_priority_with_reasons.csv"
df.to_csv(out_path, index=False, encoding="utf-8-sig")
print(f"\n저장: {out_path}")

# 모델 저장
joblib.dump({"model": reg, "feature_cols": list(X.columns), "cat_cols": cat_cols, "num_cols": num_cols},
            MODELS / "model_b_priority.joblib")
print(f"모델: {MODELS / 'model_b_priority.joblib'}")

# Top 20 미리보기
print(f"\n[ML 우선순위 TOP 20]")
print(df.head(20)[["순위","학교명","시군구","시설","수요_월간","공급_현재","ML_score"]].to_string(index=False))
print(f"\n[Top 5 사유]")
for _, r in df.head(5).iterrows():
    print(f"  {r['순위']}. {r['학교명']} · {r['시설']}")
    print(f"     사유: {r['ML_reasons']}")
print(f"\n=== Phase 2-5 완료 ===")
