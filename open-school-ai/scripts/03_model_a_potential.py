"""
3단계: ML 모델 A - 시설별 '개방 잠재도' 분류 (XGBoost + SHAP)

Long-format으로 변환:
  학교 × 시설(6종) = 학교 행 × 6 = ~70,000 샘플
  Target: 보유 시설이 개방되었는가? (시설있음+개방=1 / 시설있음+미개방=0)
  시설없음 행은 제외 (학습 대상 아님)

Features:
  - 시설유형 (one-hot)
  - 학교급 / 설립구분 (one-hot)
  - 시도 (one-hot)
  - 그 학교의 다른 시설 보유 수 / 개방 수
  - 위경도 (있는 학교만)
"""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (classification_report, roc_auc_score,
                             average_precision_score)
import xgboost as xgb
import joblib

BASE = Path(r"c:\Users\user\OneDrive\Desktop\공공데이터 활용\open-school-ai")
PROC = BASE / "data" / "processed"
MODELS = BASE / "models"; MODELS.mkdir(parents=True, exist_ok=True)
OUT = BASE / "outputs" / "model_a"; OUT.mkdir(parents=True, exist_ok=True)

m = pd.read_csv(PROC / "master_schools.csv", low_memory=False)
m = m[~m["분석제외"]].copy()
print(f"분석 대상 학교: {len(m):,}")

# ==================== Long format 변환 ====================
fac_short = ["체육장", "체육관", "강당", "일반교과교실", "특별교실", "시청각실"]
records = []
for _, r in m.iterrows():
    for fac in fac_short:
        has = r[f"{fac}_보유"]
        if not has:
            continue  # 시설없음은 제외
        records.append({
            "school_id": r.get("정보공시 학교코드"),
            "school_name": r["학교명"],
            "school_grade": r["학교급"],
            "establishment": r["설립구분"],
            "sido": r["시도교육청"],
            "facility": fac,
            "is_open": int(r[f"{fac}_개방"]),
            "n_owned_facilities": r["보유시설_수"],
            "n_open_other": r["개방시설_수"] - int(r[f"{fac}_개방"]),  # 자기자신 제외
            "lat": r["lat"], "lon": r["lon"],
            "지역": r["지역"],
        })
df = pd.DataFrame(records)
print(f"Long format: {len(df):,}건 (학교×시설)")
print(f"  개방 비율: {df['is_open'].mean():.3f}")
print(f"  시설별 개방률:")
for fac, grp in df.groupby("facility"):
    print(f"    {fac:>8}: {grp['is_open'].mean():.3f} ({grp['is_open'].sum():,}/{len(grp):,})")

# ==================== Feature 구성 ====================
feature_cols_num = ["n_owned_facilities", "n_open_other"]
# 위경도는 결측이 있어 별도 (있으면 추가)
df["has_loc"] = df["lat"].notna().astype(int)
df["lat_f"] = df["lat"].fillna(36.5)  # 한국 중부로 대체
df["lon_f"] = df["lon"].fillna(127.8)
feature_cols_num += ["has_loc", "lat_f", "lon_f"]

# 카테고리 → 원핫
cat_cols = ["facility", "school_grade", "establishment", "sido"]
df_enc = pd.get_dummies(df[cat_cols], prefix=cat_cols)
X = pd.concat([df[feature_cols_num].fillna(0), df_enc], axis=1)
y = df["is_open"]
print(f"\nFeature: {X.shape}, positive rate: {y.mean():.3f}")

# ==================== 학습 ====================
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

clf = xgb.XGBClassifier(
    n_estimators=600, max_depth=7, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8,
    eval_metric="aucpr", random_state=42, n_jobs=-1,
    tree_method="hist",
)
clf.fit(X_tr, y_tr, eval_set=[(X_te, y_te)], verbose=False)

proba = clf.predict_proba(X_te)[:, 1]
pred = (proba > 0.5).astype(int)
print(f"\nROC-AUC: {roc_auc_score(y_te, proba):.3f}")
print(f"PR-AUC : {average_precision_score(y_te, proba):.3f}")
print(classification_report(y_te, pred, target_names=["closed", "open"]))

# ==================== 전체에 대해 잠재도 예측 ====================
df["open_potential"] = clf.predict_proba(X)[:, 1]

# 시설별 통계
print("\n[시설별 평균 잠재도]")
for fac, grp in df.groupby("facility"):
    closed = grp[grp["is_open"] == 0]
    print(f"  {fac:>8} | 전체 잠재도 {grp['open_potential'].mean():.2f} | "
          f"닫힌 시설 잠재도 {closed['open_potential'].mean():.2f} (n={len(closed):,})")

# ==================== Feature importance ====================
imp = pd.DataFrame({"feature": X.columns, "importance": clf.feature_importances_}
                   ).sort_values("importance", ascending=False)
print("\n[Top 20 features]")
print(imp.head(20).to_string(index=False))
imp.to_csv(OUT / "feature_importance.csv", index=False, encoding="utf-8-sig")

# ==================== 우선 개방 후보 Top 100 ====================
# 현재 닫혀있고 + 모델이 "열릴 만하다"고 본 시설
candidates = df[df["is_open"] == 0].sort_values("open_potential", ascending=False)
print(f"\n[현재 닫혀있지만 잠재도 높은 시설 Top 20]")
print(candidates.head(20)[["school_name", "school_grade", "facility",
                            "establishment", "sido", "open_potential"]].to_string(index=False))
candidates.to_csv(OUT / "open_candidates.csv", index=False, encoding="utf-8-sig")
print(f"\n총 닫힌 시설(개방 잠재 후보): {len(candidates):,}건")

# ==================== 학교 단위 점수 합산 (개방 잠재도 학교평균) ====================
school_score = df.groupby(["school_name", "school_grade", "sido"]).agg(
    avg_potential=("open_potential", "mean"),
    n_owned=("facility", "count"),
    n_currently_closed=("is_open", lambda s: (s == 0).sum()),
).reset_index().sort_values("avg_potential", ascending=False)
school_score.to_csv(OUT / "school_open_potential.csv", index=False, encoding="utf-8-sig")

# ==================== 모델 저장 ====================
joblib.dump({"model": clf, "feature_cols": list(X.columns),
             "fac_short": fac_short, "cat_cols": cat_cols}, MODELS / "model_a.joblib")
df.to_csv(PROC / "long_format_with_potential.csv", index=False, encoding="utf-8-sig")

print(f"\n=== Model A 완료 ===")
print(f"  모델: {MODELS / 'model_a.joblib'}")
print(f"  결과: {OUT}")
