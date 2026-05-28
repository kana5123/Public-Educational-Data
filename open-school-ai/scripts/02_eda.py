"""
2단계: EDA - 시설개방 현황 분석
- 시도별 / 시설별 / 설립구분별 개방률
- 유휴 시설 (보유했으나 미개방) 추정
- 시각화 저장 (PNG)
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import matplotlib

# 한글 폰트
for fam in ["Malgun Gothic", "AppleGothic", "NanumGothic"]:
    try:
        matplotlib.rcParams["font.family"] = fam
        break
    except: pass
matplotlib.rcParams["axes.unicode_minus"] = False

BASE = Path(r"c:\Users\user\OneDrive\Desktop\공공데이터 활용\open-school-ai")
PROC = BASE / "data" / "processed"
OUT = BASE / "outputs" / "eda"
OUT.mkdir(parents=True, exist_ok=True)

m = pd.read_csv(PROC / "master_schools.csv", low_memory=False)
print(f"총 {len(m):,}개 학교")

# 분석 제외 빼기
m_a = m[~m["분석제외"]].copy()
print(f"분석 대상: {len(m_a):,}개 (제외 {len(m)-len(m_a):,})")

# 시설명
fac_short = ["체육장", "체육관", "강당", "일반교과교실", "특별교실", "시청각실"]

# ========== 1. 전체 시설별 보유/개방 현황 ==========
print("\n" + "=" * 60)
print("[1] 시설별 보유·개방 현황")
print("=" * 60)
rows = []
for fac in fac_short:
    has = m_a[f"{fac}_보유"].sum()
    op = m_a[f"{fac}_개방"].sum()
    op_rate = op / has if has > 0 else 0
    rows.append({"시설": fac, "보유학교": has, "개방학교": op,
                 "보유율": has/len(m_a), "개방률(보유中)": op_rate})
fac_summary = pd.DataFrame(rows)
print(fac_summary.to_string(index=False))
fac_summary.to_csv(OUT / "facility_summary.csv", index=False, encoding="utf-8-sig")

# 시각화
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
x = np.arange(len(fac_short))
w = 0.35
ax[0].bar(x - w/2, fac_summary["보유학교"], w, label="보유", color="#4dabf7")
ax[0].bar(x + w/2, fac_summary["개방학교"], w, label="개방", color="#51cf66")
ax[0].set_xticks(x); ax[0].set_xticklabels(fac_short, rotation=20)
ax[0].set_ylabel("학교 수"); ax[0].set_title("시설별 보유·개방 학교 수")
ax[0].legend(); ax[0].grid(axis="y", alpha=0.3)

ax[1].bar(fac_short, fac_summary["개방률(보유中)"]*100, color="#ff8787")
ax[1].set_xticklabels(fac_short, rotation=20)
ax[1].set_ylabel("개방률 (%)"); ax[1].set_title("시설별 개방률 (시설 보유 학교 중)")
ax[1].grid(axis="y", alpha=0.3)
for i, v in enumerate(fac_summary["개방률(보유中)"]):
    ax[1].text(i, v*100 + 1, f"{v:.1%}", ha="center", fontsize=10, fontweight="bold")
plt.tight_layout()
plt.savefig(OUT / "facility_summary.png", dpi=120, bbox_inches="tight")
plt.close()
print(f"  → {OUT/'facility_summary.png'}")

# ========== 2. 시도별 개방률 ==========
print("\n" + "=" * 60)
print("[2] 시도별 평균 개방률 (보유시설 중 개방 비율)")
print("=" * 60)
sido_rows = []
for sido, grp in m_a.groupby("시도교육청"):
    short = sido.replace("교육청", "").replace("특별시", "").replace("광역시", "").replace("특별자치도", "").replace("특별자치시", "").replace("도", "")[:4]
    avg_open_rate = grp["개방률"].mean()
    n_school = len(grp)
    total_owned = sum(grp[f"{fac}_보유"].sum() for fac in fac_short)
    total_open = sum(grp[f"{fac}_개방"].sum() for fac in fac_short)
    sido_rows.append({
        "시도": short, "학교수": n_school,
        "보유시설_총합": total_owned, "개방시설_총합": total_open,
        "종합개방률": total_open / total_owned if total_owned > 0 else 0,
        "평균개방률": avg_open_rate,
    })
sido_df = pd.DataFrame(sido_rows).sort_values("종합개방률", ascending=False)
print(sido_df.to_string(index=False))
sido_df.to_csv(OUT / "sido_summary.csv", index=False, encoding="utf-8-sig")

# 시각화
fig, ax = plt.subplots(figsize=(13, 6))
colors = ["#51cf66" if r > 0.5 else "#ffd43b" if r > 0.3 else "#ff8787"
          for r in sido_df["종합개방률"]]
bars = ax.bar(sido_df["시도"], sido_df["종합개방률"]*100, color=colors)
ax.set_ylabel("종합 개방률 (%)")
ax.set_title("시도별 학교시설 개방률 (2025년)")
ax.axhline(sido_df["종합개방률"].mean()*100, color="red", linestyle="--", alpha=0.6, label=f"평균 {sido_df['종합개방률'].mean()*100:.1f}%")
ax.legend(); ax.grid(axis="y", alpha=0.3)
for bar, val in zip(bars, sido_df["종합개방률"]):
    ax.text(bar.get_x() + bar.get_width()/2, val*100 + 0.5,
            f"{val:.1%}", ha="center", fontsize=9, fontweight="bold")
plt.tight_layout()
plt.savefig(OUT / "sido_open_rate.png", dpi=120, bbox_inches="tight")
plt.close()
print(f"  → {OUT/'sido_open_rate.png'}")

# ========== 3. 학교급별 + 설립구분별 ==========
print("\n" + "=" * 60)
print("[3] 학교급 × 설립구분 교차 개방률")
print("=" * 60)
cross = m_a.groupby(["학교급", "설립구분"]).agg(
    학교수=("학교명", "count"),
    평균개방률=("개방률", "mean"),
    개방시설총합=("개방시설_수", "sum"),
    보유시설총합=("보유시설_수", "sum"),
).reset_index()
cross["종합개방률"] = cross["개방시설총합"] / cross["보유시설총합"]
print(cross.to_string(index=False))
cross.to_csv(OUT / "cross_grade_estab.csv", index=False, encoding="utf-8-sig")

# 히트맵
pivot = cross.pivot(index="학교급", columns="설립구분", values="종합개방률")
fig, ax = plt.subplots(figsize=(8, 5))
im = ax.imshow(pivot.values, cmap="RdYlGn", vmin=0, vmax=0.7, aspect="auto")
ax.set_xticks(range(len(pivot.columns))); ax.set_xticklabels(pivot.columns)
ax.set_yticks(range(len(pivot.index))); ax.set_yticklabels(pivot.index)
for i in range(pivot.shape[0]):
    for j in range(pivot.shape[1]):
        v = pivot.values[i, j]
        if pd.notna(v):
            ax.text(j, i, f"{v:.1%}", ha="center", va="center",
                    color="white" if v < 0.3 or v > 0.5 else "black", fontweight="bold")
plt.colorbar(im, ax=ax, label="개방률")
ax.set_title("학교급 × 설립구분 종합 개방률")
plt.tight_layout()
plt.savefig(OUT / "cross_heatmap.png", dpi=120, bbox_inches="tight")
plt.close()
print(f"  → {OUT/'cross_heatmap.png'}")

# ========== 4. 유휴 시설 (보유했으나 미개방) 추정 ==========
print("\n" + "=" * 60)
print("[4] 유휴 시설 분석 (보유했으나 미개방)")
print("=" * 60)
idle_rows = []
for fac in fac_short:
    idle = ((m_a[f"{fac}_보유"]) & (~m_a[f"{fac}_개방"])).sum()
    has = m_a[f"{fac}_보유"].sum()
    idle_rows.append({"시설": fac, "보유": has, "유휴(미개방)": idle,
                      "유휴비율": idle/has if has>0 else 0})
idle_df = pd.DataFrame(idle_rows)
print(idle_df.to_string(index=False))
print(f"\n  총 유휴 시설 = {idle_df['유휴(미개방)'].sum():,}개")
print(f"  (= 보유 중인데 외부 개방 안 함 → 개방 잠재 후보)")
idle_df.to_csv(OUT / "idle_facilities.csv", index=False, encoding="utf-8-sig")

# ========== 5. 위치 매칭률 ==========
print("\n" + "=" * 60)
print("[5] 위치 매칭률 (지도 활용 가능 여부)")
print("=" * 60)
m_a["위치있음"] = m_a["lat"].notna()
loc_match = m_a.groupby("시도교육청").agg(
    학교수=("학교명", "count"),
    위치매칭=("위치있음", "sum"),
).reset_index()
loc_match["매칭률"] = loc_match["위치매칭"] / loc_match["학교수"]
loc_match = loc_match.sort_values("매칭률")
print(loc_match.to_string(index=False))

print("\n=== 2단계 완료 ===")
print(f"결과 저장: {OUT}")
