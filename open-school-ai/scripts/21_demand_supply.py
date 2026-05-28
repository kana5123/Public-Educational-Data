"""
Phase 2-4: 수요-공급 격차 분석
- 수요: 시뮬레이션 로그에서 시군구 × 시설별 검색 횟수
- 공급: 마스터에서 시군구 × 시설별 '유' 학교 수
- 격차 점수 = 수요 / (공급 + 1)
- 학교×시설 단위로 '개방 우선순위' 계산
"""
import json
import collections
from pathlib import Path
import pandas as pd
import numpy as np

BASE = Path(__file__).resolve().parents[1]
PROC = BASE / "data" / "processed"
LOG = BASE / "data" / "logs"
OUT = BASE / "outputs" / "phase2"
OUT.mkdir(parents=True, exist_ok=True)

FAC_SHORT = ["체육장","체육관","강당","일반교과교실","특별교실","시청각실"]

# ===== 1. 로그 → 수요 집계 =====
print("[1] 로그 → 수요 집계")
demand = collections.Counter()  # (sgg, facility) → count
total_logs = 0
for log_file in [LOG / "synthetic_queries.jsonl", LOG / "queries.jsonl"]:
    if not log_file.exists(): continue
    with open(log_file, encoding="utf-8") as f:
        for line in f:
            try:
                e = json.loads(line)
            except: continue
            sgg = (e.get("search_loc", {}) or {}).get("label", "")
            facs = (e.get("parsed", {}) or {}).get("required_facilities") or []
            for fac in facs:
                demand[(sgg, fac)] += 1
            total_logs += 1
print(f"  총 로그 처리: {total_logs:,}")
print(f"  수요 (sgg×facility) 조합: {len(demand):,}")

# ===== 2. 마스터 → 공급 집계 =====
print("\n[2] 마스터 → 공급 집계")
m = pd.read_csv(PROC / "master_schools.csv", low_memory=False)
m = m[~m["분석제외"]].copy()

supply = collections.Counter()
total_supply = collections.Counter()  # 시설 보유 학교 (개방+미개방)
for _, r in m.iterrows():
    sgg = str(r.get("지역", ""))
    for fac in FAC_SHORT:
        if r.get(f"{fac}_보유"):
            total_supply[(sgg, fac)] += 1
            if r.get(f"{fac}_개방"):
                supply[(sgg, fac)] += 1
print(f"  공급 (sgg×facility) 조합: {len(supply):,}")

# ===== 3. 격차 점수 =====
print("\n[3] 시군구×시설별 격차 점수 계산")
all_keys = set(demand.keys()) | set(supply.keys())
rows = []
for sgg, fac in all_keys:
    d = demand.get((sgg, fac), 0)
    s = supply.get((sgg, fac), 0)
    tot = total_supply.get((sgg, fac), 0)
    gap = d / (s + 1)
    rows.append({
        "시군구": sgg, "시설": fac,
        "수요_월간": d, "공급_개방수": s,
        "보유_총수": tot, "미개방_여지": tot - s,
        "격차점수": round(gap, 2),
    })
gap_df = pd.DataFrame(rows).sort_values("격차점수", ascending=False)
gap_df.to_csv(OUT / "gap_by_sgg_facility.csv", index=False, encoding="utf-8-sig")
print(f"  저장: gap_by_sgg_facility.csv ({len(gap_df):,}행)")
print("\n[격차 TOP 20]")
print(gap_df.head(20).to_string(index=False))

# ===== 4. 학교 × 시설 우선순위 점수 =====
print("\n[4] 학교×시설 우선순위 점수 계산")
# 후보: 시설 보유 + 미개방
priority_rows = []
# Series 대신 dict로 (truth value 이슈 회피)
gap_dict = {(r["시군구"], r["시설"]): r.to_dict() for _, r in gap_df.iterrows()}

# 학교 친화성: 다른 시설 개방률 (높을수록 협력적)
m["_owned"] = m[[f"{f}_보유" for f in FAC_SHORT]].sum(axis=1)
m["_opened"] = m[[f"{f}_개방" for f in FAC_SHORT]].sum(axis=1)
m["_affinity"] = m["_opened"] / m["_owned"].clip(lower=1)

# 안전점검 (시뮬: 학교 ID 해시 기반 일정 분포)
np.random.seed(42)
m["_safety_score"] = np.random.beta(8, 2, size=len(m))  # 평균 ~0.8

for _, r in m.iterrows():
    sgg = str(r.get("지역",""))
    for fac in FAC_SHORT:
        if not r.get(f"{fac}_보유"): continue
        if r.get(f"{fac}_개방"): continue  # 이미 개방
        gap_row = gap_dict.get((sgg, fac))
        if gap_row is None: continue
        gap_score = gap_row["격차점수"]
        # 정규화: log 스케일 (격차가 큰 경우 완화)
        gap_norm = np.log1p(gap_score) / np.log1p(gap_df["격차점수"].max() + 1)
        affinity = r["_affinity"]
        safety = r["_safety_score"]
        # 다른 학교 같은 시설 공급 부족 → 가중치
        priority = gap_norm * 0.55 + affinity * 0.25 + safety * 0.20
        priority_rows.append({
            "학교명": r["학교명"],
            "학교급": r["학교급"],
            "설립구분": r["설립구분"],
            "시도교육청": r["시도교육청"],
            "시군구": sgg,
            "시설": fac,
            "lat": r["lat"], "lon": r["lon"],
            "격차점수": gap_score,
            "수요_월간": gap_row["수요_월간"],
            "공급_현재": gap_row["공급_개방수"],
            "학교_친화성": round(affinity, 3),
            "안전점검": round(safety, 3),
            "우선순위": round(priority, 4),
        })

pri_df = pd.DataFrame(priority_rows).sort_values("우선순위", ascending=False)
pri_df.to_csv(OUT / "school_facility_priority.csv", index=False, encoding="utf-8-sig")
print(f"  저장: school_facility_priority.csv ({len(pri_df):,}행)")

print(f"\n[우선순위 TOP 20]")
print(pri_df.head(20)[["학교명","시군구","시설","수요_월간","공급_현재","격차점수","우선순위"]].to_string(index=False))

# 시도별 KPI
print(f"\n[시도별 우선조치 후보 분포]")
sido_summary = pri_df.groupby("시도교육청").agg(
    후보학교=("학교명","nunique"),
    후보시설=("학교명","count"),
    평균격차=("격차점수","mean"),
    평균우선순위=("우선순위","mean"),
).round(2).sort_values("평균우선순위", ascending=False)
print(sido_summary.to_string())
sido_summary.to_csv(OUT / "priority_by_sido.csv", encoding="utf-8-sig")
print(f"\n=== 완료 ===")
