"""
Phase 2-3: 전국 사용 로그 시뮬레이션
- 인구·학교수 가중치 기반 시도/시군구 sampling
- 활동 가중치 (농구/공부가 가장 많음)
- 시간대/요일 분산
- 5만건 생성 → data/logs/synthetic_queries.jsonl
"""
import json, random, time
from pathlib import Path
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
PROC = BASE / "data" / "processed"
LOG_DIR = BASE / "data" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
OUT = LOG_DIR / "synthetic_queries.jsonl"

N_LOGS = 50_000
DAYS_BACK = 90  # 최근 90일

random.seed(42)
np.random.seed(42)

# ===== 활동 가중치 (현실적 분포) =====
ACTIVITY_WEIGHTS = {
    "농구": 18, "축구": 14, "배드민턴": 12, "공부": 16, "스터디": 8,
    "운동": 10, "회의": 4, "공연": 3, "탁구": 5, "음악": 3,
    "독서": 4, "영화": 2, "모임": 6, "배구": 4, "실험": 2,
}
ACTIVITY_FACILITY = {
    "농구": ["체육관","체육장"], "축구": ["체육장"], "배구": ["체육관"],
    "배드민턴": ["체육관"], "탁구": ["체육관"], "운동": ["체육관","체육장"],
    "공부": ["일반교과교실","특별교실"], "스터디": ["일반교과교실"],
    "독서": ["일반교과교실"], "회의": ["강당","시청각실"],
    "모임": ["강당","시청각실"], "공연": ["강당","시청각실"],
    "영화": ["시청각실"], "음악": ["특별교실"], "실험": ["특별교실"],
}

# ===== 자연어 템플릿 (의미 보존) =====
QUERY_TEMPLATES = [
    "{act}할 곳 추천해줘",
    "{act}하기 좋은 데",
    "근처에서 {act}하고 싶어",
    "{act}할 수 있는 학교",
    "{loc}에서 {act}",
    "{act} {loc}",
    "{loc} 근처 {act}",
    "방과후에 {act}하려고",
    "주말에 {act}할 데",
    "{act} 가능한 곳 알려줘",
]

# ===== 데이터 로드 =====
print("→ master_schools.csv 로드")
m = pd.read_csv(PROC / "master_schools.csv", low_memory=False)
m = m[~m["분석제외"]].copy()
m = m.dropna(subset=["lat", "lon"])
print(f"  {len(m):,}개 학교")

# 시군구 단위 좌표 + 학교수 (가중치)
m["_sgg"] = m["지역"].fillna("")
sgg_stats = m.groupby("_sgg").agg(
    lat=("lat", "mean"),
    lon=("lon", "mean"),
    n_schools=("학교명", "count"),
).reset_index()
sgg_stats = sgg_stats[sgg_stats["_sgg"] != ""]
print(f"  시군구 단위: {len(sgg_stats):,}개")

# 학교 수 가중치 (인구 프록시)
weights = sgg_stats["n_schools"].values.astype(float)
# 대도시일수록 검색이 비례 이상으로 많음 (지수 1.3)
weights = weights ** 1.3
weights = weights / weights.sum()

acts = list(ACTIVITY_WEIGHTS.keys())
act_w = np.array([ACTIVITY_WEIGHTS[a] for a in acts], dtype=float)
act_w = act_w / act_w.sum()

# 시간 분포 (UTC 기준 일자 + 시간)
now = datetime.now(timezone.utc)

def random_ts():
    days = random.uniform(0, DAYS_BACK)
    # 시간대: 방과후(15~20시 KST), 주말 비율 ↑
    base = now - timedelta(days=days)
    # 한국 시각으로 의미있는 시간대 가중치 (KST = UTC+9)
    hour_kst_weights = [1,1,1,1,1,1, 2,3,4,3, 2,2,3, 3,4, 8,10,12,15,12,8, 4,2,1]  # 24시간
    hour_kst = random.choices(range(24), weights=hour_kst_weights, k=1)[0]
    base = base.replace(hour=(hour_kst - 9) % 24, minute=random.randint(0,59))
    return base.isoformat() + "Z"

print(f"\n→ {N_LOGS:,}건 시뮬레이션 시작")
t0 = time.time()

with open(OUT, "w", encoding="utf-8") as f:
    for i in range(N_LOGS):
        # 위치 sample
        idx = np.random.choice(len(sgg_stats), p=weights)
        row = sgg_stats.iloc[idx]
        sgg_name = row["_sgg"]
        # 약간의 jitter (±500m)
        lat = row["lat"] + np.random.normal(0, 0.005)
        lon = row["lon"] + np.random.normal(0, 0.005)

        # 활동
        act = np.random.choice(acts, p=act_w)
        facs = ACTIVITY_FACILITY[act]

        # 자연어 쿼리
        loc_kw = sgg_name.split()[-1] if " " in sgg_name else ""
        tmpl = random.choice(QUERY_TEMPLATES)
        query = tmpl.format(act=act, loc=loc_kw or "")

        entry = {
            "ts": random_ts(),
            "session_id": f"sim_{i:06d}",
            "client_ip": "synthetic",
            "query": query.strip(),
            "parsed": {
                "activity": act,
                "required_facilities": facs,
                "location_hint": loc_kw if loc_kw else None,
            },
            "search_loc": {
                "lat": float(lat), "lon": float(lon),
                "label": sgg_name, "source": "synthetic",
            },
            "results_count": random.randint(0, 10),
            "top_school_names": [],
            "synthetic": True,
        }
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        if (i+1) % 10_000 == 0:
            print(f"  {i+1:,}/{N_LOGS:,} ({time.time()-t0:.1f}s)")

print(f"\n✅ 완료: {OUT} ({time.time()-t0:.1f}s)")

# 검증 요약
print("\n[활동 분포]")
import collections
acts_count = collections.Counter()
sggs_count = collections.Counter()
with open(OUT, encoding="utf-8") as f:
    for line in f:
        e = json.loads(line)
        acts_count[e["parsed"]["activity"]] += 1
        sggs_count[e["search_loc"]["label"]] += 1
for a, c in acts_count.most_common():
    print(f"  {a:>6}: {c:>6,} ({c/N_LOGS:.1%})")
print(f"\n[시군구 TOP 10]")
for s, c in sggs_count.most_common(10):
    print(f"  {s:>22}: {c:>5,}")
