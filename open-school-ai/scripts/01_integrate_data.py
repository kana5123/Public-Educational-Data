"""
1단계: 데이터 통합
- 시설개방 CSV 6개 합치기 (초/중/고/특/각/그) → 12,342행
- 학교위치 xlsx (32,561행)와 학교명+도로명주소로 fuzzy matching
- 통합 master_schools.csv 생성
"""
import pandas as pd
import numpy as np
import re
from pathlib import Path

BASE = Path(r"c:\Users\user\OneDrive\Desktop\공공데이터 활용\open-school-ai")
RAW = BASE / "data" / "raw"
PROC = BASE / "data" / "processed"
PROC.mkdir(parents=True, exist_ok=True)

# ========== 1. 시설개방 6개 CSV 통합 ==========
print("=" * 60)
print("[1] 시설개방 CSV 6개 통합")
print("=" * 60)
facility_files = sorted(RAW.glob("2025년도_학교시설 개방에 관한 사항*.csv"))
schools = []
for f in facility_files:
    df = pd.read_csv(f, encoding="utf-8-sig")
    # (각)에만 학교과정구분 컬럼 있어서 제거
    if "학교과정구분" in df.columns:
        df = df.drop(columns=["학교과정구분"])
    # 학교급 매핑
    label = re.search(r"\((.+?)\)", f.name).group(1)
    grade_map = {"초": "초등학교", "중": "중학교", "고": "고등학교",
                 "특": "특수학교", "각": "각종학교", "그": "기타학교"}
    df["학교급"] = grade_map.get(label, label)
    schools.append(df)
    print(f"  {f.name}: {len(df):,}행")

facilities = pd.concat(schools, ignore_index=True)
print(f"  → 통합: {len(facilities):,}행")

# 시설 컬럼 표준화 (유/무/시설없음/NaN → 코드화)
fac_cols = ["체육장 개방여부", "체육관 개방여부", "강당 개방여부",
            "일반교과교실 개방여부", "특별교실 개방여부", "시청각실 개방여부"]
for c in fac_cols:
    short = c.replace(" 개방여부", "")
    # 시설보유 여부
    facilities[f"{short}_보유"] = (facilities[c] != "시설없음") & facilities[c].notna()
    # 개방 여부 (시설 있는 경우에만 의미 있음)
    facilities[f"{short}_개방"] = (facilities[c] == "유")

# 시설 합계
facilities["보유시설_수"] = facilities[[f"{c.replace(' 개방여부','')}_보유" for c in fac_cols]].sum(axis=1)
facilities["개방시설_수"] = facilities[[f"{c.replace(' 개방여부','')}_개방" for c in fac_cols]].sum(axis=1)
facilities["개방률"] = np.where(
    facilities["보유시설_수"] > 0,
    facilities["개방시설_수"] / facilities["보유시설_수"],
    np.nan
)

# 제외학교(분교 등) 표시
facilities["분석제외"] = facilities["제외여부"] == "Y"
print(f"  분석 제외: {facilities['분석제외'].sum():,} (방송통신학교 등)")

# ========== 2. 학교위치 xlsx 로드 ==========
print("\n" + "=" * 60)
print("[2] 학교위치 데이터 로드")
print("=" * 60)
loc = pd.read_excel(RAW / "학교별위치정보_202412270000001.xlsx", sheet_name=0)
print(f"  총 {len(loc):,}행 (유치원·평생교육기관 등 포함)")
# 위경도 유효한 것만
loc = loc.dropna(subset=["위도값", "경도값"])
loc = loc[(loc["위도값"].between(33, 39)) & (loc["경도값"].between(124, 132))]
print(f"  유효 좌표: {len(loc):,}행")
loc = loc.rename(columns={"위도값": "lat", "경도값": "lon",
                          "학교코드명": "loc_school_name",
                          "학교도로명주소": "loc_road_addr",
                          "학교주소": "loc_addr"})

# ========== 3. 학교명 정규화 + 매칭 ==========
print("\n" + "=" * 60)
print("[3] 학교명+주소 기반 매칭")
print("=" * 60)

def normalize_name(s):
    """학교명 정규화: 공백/특수문자 제거, 별칭 통일"""
    if pd.isna(s): return ""
    s = str(s).strip()
    # 괄호 안 제거
    s = re.sub(r"\([^)]*\)", "", s)
    # 공백, 특수문자 제거
    s = re.sub(r"\s+", "", s)
    s = re.sub(r"[·ㆍ]", "", s)
    return s.lower()

def normalize_addr(s):
    """주소 정규화: 도로명+번지 위주"""
    if pd.isna(s): return ""
    s = str(s).strip()
    # 괄호 안 제거
    s = re.sub(r"\([^)]*\)", "", s)
    # 상세 제외
    s = re.sub(r",.*$", "", s)
    return re.sub(r"\s+", " ", s).strip()

facilities["_name_norm"] = facilities["학교명"].apply(normalize_name)
loc["_name_norm"] = loc["loc_school_name"].apply(normalize_name)

# 보조 매칭 키 미리 준비
loc["_addr_short"] = loc["loc_road_addr"].apply(
    lambda s: " ".join(str(s).split()[:2]) if pd.notna(s) else ""
)
facilities["_addr_short"] = facilities["지역"].apply(
    lambda s: str(s).strip() if pd.notna(s) else ""
)

# 학교명 단독 매칭 (정확)
print("  → 학교명 정규화 후 정확 매칭")
loc_by_name = loc.drop_duplicates(subset=["_name_norm"], keep="first").set_index("_name_norm")
exact_matched = facilities.set_index("_name_norm").join(
    loc_by_name[["lat", "lon", "loc_road_addr", "학교코드"]],
    how="left"
).reset_index()
matched_n = exact_matched["lat"].notna().sum()
print(f"  정확 매칭: {matched_n:,} / {len(facilities):,} ({matched_n/len(facilities):.1%})")

# 미매칭은 학교명 + 지역(시도+시군구) 정보로 재시도
unmatched = exact_matched[exact_matched["lat"].isna()].copy()
print(f"  미매칭: {len(unmatched):,}건 → 학교명 부분일치 시도")

# 학교명+지역 매칭
loc_2 = loc.drop_duplicates(subset=["_name_norm", "_addr_short"], keep="first")
loc_2_map = {(r["_name_norm"], r["_addr_short"]): (r["lat"], r["lon"], r["loc_road_addr"], r["학교코드"])
             for _, r in loc_2.iterrows()}

unmatched_idx = exact_matched["lat"].isna()
extra_matched = 0
for idx in exact_matched[unmatched_idx].index:
    nm = exact_matched.at[idx, "_name_norm"]
    addr = exact_matched.at[idx, "_addr_short"]
    val = loc_2_map.get((nm, addr))
    if val:
        exact_matched.at[idx, "lat"] = val[0]
        exact_matched.at[idx, "lon"] = val[1]
        exact_matched.at[idx, "loc_road_addr"] = val[2]
        exact_matched.at[idx, "학교코드"] = val[3]
        extra_matched += 1

# 또 미매칭은 학교명에 들어있는 추가 키워드로 부분 일치 시도
# (예: "○○초등학교" vs "○○초")
def core_name(s):
    """초등학교/중학교/고등학교 등의 접미어 제거 후 핵심 이름"""
    if not s: return s
    return re.sub(r"(초등학교|중학교|고등학교|초등|중|고|초|특수학교|학교|부설)$", "", s).strip()

loc["_name_core"] = loc["_name_norm"].apply(core_name)
loc_core_map = {}
for _, r in loc.iterrows():
    k = (r["_name_core"], r["_addr_short"])
    if k not in loc_core_map and r["_name_core"]:
        loc_core_map[k] = (r["lat"], r["lon"], r["loc_road_addr"], r["학교코드"])

still_unmatched = exact_matched["lat"].isna()
core_extra = 0
for idx in exact_matched[still_unmatched].index:
    nm = exact_matched.at[idx, "_name_norm"]
    addr = exact_matched.at[idx, "_addr_short"]
    nm_core = core_name(nm)
    val = loc_core_map.get((nm_core, addr))
    if val:
        exact_matched.at[idx, "lat"] = val[0]
        exact_matched.at[idx, "lon"] = val[1]
        exact_matched.at[idx, "loc_road_addr"] = val[2]
        exact_matched.at[idx, "학교코드"] = val[3]
        core_extra += 1

final_matched = exact_matched["lat"].notna().sum()
print(f"  학교명+지역 추가 매칭: +{extra_matched}")
print(f"  핵심명+지역 추가 매칭: +{core_extra}")
print(f"  최종 매칭: {final_matched:,} / {len(facilities):,} ({final_matched/len(facilities):.1%})")
print(f"  최종 미매칭: {len(facilities) - final_matched:,}건")

# 미매칭 샘플 확인
unmatched_final = exact_matched[exact_matched["lat"].isna()]
print(f"\n  미매칭 샘플 10개 (학교급별 분포):")
print(unmatched_final["학교급"].value_counts())
print(f"\n  미매칭 예시:")
print(unmatched_final[["학교명", "지역", "학교급", "설립구분"]].head(10).to_string())

# ========== 4. 통합 master_schools 저장 ==========
print("\n" + "=" * 60)
print("[4] master_schools.csv 저장")
print("=" * 60)
master = exact_matched.drop(columns=["_name_norm", "_addr_short"], errors="ignore")
# 정리: 컬럼 순서
front = ["정보공시 학교코드", "학교코드", "학교명", "학교급", "설립구분",
         "시도교육청", "교육지원청", "지역", "lat", "lon", "loc_road_addr",
         "분석제외", "제외사유"]
back = [c for c in master.columns if c not in front]
master = master[[c for c in front if c in master.columns] + back]
master.to_csv(PROC / "master_schools.csv", index=False, encoding="utf-8-sig")
print(f"  저장: {PROC / 'master_schools.csv'} ({len(master):,}행)")

# 시도별 분포
print(f"\n  시도별 학교 수:")
sido_counts = master["시도교육청"].value_counts()
for sido, cnt in sido_counts.items():
    matched_in_sido = master[master["시도교육청"] == sido]["lat"].notna().sum()
    print(f"    {sido:>22} : {cnt:>5,}개 (위치매칭 {matched_in_sido:,})")

print("\n=== 1단계 완료 ===")
