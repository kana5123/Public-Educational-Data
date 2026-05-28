"""
Phase 1 - RAG 인덱스 구축
- 학교 시설 정보 → 자연어 문서로 변환
- 다국어 임베딩 (Korean-friendly) → FAISS 인덱스
- 메타데이터(JSONL)와 함께 저장
"""
import pandas as pd
import numpy as np
import json
from pathlib import Path
from sentence_transformers import SentenceTransformer
import faiss
import time

BASE = Path(r"c:\Users\user\OneDrive\Desktop\공공데이터 활용\open-school-ai")
PROC = BASE / "data" / "processed"
RAG = BASE / "data" / "rag"
RAG.mkdir(parents=True, exist_ok=True)

# 한국어 강한 multilingual 임베딩
MODEL_NAME = "BAAI/bge-m3"  # 다국어 강함, 1024d
# 대안: "intfloat/multilingual-e5-large" (1024d), "snunlp/KR-SBERT-V40K-klueNLI-augSTS" (768d)

m = pd.read_csv(PROC / "master_schools.csv", low_memory=False)
m = m[~m["분석제외"]].copy()
print(f"학습 대상 학교: {len(m):,}")

# 활동 → 시설 매핑 (사용자 의도 매칭용)
ACTIVITY_FACILITY = {
    "농구": ["체육관", "체육장"], "축구": ["체육장"], "배구": ["체육관"],
    "배드민턴": ["체육관"], "탁구": ["체육관"], "테니스": ["체육장"],
    "달리기": ["체육장"], "조깅": ["체육장"], "운동": ["체육관", "체육장", "강당"],
    "체육": ["체육관", "체육장"],
    "공부": ["일반교과교실", "특별교실"], "학습": ["일반교과교실", "특별교실"],
    "독서": ["일반교과교실"], "스터디": ["일반교과교실"],
    "회의": ["강당", "시청각실"], "모임": ["강당", "시청각실"], "행사": ["강당"],
    "공연": ["강당", "시청각실"], "발표": ["강당", "시청각실"], "강의": ["시청각실", "강당"],
    "영화": ["시청각실"], "음악": ["특별교실", "강당"], "미술": ["특별교실"],
    "실험": ["특별교실"], "방과후": ["일반교과교실", "특별교실"],
}

# ========== 문서 생성: 학교 1개 → 1개 문서 ==========
fac_short = ["체육장", "체육관", "강당", "일반교과교실", "특별교실", "시청각실"]

def make_doc(row):
    """학교 1개를 검색용 자연어 문서로"""
    name = row["학교명"]
    grade = row["학교급"]
    estab = row["설립구분"]
    region = row.get("지역", "")
    addr = row.get("loc_road_addr", "") or ""

    # 시설 상태 풀어쓰기
    open_fac = []
    closed_fac = []
    no_fac = []
    for f in fac_short:
        v = row.get(f"{f} 개방여부", "")
        if pd.isna(v) or v == "시설없음":
            no_fac.append(f)
        elif v == "유":
            open_fac.append(f)
        elif v == "무":
            closed_fac.append(f)

    # 활용 가능 활동
    possible_activities = set()
    for act, facs in ACTIVITY_FACILITY.items():
        if any(f in open_fac for f in facs):
            possible_activities.add(act)

    parts = []
    parts.append(f"{region} {addr}".strip() + f" 위치한 {name}({estab} {grade}).")
    if open_fac:
        parts.append(f"외부 개방 시설: {', '.join(open_fac)}.")
    if closed_fac:
        parts.append(f"보유하나 미개방: {', '.join(closed_fac)}.")
    if no_fac:
        parts.append(f"보유하지 않음: {', '.join(no_fac)}.")
    if possible_activities:
        parts.append(f"가능 활동: {', '.join(sorted(possible_activities))}.")

    return " ".join(parts)

print("\n[1] 문서 생성")
m["doc"] = m.apply(make_doc, axis=1)
print(f"  예시 문서: {m['doc'].iloc[0][:200]}")
print(f"  평균 길이: {m['doc'].str.len().mean():.0f}자")

# 메타데이터 (검색 결과로 반환할 필드)
meta_cols = ["학교명", "학교급", "설립구분", "시도교육청", "지역", "lat", "lon",
             "loc_road_addr", "보유시설_수", "개방시설_수", "개방률"]
for f in fac_short:
    meta_cols.append(f"{f} 개방여부")
metas = m[meta_cols].fillna("").to_dict(orient="records")

# ========== 임베딩 ==========
print(f"\n[2] 임베딩 모델 로드: {MODEL_NAME}")
t0 = time.time()
model = SentenceTransformer(MODEL_NAME)
print(f"  → {time.time()-t0:.1f}s")
print(f"  embedding dim: {model.get_sentence_embedding_dimension()}")

# 임베딩 캐시 활용 (있으면 스킵)
emb_path = RAG / "embeddings.npy"
docs = m["doc"].tolist()
if emb_path.exists():
    print(f"\n[3] 캐시된 임베딩 로드: {emb_path}")
    emb = np.load(emb_path).astype("float32")
    if emb.shape[0] != len(docs):
        print(f"  WARNING: 캐시 크기 불일치 ({emb.shape[0]} vs {len(docs)}), 다시 임베딩")
        emb = None
    else:
        print(f"  → shape={emb.shape}")
else:
    emb = None

if emb is None:
    print(f"\n[3] {len(m):,}개 문서 임베딩 (CPU)")
    t0 = time.time()
    emb = model.encode(docs, batch_size=32, show_progress_bar=True,
                       normalize_embeddings=True, convert_to_numpy=True)
    print(f"  → {time.time()-t0:.1f}s, shape={emb.shape}")
    emb = emb.astype("float32")
    # numpy.save는 한글 경로 OK
    np.save(emb_path, emb)
    print(f"  → 캐시 저장: {emb_path}")

# ========== FAISS 인덱스 ==========
print(f"\n[4] FAISS 인덱스 구축")
dim = emb.shape[1]
index = faiss.IndexFlatIP(dim)
index.add(emb)
print(f"  인덱스 크기: {index.ntotal:,}")

# FAISS write_index는 한글 경로에서 실패 → serialize_index 사용
# (write_bytes는 Python io라 한글 경로 OK)
print(f"  → serialize_index로 저장 (한글 경로 호환)")
buf = faiss.serialize_index(index)
(RAG / "school_index.faiss").write_bytes(bytes(buf))

with open(RAG / "metas.jsonl", "w", encoding="utf-8") as f:
    for i, meta in enumerate(metas):
        meta["_id"] = i
        meta["_doc"] = docs[i]
        f.write(json.dumps(meta, ensure_ascii=False) + "\n")
# 활동 매핑도 저장
with open(RAG / "activity_facility_map.json", "w", encoding="utf-8") as f:
    json.dump(ACTIVITY_FACILITY, f, ensure_ascii=False, indent=2)

# 모델명도 기록
with open(RAG / "config.json", "w", encoding="utf-8") as f:
    json.dump({"model": MODEL_NAME, "dim": dim, "n_docs": int(index.ntotal),
               "facilities": fac_short}, f, ensure_ascii=False, indent=2)

print(f"\n=== RAG 인덱스 완료 ===")
print(f"  {RAG}/school_index.faiss")
print(f"  {RAG}/metas.jsonl ({len(metas):,}건)")
print(f"  {RAG}/config.json")

# ========== 검색 테스트 ==========
print(f"\n[5] 검색 테스트")
test_queries = [
    "강남구에서 농구할 수 있는 곳",
    "방과후 학생들이 공부할 수 있는 교실",
    "주말에 5명이 배드민턴 칠 수 있는 체육관 부산",
]
for q in test_queries:
    q_emb = model.encode([q], normalize_embeddings=True, convert_to_numpy=True).astype("float32")
    D, I = index.search(q_emb, 5)
    print(f"\n  Q: {q}")
    for rank, (sim, idx) in enumerate(zip(D[0], I[0]), 1):
        meta = metas[idx]
        print(f"    {rank}. [{sim:.3f}] {meta['지역']} {meta['학교명']} ({meta['학교급']})")
