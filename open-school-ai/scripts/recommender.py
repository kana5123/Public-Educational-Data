"""
추천 엔진 코어 모듈
- RAG 검색 + 거리/시설/시간 필터링 + 점수화
- LLM 클라이언트는 별도 (llm_client.py)

사용 예:
    from recommender import Recommender
    rec = Recommender()
    results = rec.recommend(
        activity="농구", party_size=5,
        location=(37.50, 127.05), max_distance_km=3.0,
        time_pref=(16, 18), top_n=10,
    )
"""
import json
import math
import numpy as np
import faiss
from pathlib import Path
from sentence_transformers import SentenceTransformer
from typing import Optional

BASE = Path(__file__).resolve().parents[1]
RAG = BASE / "data" / "rag"

# ---- 거리(haversine, km) ----
def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    rl1, rl2 = math.radians(lat1), math.radians(lat2)
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat/2)**2 + math.cos(rl1)*math.cos(rl2)*math.sin(dlon/2)**2
    return 2 * R * math.asin(math.sqrt(a))

def haversine_km_vec(lat1, lon1, lats, lons):
    """벡터화 버전"""
    R = 6371.0
    lat1_r, lon1_r = np.radians(lat1), np.radians(lon1)
    lats_r, lons_r = np.radians(lats), np.radians(lons)
    dlat = lats_r - lat1_r
    dlon = lons_r - lon1_r
    a = np.sin(dlat/2)**2 + np.cos(lat1_r)*np.cos(lats_r)*np.sin(dlon/2)**2
    return 2 * R * np.arcsin(np.sqrt(a))


class Recommender:
    def __init__(self):
        cfg = json.loads((RAG / "config.json").read_text(encoding="utf-8"))
        self.model_name = cfg["model"]
        self.facilities = cfg["facilities"]
        print(f"[Recommender] 임베딩 모델 로드: {self.model_name}")
        self.embedder = SentenceTransformer(self.model_name)
        # 한글 경로 호환: bytes로 읽어서 deserialize
        idx_bytes = (RAG / "school_index.faiss").read_bytes()
        self.index = faiss.deserialize_index(np.frombuffer(idx_bytes, dtype=np.uint8))
        self.metas = []
        with open(RAG / "metas.jsonl", encoding="utf-8") as f:
            for line in f:
                self.metas.append(json.loads(line))
        def _f(v):
            try:
                return float(v)
            except (ValueError, TypeError):
                return np.nan
        self.metas_arr_lat = np.array([_f(m.get("lat")) for m in self.metas])
        self.metas_arr_lon = np.array([_f(m.get("lon")) for m in self.metas])
        # 메타 자체도 정규화 (lat/lon이 "" 이면 None으로)
        for m in self.metas:
            for k in ("lat", "lon"):
                v = m.get(k)
                if v == "" or v is None:
                    m[k] = None
                else:
                    try: m[k] = float(v)
                    except (ValueError, TypeError): m[k] = None
        self.activity_map = json.loads((RAG / "activity_facility_map.json").read_text(encoding="utf-8"))
        print(f"[Recommender] {len(self.metas):,}개 학교 인덱스 준비 완료")

    def _facilities_for_activity(self, activity: str) -> list[str]:
        """활동 → 필요 시설(여러개 가능)"""
        if not activity:
            return self.facilities  # 모든 시설
        for k, v in self.activity_map.items():
            if k in activity or activity in k:
                return v
        return self.facilities

    def recommend(self,
                  query: str = "",
                  activity: Optional[str] = None,
                  required_facilities: Optional[list[str]] = None,
                  location: Optional[tuple[float, float]] = None,  # (lat, lon)
                  max_distance_km: float = 5.0,
                  sido_filter: Optional[str] = None,
                  party_size: Optional[int] = None,
                  top_n: int = 10,
                  rag_k: int = 200,  # RAG로 1차 후보 수
                  ):
        """추천 메인 함수"""
        # 1) RAG 1차 검색
        if not query:
            # 쿼리 합성
            qparts = []
            if activity: qparts.append(f"{activity}을(를) 할 수 있는 학교 시설")
            if required_facilities: qparts.append(f"{', '.join(required_facilities)} 보유")
            if sido_filter: qparts.append(sido_filter)
            query = " ".join(qparts) or "학교 시설"

        q_emb = self.embedder.encode([query], normalize_embeddings=True,
                                     convert_to_numpy=True).astype("float32")
        D, I = self.index.search(q_emb, rag_k)
        candidates = []
        for sim, idx in zip(D[0], I[0]):
            meta = dict(self.metas[idx])
            meta["_sim"] = float(sim)
            candidates.append(meta)

        # 2) 필터링
        # 시설 필터
        needed_facs = required_facilities or (
            self._facilities_for_activity(activity) if activity else None)
        if needed_facs:
            def has_any_open(m):
                return any(m.get(f"{f} 개방여부") == "유" for f in needed_facs)
            candidates = [c for c in candidates if has_any_open(c)]

        # 시도 필터
        if sido_filter:
            candidates = [c for c in candidates
                          if sido_filter in str(c.get("시도교육청", "")) or
                             sido_filter in str(c.get("지역", ""))]

        # 거리 필터
        if location:
            user_lat, user_lon = location
            for c in candidates:
                if c.get("lat") and c.get("lon"):
                    c["_distance_km"] = haversine_km(user_lat, user_lon, c["lat"], c["lon"])
                else:
                    c["_distance_km"] = None
            candidates = [c for c in candidates if c["_distance_km"] is not None
                          and c["_distance_km"] <= max_distance_km]

        # 3) 점수화 (가중합)
        def score(c):
            s = 0.0
            # 거리 (40%) - 0km=1, max_distance_km=0
            if location and c.get("_distance_km") is not None:
                s += 0.40 * max(0, 1 - c["_distance_km"] / max_distance_km)
            else:
                s += 0.40 * 0.5  # 위치 없으면 중립
            # 시설 적합도 (30%) - 필요한 시설 중 개방된 개수
            if needed_facs:
                opened = sum(1 for f in needed_facs if c.get(f"{f} 개방여부") == "유")
                s += 0.30 * (opened / len(needed_facs))
            else:
                s += 0.30 * (c.get("개방시설_수", 0) / 6)
            # 학교 종합 개방률 (15%) - 개방 친화 학교 가산
            s += 0.15 * (c.get("개방률") or 0)
            # RAG 유사도 (15%)
            s += 0.15 * c["_sim"]
            c["_score"] = s
            return s

        for c in candidates:
            score(c)
        candidates.sort(key=lambda x: -x["_score"])
        return candidates[:top_n]

    def explain_reasons(self, item: dict, needed_facs: list[str], location: Optional[tuple] = None) -> list[str]:
        """추천 이유 구조화 (LLM 입력용)"""
        r = []
        if location and item.get("_distance_km") is not None:
            d = item["_distance_km"]
            r.append(f"사용자 위치에서 {d:.1f}km 거리")
        opened = [f for f in needed_facs if item.get(f"{f} 개방여부") == "유"]
        closed = [f for f in needed_facs if item.get(f"{f} 개방여부") == "무"]
        no = [f for f in needed_facs if item.get(f"{f} 개방여부") == "시설없음"]
        if opened: r.append(f"개방 시설: {', '.join(opened)}")
        if closed: r.append(f"보유했으나 미개방: {', '.join(closed)}")
        if no: r.append(f"미보유: {', '.join(no)}")
        rate = item.get("개방률") or 0
        if rate > 0.6:
            r.append(f"학교 전체 개방률 {rate:.0%} (개방 친화적)")
        elif rate > 0.3:
            r.append(f"학교 전체 개방률 {rate:.0%}")
        return r


if __name__ == "__main__":
    # 데모
    rec = Recommender()
    print("\n=== 데모 1: 강남구에서 농구 (위치 미지정) ===")
    results = rec.recommend(activity="농구", sido_filter="강남구", top_n=5)
    for i, r in enumerate(results, 1):
        print(f"{i}. [{r['_score']:.3f}] {r['지역']} {r['학교명']} ({r['학교급']})")
        print(f"   사유: {rec.explain_reasons(r, ['체육관','체육장'])}")

    print("\n=== 데모 2: (37.50, 127.05) 위치 기준 농구장 5km 내 ===")
    results = rec.recommend(
        activity="농구",
        location=(37.50, 127.05),
        max_distance_km=5.0,
        top_n=5,
    )
    for i, r in enumerate(results, 1):
        print(f"{i}. [{r['_score']:.3f}] {r['지역']} {r['학교명']} ({r.get('_distance_km',0):.2f}km)")
        print(f"   사유: {rec.explain_reasons(r, ['체육관','체육장'], (37.50,127.05))}")
