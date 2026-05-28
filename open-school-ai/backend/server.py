"""
FastAPI 백엔드 - OPEN-SCHOOL AI
- GET /            정적 HTML
- POST /api/chat   자연어 쿼리 → 추천 + 봇 응답 (+로그 저장)
- GET  /api/logs/stats  로그 통계 (Phase 2용)
"""
import sys, json, re, uuid
from datetime import datetime
from pathlib import Path
from typing import Optional
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "scripts"))
LOG_DIR = BASE / "data" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOG_DIR / "queries.jsonl"

# ===== 고정 위치: 서울특별시 성동구 =====
USER_LOC = {
    "lat": 37.5635, "lon": 127.0364,
    "city": "서울특별시 성동구",
    "source": "고정",
}

# ===== 활동 → 시설 매핑 (대폭 확장) =====
ACTIVITY_FACILITY = {
    # === 야외 체육 → 체육장 ===
    "축구": ["체육장"], "풋살": ["체육장"], "야구": ["체육장"],
    "달리기": ["체육장"], "조깅": ["체육장"], "산책": ["체육장"],
    "육상": ["체육장"], "줄넘기": ["체육장","체육관"],
    "자전거": ["체육장"], "킥보드": ["체육장"],

    # === 실내 체육 → 체육관 ===
    "배구": ["체육관"], "배드민턴": ["체육관"], "탁구": ["체육관"],
    "체조": ["체육관"], "요가": ["체육관"], "필라테스": ["체육관"],
    "에어로빅": ["체육관"], "댄스": ["체육관","강당"],
    "태권도": ["체육관"], "검도": ["체육관"], "유도": ["체육관"],

    # === 둘 다 가능 ===
    "농구": ["체육관","체육장"], "운동": ["체육관","체육장"],
    "체육": ["체육관","체육장"], "스포츠": ["체육관","체육장"],
    "축제": ["체육장","강당"],

    # === 학습 → 일반교과교실/특별교실 ===
    "공부": ["일반교과교실","특별교실"], "스터디": ["일반교과교실"],
    "독서": ["일반교과교실"], "방과후": ["일반교과교실","특별교실"],
    "과외": ["일반교과교실"], "튜터링": ["일반교과교실"],
    "수업": ["일반교과교실"], "학습": ["일반교과교실","특별교실"],

    # === 모임/행사 → 강당/시청각실 ===
    "회의": ["강당","시청각실"], "모임": ["강당","시청각실"],
    "공연": ["강당","시청각실"], "행사": ["강당"],
    "발표": ["강당","시청각실"], "강의": ["시청각실","강당"],
    "세미나": ["시청각실","강당"], "워크샵": ["시청각실","강당"],
    "워크숍": ["시청각실","강당"], "토론": ["시청각실","강당"],

    # === 영상/음향 → 시청각실 ===
    "영화": ["시청각실"], "영상": ["시청각실"], "감상": ["시청각실"],
    "강연": ["시청각실"], "프레젠테이션": ["시청각실"],

    # === 특별 활동 → 특별교실 ===
    "음악": ["특별교실"], "미술": ["특별교실","강당"],
    "그림": ["특별교실"], "실험": ["특별교실"],
    "과학": ["특별교실"], "공작": ["특별교실"], "만들기": ["특별교실"],
    "동아리": ["특별교실","강당"], "노래": ["특별교실","강당"],
    "악기": ["특별교실"], "피아노": ["특별교실"],

    # === 시설명 직접 입력 ===
    "체육장": ["체육장"], "운동장": ["체육장"],
    "체육관": ["체육관"], "강당": ["강당"],
    "교실": ["일반교과교실"], "특별실": ["특별교실"],
    "시청각": ["시청각실"], "시청각실": ["시청각실"],
}

# 빠른 매칭을 위해 키워드를 길이 내림차순 정렬 (긴 키워드 우선)
_SORTED_ACTS = sorted(ACTIVITY_FACILITY.keys(), key=lambda s: -len(s))


def parse_simple(text: str) -> dict:
    res = {"activity": None, "required_facilities": None, "location_hint": None}
    for act in _SORTED_ACTS:
        if act in text:
            res["activity"] = act
            res["required_facilities"] = ACTIVITY_FACILITY[act]
            break
    m = re.search(r"([가-힣]+(?:구|시|군|동))", text)
    if m:
        res["location_hint"] = m.group(1)
    return res


# ===== 추천 엔진 lazy load =====
_rec = None
def get_recommender():
    global _rec
    if _rec is None:
        from recommender import Recommender
        _rec = Recommender()
    return _rec


# ===== Zero-shot 시설 분류기 (임베딩 기반) =====
# BGE-M3 임베더를 recommender에서 재사용
FACILITY_DESCRIPTIONS = {
    "체육장": "야외 운동장. 축구, 야구, 달리기, 조깅, 자전거, 줄넘기, 풋살, 육상, 야외 행사. 넓은 야외 공간.",
    "체육관": "실내 체육시설. 농구, 배구, 배드민턴, 탁구, 요가, 필라테스, 체조, 댄스, 태권도, 검도, 유도, 줄넘기, 헬스, 실내 스포츠.",
    "강당": "큰 다목적 홀. 공연, 발표회, 졸업식, 입학식, 큰 모임, 학예회, 행사장, 무대, 음악회, 합창.",
    "일반교과교실": "일반 수업 교실. 공부, 스터디, 독서, 자습, 그룹 학습, 과외, 방과후 학습, 소규모 모임, 책 읽기.",
    "특별교실": "과학실, 음악실, 미술실 등 특수 목적 교실. 실험, 과학, 음악 연습, 미술, 그림, 만들기, 동아리, 악기 연주, 노래, 피아노, 공작.",
    "시청각실": "영상 음향 장비실. 영화 상영, 강의, 발표, 화상회의, 세미나, 워크샵, 프레젠테이션, 강연, 영상 감상.",
}

_facility_emb_cache = None
def _get_facility_embeddings():
    """시설 설명 임베딩 캐시"""
    global _facility_emb_cache
    if _facility_emb_cache is None:
        rec = get_recommender()
        import numpy as np
        names = list(FACILITY_DESCRIPTIONS.keys())
        descs = list(FACILITY_DESCRIPTIONS.values())
        embs = rec.embedder.encode(descs, normalize_embeddings=True, convert_to_numpy=True)
        _facility_emb_cache = {"names": names, "embs": embs.astype("float32")}
    return _facility_emb_cache


def classify_facilities_zero_shot(query: str, top_k: int = 2, threshold: float = 0.35):
    """쿼리 임베딩 → 가장 유사한 시설 top-k 반환
    BGE-M3가 한국어 자연어 다양성을 잘 잡아냄."""
    import numpy as np
    rec = get_recommender()
    fac = _get_facility_embeddings()
    q_emb = rec.embedder.encode([query], normalize_embeddings=True, convert_to_numpy=True).astype("float32")
    sims = (q_emb @ fac["embs"].T)[0]  # cosine (normalized이므로 내적=cosine)
    # threshold 넘는 top-k
    idx = np.argsort(-sims)[:top_k]
    selected = [(fac["names"][i], float(sims[i])) for i in idx if sims[i] >= threshold]
    return selected  # [(name, score), ...]


# ===== LLM lazy load (failsafe) =====
def parse_query(text: str) -> dict:
    """3단 체인: LLM → 룰(정확매칭) → 임베딩 zero-shot
    임베딩이 항상 fallback으로 작동하여 어떤 자연어도 시설로 매핑."""
    parsed = {"activity": None, "required_facilities": None,
              "location_hint": None, "_classifier": None}

    # 1) LLM 시도
    try:
        from llm_client import parse_query as llm_parse, ping
        if ping():
            p = llm_parse(text)
            if p and p.get("required_facilities"):
                p["_classifier"] = "llm"
                # 위치 힌트 보강
                if not p.get("location_hint"):
                    m = re.search(r"([가-힣]+(?:구|시|군|동))", text)
                    if m: p["location_hint"] = m.group(1)
                return p
    except Exception:
        pass

    # 2) 룰 (정확 키워드 매칭) 시도
    rule = parse_simple(text)
    if rule.get("required_facilities"):
        rule["_classifier"] = "rule"
        return rule

    # 3) 임베딩 zero-shot (어떤 자연어도 시설로 매핑)
    try:
        top = classify_facilities_zero_shot(text, top_k=2, threshold=0.30)
        if top:
            parsed["required_facilities"] = [name for name, _ in top]
            parsed["activity"] = text.strip()[:20]
            parsed["_classifier"] = f"zeroshot ({top[0][1]:.2f})"
    except Exception as e:
        print(f"[zero-shot fail] {e}")

    # 위치 힌트
    m = re.search(r"([가-힣]+(?:구|시|군|동))", text)
    if m: parsed["location_hint"] = m.group(1)
    return parsed


# ===== FastAPI app =====
app = FastAPI(title="OPEN-SCHOOL AI")

import sys, time
@app.middleware("http")
async def _timing(request: Request, call_next):
    t0 = time.time()
    resp = await call_next(request)
    dt = (time.time() - t0) * 1000
    if dt > 200 and "/api/" in str(request.url):
        sys.stderr.write(f"[TIMING] {request.url.path}?{request.url.query[:60]} = {dt:.0f}ms\n")
        sys.stderr.flush()
    return resp


class ChatRequest(BaseModel):
    text: str
    session_id: Optional[str] = None
    use_user_loc: bool = True


def append_log(entry: dict):
    """JSONL append-only 로그"""
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception as e:
        print(f"[LOG ERROR] {e}")


@app.get("/api/health")
def health():
    return {"ok": True, "user_loc": USER_LOC}


# ============================== 예약 시스템 ==============================
from . import db as resvdb

class ReservationCreate(BaseModel):
    school_name: str
    school_address: Optional[str] = ""
    facility: str
    user_name: str
    user_phone: Optional[str] = ""
    party_size: int = 1
    purpose: Optional[str] = ""
    start_time: str  # ISO 8601
    end_time: str
    session_id: Optional[str] = ""


@app.post("/api/reservations")
def api_create_reservation(req: ReservationCreate):
    try:
        r = resvdb.create_reservation(**req.model_dump())
        return {"ok": True, "reservation": r}
    except resvdb.ConflictError as e:
        raise HTTPException(409, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/api/reservations")
def api_list_reservations(school: Optional[str] = None, facility: Optional[str] = None,
                          date: Optional[str] = None, status: str = "confirmed"):
    return {"items": resvdb.list_reservations(school, facility, date, status)}


@app.delete("/api/reservations/{rid}")
def api_cancel_reservation(rid: int):
    ok = resvdb.cancel_reservation(rid)
    if not ok:
        raise HTTPException(404, "예약을 찾을 수 없거나 이미 취소됨")
    return {"ok": True}


@app.get("/api/availability")
def api_availability(school: str, facility: str, date: str,
                     open_hour: int = 9, close_hour: int = 22, slot_hours: int = 1):
    """date: YYYY-MM-DD"""
    slots = resvdb.get_availability(school, facility, date, open_hour, close_hour, slot_hours)
    return {"school": school, "facility": facility, "date": date, "slots": slots}


@app.get("/api/reservations/stats")
def api_reservation_stats():
    return resvdb.stats()


_school_index = None  # name → meta dict (O(1) 조회)

def _get_school_index():
    global _school_index
    if _school_index is None:
        rec = get_recommender()
        _school_index = {m.get("학교명"): m for m in rec.metas if m.get("학교명")}
    return _school_index


@app.get("/api/school")
def api_school_detail(name: str):
    """학교명으로 6개 시설 상태 + 위치 반환 (예약 모달용)"""
    idx = _get_school_index()
    hit = idx.get(name)
    if not hit:
        # 부분 매칭 fallback (한 번만)
        hit = next((m for k, m in idx.items() if name in k), None)
    if not hit:
        raise HTTPException(404, f"학교 없음: {name}")
    rec = get_recommender()
    facilities_state = {f: hit.get(f"{f} 개방여부") for f in rec.facilities}
    return {
        "name": hit.get("학교명"),
        "school_grade": hit.get("학교급"),
        "establishment": hit.get("설립구분"),
        "sido": hit.get("시도교육청"),
        "region": hit.get("지역"),
        "address": hit.get("loc_road_addr") or hit.get("지역") or "",
        "lat": hit.get("lat"), "lon": hit.get("lon"),
        "facilities": facilities_state,
    }


@app.get("/api/availability/batch")
def api_availability_batch(school: str, date: str,
                            open_hour: int = 9, close_hour: int = 22, slot_hours: int = 1):
    """학교의 모든 개방 시설 가용성 1회 SQL로 조회 (최적화 + 프로파일)"""
    import time
    t0 = time.time()
    idx = _get_school_index()
    t_idx = time.time() - t0
    hit = idx.get(school)
    if not hit:
        raise HTTPException(404, f"학교 없음: {school}")
    t1 = time.time()
    rec = get_recommender()
    t_rec = time.time() - t1

    # ===== 단일 SQL로 그 학교의 그 날 모든 예약 가져오기 =====
    t2 = time.time()
    all_reservations = resvdb.list_reservations(
        school_name=school, facility=None, date=date, status="confirmed"
    )
    t_sql = time.time() - t2
    # 시설별로 분류
    by_fac = {}
    for r in all_reservations:
        by_fac.setdefault(r["facility"], []).append(r)

    # 시설별 슬롯 생성 (메모리에서, SQL 0번)
    from datetime import datetime
    base_date = datetime.fromisoformat(date + "T00:00:00")
    now = datetime.now()

    result = {}
    for f in rec.facilities:
        state = hit.get(f"{f} 개방여부")
        if state != "유":
            result[f] = {"state": state, "slots": []}
            continue
        existing = by_fac.get(f, [])
        slots = []
        for h in range(open_hour, close_hour, slot_hours):
            s_dt = base_date.replace(hour=h)
            e_h = h + slot_hours
            e_dt = base_date.replace(hour=e_h) if e_h <= 24 else base_date.replace(hour=23, minute=59)
            s_iso, e_iso = s_dt.isoformat(), e_dt.isoformat()
            conflict = None
            for r in existing:
                if r["start_time"] < e_iso and r["end_time"] > s_iso:
                    conflict = r; break
            slots.append({
                "start": s_iso, "end": e_iso,
                "hour_label": f"{h:02d}:00",
                "available": conflict is None and s_dt >= now,
                "reserved_by": conflict["user_name"] if conflict else None,
                "reservation_id": conflict["id"] if conflict else None,
            })
        result[f] = {"state": state, "slots": slots}
    t_total = time.time() - t0
    print(f"[PROFILE batch] total={t_total*1000:.1f}ms idx={t_idx*1000:.1f}ms rec={t_rec*1000:.1f}ms sql={t_sql*1000:.1f}ms")
    return {"school": school, "date": date, "facilities": result}


@app.get("/api/user-location")
def get_user_loc():
    return USER_LOC


@app.post("/api/chat")
def chat(req: ChatRequest, request: Request):
    """자연어 쿼리 → 파싱 + 추천 + 봇 응답 (+ 로그 저장)"""
    parsed = parse_query(req.text)
    needed_facs = parsed.get("required_facilities")

    location_hint = parsed.get("location_hint")
    use_loc = (USER_LOC["lat"], USER_LOC["lon"])
    user_loc_label = USER_LOC["city"]
    loc_source = "fixed"
    if location_hint and location_hint not in USER_LOC["city"]:
        rec = get_recommender()
        kw_loc = _estimate_from_kw(location_hint, rec.metas)
        if kw_loc:
            use_loc = kw_loc
            user_loc_label = location_hint
            loc_source = "query_keyword"

    rec = get_recommender()
    results = rec.recommend(
        query=req.text,
        activity=parsed.get("activity"),
        required_facilities=needed_facs,
        location=use_loc,
        max_distance_km=10.0,
        top_n=10,
    )

    # ===== Fallback 1: 결과 0 → 거리 확장 =====
    if not results:
        results = rec.recommend(
            query=req.text,
            activity=parsed.get("activity"),
            required_facilities=needed_facs,
            location=use_loc,
            max_distance_km=30.0,
            top_n=10,
        )

    # ===== Fallback 2: 그래도 0 → 시설 제한 풀고 가까운 학교 =====
    if not results and needed_facs:
        results = rec.recommend(
            query=req.text,
            activity=parsed.get("activity"),
            required_facilities=None,
            location=use_loc,
            max_distance_km=10.0,
            top_n=10,
        )

    # ===== Fallback 3: 활동 자체 매칭 실패 → 가까운 모든 학교 =====
    if not results:
        results = rec.recommend(
            query=req.text,
            activity=None,
            required_facilities=None,
            location=use_loc,
            max_distance_km=10.0,
            top_n=10,
        )

    items = []
    for i, r in enumerate(results, 1):
        items.append({
            "rank": i,
            "name": r.get("학교명"),
            "address": r.get("loc_road_addr") or r.get("지역") or "",
            "lat": r.get("lat"), "lon": r.get("lon"),
            "distance_km": round(r.get("_distance_km"), 2) if r.get("_distance_km") else None,
            "facilities": {
                f: r.get(f"{f} 개방여부") for f in (needed_facs or [])
            },
        })

    act = parsed.get("activity") or "관련"
    n = len(items)
    if n > 0:
        if parsed.get("activity"):
            bot_msg = f"<b>{user_loc_label}</b> 주변에서 <b>{act}</b>에 적합한 학교 <b>{n}곳</b>을 찾았습니다."
        else:
            bot_msg = (f"활동 키워드를 정확히 인식 못해 가까운 학교 <b>{n}곳</b>을 보여드려요. "
                       f"<small>'농구', '공부', '강당' 같은 키워드를 포함하면 더 정확합니다.</small>")
    else:
        bot_msg = "주변 30km 내에 적합한 학교가 없어요. 다른 지역명을 함께 입력해보세요."

    # ===== 로그 저장 (Phase 2 ML feature 데이터 누적) =====
    log_entry = {
        "ts": datetime.utcnow().isoformat() + "Z",
        "session_id": req.session_id or "anon",
        "client_ip": request.client.host if request.client else "",
        "query": req.text,
        "parsed": {
            "activity": parsed.get("activity"),
            "required_facilities": parsed.get("required_facilities"),
            "location_hint": parsed.get("location_hint"),
        },
        "search_loc": {
            "lat": use_loc[0], "lon": use_loc[1],
            "label": user_loc_label, "source": loc_source,
        },
        "results_count": n,
        "top_school_names": [r["name"] for r in items[:5]],
        "synthetic": False,
    }
    append_log(log_entry)

    return {
        "parsed": parsed,
        "user_location": {"lat": use_loc[0], "lon": use_loc[1], "label": user_loc_label},
        "active_facilities": needed_facs or [],
        "results": items,
        "bot_message": bot_msg,
    }


# ===== Phase 2 대시보드 API =====
_dashboard_cache = {}

def _load_dashboard():
    """Phase 2 결과 lazy 로드 + 캐시"""
    import pandas as pd
    if "loaded" in _dashboard_cache:
        return _dashboard_cache
    p2 = BASE / "outputs" / "phase2"
    try:
        _dashboard_cache["priority"] = pd.read_csv(p2 / "ml_priority_with_reasons.csv", low_memory=False)
        _dashboard_cache["gap"] = pd.read_csv(p2 / "gap_by_sgg_facility.csv", low_memory=False)
        _dashboard_cache["sido"] = pd.read_csv(p2 / "priority_by_sido.csv", low_memory=False)
        _dashboard_cache["loaded"] = True
    except FileNotFoundError as e:
        raise HTTPException(503, f"Phase 2 결과 없음: {e}. scripts/22_priority_ml.py 먼저 실행")
    return _dashboard_cache


@app.get("/api/dashboard/kpi")
def dashboard_kpi():
    d = _load_dashboard()
    pri = d["priority"]
    gap = d["gap"]
    n_logs = 0
    for lf in [LOG_DIR / "synthetic_queries.jsonl", LOG_DIR / "queries.jsonl"]:
        if lf.exists():
            with open(lf, encoding="utf-8") as f:
                n_logs += sum(1 for _ in f)
    return {
        "total_logs": n_logs,
        "total_candidates": int(len(pri)),
        "total_schools_in_candidates": int(pri["학교명"].nunique()),
        "avg_gap": round(float(gap["격차점수"].mean()), 2),
        "max_gap": round(float(gap["격차점수"].max()), 2),
        "sgg_with_gap": int((gap["격차점수"] > 0).sum()),
    }


@app.get("/api/dashboard/priority")
def dashboard_priority(top_n: int = 20):
    d = _load_dashboard()
    pri = d["priority"].head(top_n)
    return {
        "items": [
            {
                "rank": int(r["순위"]),
                "school": r["학교명"],
                "grade": r["학교급"],
                "establishment": r["설립구분"],
                "sido": r["시도교육청"].replace("교육청","").strip(),
                "sgg": r["시군구"],
                "facility": r["시설"],
                "lat": float(r["lat"]) if pd.notna(r["lat"]) else None,
                "lon": float(r["lon"]) if pd.notna(r["lon"]) else None,
                "demand": int(r["수요_월간"]),
                "supply": int(r["공급_현재"]),
                "gap_score": float(r["격차점수"]),
                "ml_score": float(r["ML_score"]),
                "reasons": r.get("ML_reasons", "") or "",
            } for _, r in pri.iterrows()
        ]
    }


@app.get("/api/dashboard/gap")
def dashboard_gap(top_n: int = 30):
    d = _load_dashboard()
    g = d["gap"].head(top_n)
    return {
        "items": [{
            "sgg": r["시군구"], "facility": r["시설"],
            "demand": int(r["수요_월간"]), "supply": int(r["공급_개방수"]),
            "owned": int(r["보유_총수"]),
            "gap_score": float(r["격차점수"]),
        } for _, r in g.iterrows()]
    }


@app.get("/api/dashboard/sido")
def dashboard_sido():
    d = _load_dashboard()
    s = d["sido"]
    return {
        "items": [{
            "sido": str(r["시도교육청"]).replace("교육청","").strip(),
            "candidate_schools": int(r["후보학교"]),
            "candidate_facilities": int(r["후보시설"]),
            "avg_gap": float(r["평균격차"]),
            "avg_priority": float(r["평균우선순위"]),
        } for _, r in s.iterrows()]
    }


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard_page():
    html_path = STATIC / "dashboard.html"
    if html_path.exists():
        return HTMLResponse(html_path.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>dashboard.html 없음</h1>", status_code=404)


@app.get("/api/logs/stats")
def log_stats():
    """누적 로그 빠른 통계 (Phase 2 대시보드용)"""
    if not LOG_FILE.exists():
        return {"total": 0, "by_activity": {}, "by_region": {}}
    by_activity, by_region = {}, {}
    total = 0
    with open(LOG_FILE, encoding="utf-8") as f:
        for line in f:
            try:
                e = json.loads(line)
            except Exception:
                continue
            total += 1
            act = (e.get("parsed", {}) or {}).get("activity") or "기타"
            by_activity[act] = by_activity.get(act, 0) + 1
            region = (e.get("search_loc", {}) or {}).get("label") or "?"
            by_region[region] = by_region.get(region, 0) + 1
    return {
        "total": total,
        "by_activity": dict(sorted(by_activity.items(), key=lambda x: -x[1])),
        "by_region": dict(sorted(by_region.items(), key=lambda x: -x[1])[:30]),
        "log_file": str(LOG_FILE),
    }


def _estimate_from_kw(kw: str, metas) -> Optional[tuple]:
    """metas (학교 dict 리스트)에서 지역 키워드 매칭 평균 좌표"""
    lats, lons = [], []
    for m in metas:
        if kw in str(m.get("지역", "")):
            if m.get("lat") and m.get("lon"):
                lats.append(m["lat"]); lons.append(m["lon"])
    if lats:
        return (sum(lats)/len(lats), sum(lons)/len(lons))
    return None


# ===== 정적 파일 =====
STATIC = BASE / "frontend"
STATIC.mkdir(exist_ok=True)


@app.get("/", response_class=HTMLResponse)
def index():
    html_path = STATIC / "index.html"
    if html_path.exists():
        return HTMLResponse(html_path.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>index.html 없음</h1>", status_code=404)


# 정적 자산 (있으면)
app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False)
