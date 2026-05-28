"""
OPEN-SCHOOL AI - Naver Map Style (v3)
- 풀스크린 빈 지도 (기본 마커 없음)
- 위치 자동 감지: 브라우저 GPS > IP geolocation > 쿼리 키워드
- 챗봇 (사이드바)
"""
import sys, json, re
from pathlib import Path
import streamlit as st
import pandas as pd
import folium
from streamlit_folium import st_folium
import requests

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "scripts"))
PROC = BASE / "data" / "processed"

st.set_page_config(
    page_title="OPEN-SCHOOL AI",
    page_icon="🏫",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =================== Naver Map Style CSS ===================
st.markdown("""
<style>
  header[data-testid="stHeader"] { display: none !important; }
  footer { display: none !important; }
  #MainMenu { display: none !important; }
  [data-testid="stToolbar"] { display: none !important; }
  [data-testid="stDecoration"] { display: none !important; }

  .main .block-container {
    padding: 0 !important;
    max-width: 100% !important;
    margin: 0 !important;
  }
  .stApp { overflow: hidden; }
  iframe { display: block; }

  [data-testid="stSidebar"] {
    background: white !important;
    border-right: 1px solid #e5e7eb;
    width: 420px !important;
  }
  [data-testid="stSidebar"] > div:first-child { padding-top: 0 !important; }
  [data-testid="stSidebar"] [data-testid="stSidebarContent"] { padding-top: 0 !important; }

  .chat-header {
    background: linear-gradient(135deg, #03c75a, #02a350);
    color: white;
    padding: 16px;
    font-size: 16px; font-weight: 700;
    display: flex; justify-content: space-between; align-items: center;
  }
  .loc-info {
    background: #f0fdf4;
    border-left: 3px solid #03c75a;
    padding: 8px 14px;
    margin: 8px 12px;
    border-radius: 6px;
    font-size: 12px; color: #166534;
  }
  .chat-msg {
    padding: 10px 14px;
    margin: 8px 12px;
    border-radius: 16px;
    font-size: 13px;
    line-height: 1.45;
    max-width: 85%;
    word-wrap: break-word;
  }
  .chat-msg.user {
    background: #03c75a; color: white;
    margin-left: auto; border-bottom-right-radius: 4px;
  }
  .chat-msg.bot {
    background: #f3f4f6; color: #111827;
    border-bottom-left-radius: 4px;
  }
  .nv-card {
    padding: 12px 16px;
    border-bottom: 1px solid #f3f4f6;
    background: white;
  }
  .nv-card .nv-name {
    font-size: 15px; font-weight: 700; color: #111827;
    margin-bottom: 4px;
  }
  .nv-card .nv-addr {
    font-size: 12px; color: #6b7280;
    margin-bottom: 6px;
  }
  .nv-card .nv-badge {
    display: inline-block;
    background: #03c75a;
    color: white; font-size: 11px;
    padding: 3px 9px; border-radius: 12px;
    margin-right: 4px;
    font-weight: 600;
  }
  .nv-card .nv-badge.closed { background: #fef3c7; color: #92400e; }
  .nv-card .nv-badge.none { background: #e5e7eb; color: #6b7280; }
  .nv-card .nv-distance {
    float: right; font-size: 11px; color: #03c75a;
    font-weight: 700;
  }
  .stChatInput { background: white; }
</style>
""", unsafe_allow_html=True)


# =================== 데이터 & 추천기 ===================
@st.cache_data
def load_master():
    df = pd.read_csv(PROC / "master_schools.csv", low_memory=False)
    df = df[~df["분석제외"]].copy()
    df = df.dropna(subset=["lat", "lon"])
    return df.reset_index(drop=True)

@st.cache_resource
def get_recommender():
    from recommender import Recommender
    return Recommender()

ALL_SCHOOLS = load_master()


# =================== 위치 감지 ===================
@st.cache_data(ttl=3600)
def ip_geolocation():
    """서버 외부 IP의 위치 (사용자 위치 fallback)"""
    try:
        r = requests.get("http://ip-api.com/json/?fields=status,country,city,lat,lon,query",
                         timeout=4)
        d = r.json()
        if d.get("status") == "success":
            return {
                "lat": d["lat"], "lon": d["lon"],
                "city": d.get("city", ""), "source": "IP",
                "ip": d.get("query", ""),
            }
    except Exception:
        pass
    return None


def get_browser_location():
    """브라우저 GPS (사용자 권한 허용 필요)"""
    try:
        from streamlit_geolocation import streamlit_geolocation
        loc = streamlit_geolocation()
        if loc and loc.get("latitude") and loc.get("longitude"):
            return {
                "lat": loc["latitude"], "lon": loc["longitude"],
                "city": "현재 위치", "source": "GPS",
            }
    except Exception:
        pass
    return None


def estimate_from_text(text: str, master_df: pd.DataFrame):
    """쿼리에서 시군구/동 키워드 → 평균 좌표 (마지막 fallback)"""
    if not text:
        return None
    candidates = sorted(set(re.findall(r"([가-힣]+(?:구|시|군|동))", text)),
                       key=lambda s: -len(s))
    for kw in candidates:
        matched = master_df[master_df["지역"].str.contains(kw, na=False)]
        if len(matched) > 0:
            return {
                "lat": float(matched["lat"].mean()),
                "lon": float(matched["lon"].mean()),
                "city": kw, "source": "키워드",
            }
    return None


# =================== 활동 → 시설 ===================
ACTIVITY_FACILITY = {
    "농구": ["체육관","체육장"], "축구": ["체육장"], "배구": ["체육관"],
    "배드민턴": ["체육관"], "탁구": ["체육관"], "운동": ["체육관","체육장"],
    "공부": ["일반교과교실","특별교실"], "스터디": ["일반교과교실"],
    "독서": ["일반교과교실"], "회의": ["강당","시청각실"],
    "모임": ["강당","시청각실"], "공연": ["강당","시청각실"],
    "영화": ["시청각실"], "음악": ["특별교실"], "미술": ["특별교실"],
    "실험": ["특별교실"],
}

def parse_simple(text: str) -> dict:
    res = {"activity": None, "required_facilities": None, "location_hint": None}
    for act, facs in ACTIVITY_FACILITY.items():
        if act in text:
            res["activity"] = act
            res["required_facilities"] = facs
            break
    m = re.search(r"([가-힣]+(?:구|시|군|동))", text)
    if m: res["location_hint"] = m.group(1)
    return res

def parse_query(text: str) -> dict:
    try:
        from llm_client import parse_query as llm_parse, ping
        if ping():
            parsed = llm_parse(text)
            if parsed and parsed.get("activity"):
                return parsed
    except Exception:
        pass
    return parse_simple(text)


# =================== 세션 상태 ===================
for key, default in {
    "chat_history": [],
    "recommendations": None,
    "user_loc": None,        # 최종 사용 위치 dict
    "loc_attempted": False,  # 위치 감지 시도 여부
    "active_facilities": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# =================== 좌측 사이드바: 챗봇 ===================
with st.sidebar:
    st.markdown("""
    <div class="chat-header">
      <span>💬 학교시설 추천</span>
      <span style="font-size:11px; opacity:0.85;">OPEN-SCHOOL AI</span>
    </div>
    """, unsafe_allow_html=True)

    # 위치 자동 감지 (첫 진입 시)
    if not st.session_state.loc_attempted:
        with st.spinner("📍 현재 위치 감지 중..."):
            # 1) 브라우저 GPS 시도
            loc = get_browser_location()
            # 2) IP geolocation fallback
            if not loc:
                loc = ip_geolocation()
            if loc:
                st.session_state.user_loc = loc
            st.session_state.loc_attempted = True

    # 위치 정보 표시
    if st.session_state.user_loc:
        loc = st.session_state.user_loc
        st.markdown(f"""
        <div class="loc-info">
          📍 <b>내 위치</b> · {loc.get('city','')} <small>({loc.get('source','')})</small><br>
          <span style="color:#6b7280; font-size:11px">위경도: {loc['lat']:.4f}, {loc['lon']:.4f}</span>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="loc-info" style="background:#fef3c7; border-color:#f59e0b; color:#92400e;">
          ⚠️ 위치를 감지하지 못했어요. 쿼리에 지역명을 함께 입력해주세요.
        </div>
        """, unsafe_allow_html=True)

    # 채팅 히스토리
    for msg in st.session_state.chat_history:
        css = "user" if msg["role"] == "user" else "bot"
        st.markdown(f'<div class="chat-msg {css}">{msg["content"]}</div>',
                    unsafe_allow_html=True)

    # 추천 결과 카드
    if st.session_state.recommendations:
        st.markdown('<div style="padding:10px 16px; font-size:12px; color:#6b7280; font-weight:600;">📋 추천 결과 (가까운 순)</div>', unsafe_allow_html=True)
        active_facs = st.session_state.active_facilities or []
        for r in st.session_state.recommendations:
            badges_html = ""
            for f in active_facs:
                v = r.get(f"{f} 개방여부")
                if v == "유":
                    badges_html += f'<span class="nv-badge">{f} 개방</span>'
                elif v == "무":
                    badges_html += f'<span class="nv-badge closed">{f} 미개방</span>'
                elif v == "시설없음":
                    badges_html += f'<span class="nv-badge none">{f} 없음</span>'
            dist_html = ""
            if r.get("_distance_km") is not None:
                dist_html = f'<span class="nv-distance">{r["_distance_km"]:.1f}km</span>'
            addr = r.get("loc_road_addr") or r.get("지역") or ""
            st.markdown(f"""
            <div class="nv-card">
              {dist_html}
              <div class="nv-name">{r['학교명']}</div>
              <div class="nv-addr">📍 {addr}</div>
              <div>{badges_html}</div>
            </div>
            """, unsafe_allow_html=True)

    # 입력창
    user_input = st.chat_input("어떤 활동? (예: 농구할 곳)")
    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        with st.spinner("🤔 분석 중..."):
            parsed = parse_query(user_input)
            needed_facs = parsed.get("required_facilities")

            # 위치 우선순위: 쿼리 키워드 > 자동 감지된 위치
            loc_from_text = estimate_from_text(parsed.get("location_hint") or user_input, ALL_SCHOOLS)
            current_loc = loc_from_text or st.session_state.user_loc

            user_xy = (current_loc["lat"], current_loc["lon"]) if current_loc else None
            try:
                rec = get_recommender()
                results = rec.recommend(
                    query=user_input,
                    activity=parsed.get("activity"),
                    required_facilities=needed_facs,
                    location=user_xy,
                    max_distance_km=10.0 if user_xy else 9999,
                    sido_filter=None,  # 위치 좌표로 거리 필터링하므로 시도 제한은 안 함
                    top_n=10,
                )
                st.session_state.recommendations = results
                st.session_state.active_facilities = needed_facs or []
                if loc_from_text:
                    st.session_state.user_loc = loc_from_text

                n = len(results)
                act_txt = parsed.get("activity") or "원하시는 활동"
                loc_txt = (current_loc or {}).get("city", "") or "전국"
                if n > 0:
                    bot_msg = f"<b>{loc_txt}</b> 주변에서 <b>{act_txt}</b>에 적합한 학교 <b>{n}곳</b>을 찾았습니다."
                else:
                    bot_msg = "조건에 맞는 학교를 찾지 못했어요. 다른 활동이나 더 넓은 지역으로 시도해보세요."
                st.session_state.chat_history.append({"role": "bot", "content": bot_msg})
            except Exception as e:
                st.session_state.chat_history.append({
                    "role": "bot",
                    "content": f"오류가 발생했어요: {str(e)[:80]}",
                })
        st.rerun()


# =================== 메인: 풀스크린 지도 (마커 없음) ===================
if st.session_state.user_loc:
    center = (st.session_state.user_loc["lat"], st.session_state.user_loc["lon"])
    zoom = 13
elif st.session_state.recommendations:
    lats = [r["lat"] for r in st.session_state.recommendations if r.get("lat")]
    lons = [r["lon"] for r in st.session_state.recommendations if r.get("lon")]
    center = (sum(lats)/len(lats), sum(lons)/len(lons)) if lats else (36.5, 127.8)
    zoom = 13 if lats else 7
else:
    center = (36.5, 127.8); zoom = 7

fmap = folium.Map(
    location=center, zoom_start=zoom,
    tiles="CartoDB positron",
    control_scale=True,
    prefer_canvas=True,
)

# 사용자 위치
if st.session_state.user_loc:
    loc = st.session_state.user_loc
    folium.Marker(
        [loc["lat"], loc["lon"]],
        icon=folium.Icon(color="red", icon="location-arrow", prefix="fa"),
        popup=f"📍 내 위치 ({loc.get('source','')})",
        tooltip="📍 내 위치",
    ).add_to(fmap)
    folium.Circle(
        location=[loc["lat"], loc["lon"]],
        radius=10000, color="#03c75a", weight=2,
        fill=True, fill_color="#03c75a", fill_opacity=0.05,
    ).add_to(fmap)

# 추천 학교 강조 마커 (검색 결과만)
if st.session_state.recommendations:
    for i, r in enumerate(st.session_state.recommendations, 1):
        if not r.get("lat"):
            continue
        color = "#03c75a" if i <= 3 else "#3b82f6"
        folium.Marker(
            [r["lat"], r["lon"]],
            icon=folium.DivIcon(
                html=f"""<div style="
                    background:{color}; color:white;
                    width:34px; height:34px; border-radius:50%;
                    display:flex; align-items:center; justify-content:center;
                    font-weight:700; font-size:14px;
                    border:3px solid white;
                    box-shadow:0 2px 10px rgba(0,0,0,0.35);
                ">{i}</div>""",
                icon_size=(34, 34), icon_anchor=(17, 17),
            ),
            popup=folium.Popup(
                f'<div style="font-family:Noto Sans KR,sans-serif;min-width:200px">'
                f'<b style="font-size:14px">{r["학교명"]}</b><br>'
                f'<span style="color:#6b7280;font-size:11px">{r.get("loc_road_addr","") or r.get("지역","")}</span>'
                f'</div>',
                max_width=300,
            ),
            tooltip=f"#{i} {r['학교명']}",
        ).add_to(fmap)

st_folium(
    fmap, width=None, height=920,
    returned_objects=[],
    key="main_map",
)
