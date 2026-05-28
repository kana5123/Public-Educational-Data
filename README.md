# 🏫 OPEN-SCHOOL AI

> 공공데이터 기반 학교 유휴시설 개방 가능성 예측 + 방과후 활동공간 매칭 + 예약 서비스

학교마다 보유한 체육관·운동장·강당·교실·시청각실 등을 더 잘 활용하기 위해, 어디가 개방됐고 어디가 수요는 많은데 닫혀있는지 AI로 분석하고, 시민이 자연어로 검색해 바로 예약까지 할 수 있는 통합 플랫폼입니다.

## 🎯 핵심 기능

### Phase 1 — 시민 검색 (실시간)
- 자연어 챗봇 (`"농구할 곳"`, `"강당 빌릴 데"`)
- **LLM → 룰 → 임베딩 zero-shot** 3단 분류 체인으로 어떤 자연어도 시설로 매핑
- 위치 기반 거리 정렬 + Folium 지도 시각화
- **예약 시스템** — 6개 시설 시간 슬롯, 충돌 자동 검사

### Phase 2 — 정책 의사결정 대시보드
- 50,000건 사용 로그 시뮬레이션 (인구 가중치)
- **수요-공급 격차 분석** (시군구 × 시설)
- **ML 우선순위 모델** (XGBoost + SHAP 자연어 사유)
- Top 20 우선 개방 후보 자동 도출

## 🏗️ 아키텍처

```
[사용자 챗봇] → [LLM/임베딩 NLU] → [RAG 검색] → [거리 점수] → [추천]
                                                                ↓
                                                      [SQLite 예약 DB]
                                                                ↓
                                                      [로그 누적 (queries.jsonl)]
                                                                ↓
                            [수요-공급 격차] → [ML 모델 B (XGBoost+SHAP)]
                                                                ↓
                                                  [정책 대시보드]
```

## 📂 디렉토리 구조

```
open-school-ai/
├── backend/                # FastAPI
│   ├── server.py           # API + 라우트
│   ├── db.py               # SQLite 예약 DB
│   └── __init__.py
├── frontend/               # 정적 HTML
│   ├── index.html          # 메인 (지도 + 챗봇 + 예약)
│   └── dashboard.html      # 정책 대시보드
├── scripts/                # 데이터 파이프라인
│   ├── 01_integrate_data.py    # 시설 + 위치 통합
│   ├── 02_eda.py               # 탐색적 분석
│   ├── 10_build_rag_index.py   # BGE-M3 RAG 인덱스
│   ├── 20_simulate_logs.py     # 50k 사용 로그 시뮬
│   ├── 21_demand_supply.py     # 격차 분석
│   ├── 22_priority_ml.py       # ML 모델 B + SHAP
│   ├── recommender.py          # 추천 엔진 코어
│   └── llm_client.py           # 로컬 GGUF LLM
├── data/                   # 원본 + 처리 결과 (대부분 gitignored)
└── outputs/                # 분석 결과 CSV / 시각화
```

## ⚙️ 기술 스택

- **백엔드**: FastAPI, SQLite, Pydantic
- **프론트**: Tailwind CSS, DaisyUI, Alpine.js, Leaflet, Chart.js
- **ML**: XGBoost, scikit-learn, SHAP
- **임베딩**: BGE-M3 (sentence-transformers)
- **LLM**: Qwen2.5-3B-Instruct (GGUF Q4_K_M, llama.cpp)
- **데이터**: 학교알리미 2025 + 학교위치표준데이터

## 🚀 빠른 시작

### 1. 의존성 설치
```bash
python -m pip install -r requirements.txt
# llama-cpp-python (Windows AVX2 호환 wheel)
python -m pip install "llama-cpp-python==0.3.2" --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```

### 2. 원본 데이터 다운로드 (gitignored)
- 학교알리미: `2025년도_학교시설 개방에 관한 사항(초/중/고/특/각/그)_전체.csv`
- 공공데이터포털: `학교별위치정보_202412270000001.xlsx`

→ `open-school-ai/data/raw/`

### 3. LLM 모델 다운로드 (1.84GB, gitignored)
```python
from huggingface_hub import hf_hub_download
hf_hub_download(
    repo_id="bartowski/Qwen2.5-3B-Instruct-GGUF",
    filename="Qwen2.5-3B-Instruct-Q4_K_M.gguf",
    local_dir="open-school-ai/models",
)
```

### 4. 파이프라인 실행 (순서대로)
```bash
cd open-school-ai
python scripts/01_integrate_data.py     # 12,342개 학교 통합
python scripts/02_eda.py                # EDA
python scripts/10_build_rag_index.py    # BGE-M3 임베딩 (~35분, CPU)
python scripts/20_simulate_logs.py      # 50k 가상 로그 (~3초)
python scripts/21_demand_supply.py      # 격차 분석
python scripts/22_priority_ml.py        # ML 모델 + SHAP
```

### 5. 웹앱 실행
```bash
python -m uvicorn backend.server:app --host :: --port 8000
```
브라우저: **http://localhost:8000** (시민) / **http://localhost:8000/dashboard** (정책)

## 📊 결과 미리보기

- **12,342개 전국 학교** 분석 (초/중/고/특/각/기타)
- **22,640개 학교×시설 후보** 식별
- **시도별 개방률 격차 3배** (제주 86% ↔ 광주 28%)
- ML Top 1: 부광고등학교 시청각실 (격차 27.5, 월 검색 55)

## 📜 라이선스

MIT
