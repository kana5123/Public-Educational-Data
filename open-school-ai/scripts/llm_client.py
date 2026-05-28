"""
LLM 클라이언트 (로컬 GGUF 추론, llama-cpp-python)
- parse_query(): 자연어 → 구조화 JSON
- explain(): 추천 결과 → 자연어 설명

모델: Qwen2.5-3B-Instruct GGUF Q4_K_M (약 2GB)
- CPU 추론, RAM 약 4GB
- 첫 로드 5~10초, 이후 응답 3~5초

환경변수로 모델 경로 변경 가능:
    LLM_MODEL_PATH=...
"""
import json
import re
import os
from pathlib import Path
from typing import Optional

BASE = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = BASE / "models" / "Qwen2.5-3B-Instruct-Q4_K_M.gguf"
LLM_MODEL_PATH = os.getenv("LLM_MODEL_PATH", str(DEFAULT_MODEL))
N_THREADS = int(os.getenv("LLM_N_THREADS", "4"))  # CPU 스레드
N_CTX = int(os.getenv("LLM_N_CTX", "4096"))       # 컨텍스트
N_GPU_LAYERS = int(os.getenv("LLM_N_GPU_LAYERS", "0"))  # CPU 모드

_llm = None  # 싱글톤 캐시

def get_llm():
    """모델 첫 호출 시 로드 (싱글톤)"""
    global _llm
    if _llm is None:
        from llama_cpp import Llama
        if not Path(LLM_MODEL_PATH).exists():
            raise FileNotFoundError(
                f"모델 파일 없음: {LLM_MODEL_PATH}\n"
                "다운로드: huggingface_hub.hf_hub_download(repo_id='bartowski/Qwen2.5-3B-Instruct-GGUF', "
                "filename='Qwen2.5-3B-Instruct-Q4_K_M.gguf')"
            )
        print(f"[LLM] 로드 중: {LLM_MODEL_PATH}")
        _llm = Llama(
            model_path=LLM_MODEL_PATH,
            n_ctx=N_CTX,
            n_threads=N_THREADS,
            n_gpu_layers=N_GPU_LAYERS,
            verbose=False,
            chat_format="chatml",  # Qwen2.5는 chatml
        )
        print(f"[LLM] 준비 완료")
    return _llm


def chat(messages, temperature: float = 0.2, max_tokens: int = 512,
         response_format: Optional[dict] = None) -> str:
    """OpenAI 호환 chat 호출 (로컬)"""
    llm = get_llm()
    kwargs = dict(
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    if response_format:
        kwargs["response_format"] = response_format
    resp = llm.create_chat_completion(**kwargs)
    return resp["choices"][0]["message"]["content"]


SYSTEM_PARSER = """당신은 학교시설 추천 서비스의 쿼리 분석기입니다.
사용자의 자연어 요청을 JSON으로 구조화하세요.

스키마:
{
  "activity": 활동(농구, 공부, 회의 등) 또는 null,
  "required_facilities": [필요 시설 배열 from: 체육관, 체육장, 강당, 일반교과교실, 특별교실, 시청각실],
  "party_size": 사용 인원 정수 또는 null,
  "duration_hours": 사용 시간(시간 단위 숫자) 또는 null,
  "preferred_time": 선호 시간대 문자열 또는 null,
  "location_hint": 위치 힌트(동/구/시 이름) 또는 null,
  "sido_filter": 시도 필터(서울/부산 등) 또는 null
}

반드시 JSON만 출력하세요. 다른 설명 없이."""

EXAMPLES_PARSER = [
    {"role": "user", "content": "농구하려고 하는데 5명이고 1~2시간 정도 쓸 거야. 어디로 가야할까?"},
    {"role": "assistant", "content": '{"activity":"농구","required_facilities":["체육관","체육장"],"party_size":5,"duration_hours":1.5,"preferred_time":null,"location_hint":null,"sido_filter":null}'},
    {"role": "user", "content": "방과후에 우리 동네에서 친구들이랑 공부할 만한 곳 알려줘. 강남구 살아."},
    {"role": "assistant", "content": '{"activity":"공부","required_facilities":["일반교과교실","특별교실"],"party_size":null,"duration_hours":null,"preferred_time":"방과후","location_hint":"강남구","sido_filter":"서울"}'},
]


def parse_query(user_text: str) -> dict:
    """자연어 → 구조화 JSON"""
    messages = [{"role": "system", "content": SYSTEM_PARSER}] + EXAMPLES_PARSER + \
               [{"role": "user", "content": user_text}]
    try:
        resp = chat(messages, temperature=0.0, max_tokens=300,
                    response_format={"type": "json_object"})
    except Exception:
        resp = chat(messages, temperature=0.0, max_tokens=300)
    m = re.search(r"\{.*\}", resp, re.DOTALL)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}


SYSTEM_EXPLAIN = """당신은 학교시설 개방 추천 서비스의 설명 도우미입니다.
사용자 요청과 추천된 학교 1곳에 대해, 왜 이 학교가 추천되었는지 자연스러운 한국어로 2~3문장 설명하세요.
- 거리, 개방 시설, 학교 특성, 적합성을 균형있게 언급
- 단정적이고 친절한 어조
- 표나 목록 없이 문장으로만"""


def explain(user_query: dict, school: dict, reasons: list[str]) -> str:
    """추천 결과 → 자연어 설명"""
    dist_str = ""
    if school.get('_distance_km') is not None:
        dist_str = f"\n- 거리: {school['_distance_km']:.1f}km"
    user = f"""사용자 요청: {json.dumps(user_query, ensure_ascii=False)}

추천 학교:
- 이름: {school.get('학교명')}
- 학교급: {school.get('학교급')}
- 위치: {school.get('지역')}{dist_str}
- 점수: {school.get('_score'):.2f}

근거:
{chr(10).join(f'- {r}' for r in reasons)}

위 정보를 바탕으로 추천 이유를 2~3문장으로 자연스럽게 설명해주세요."""
    messages = [
        {"role": "system", "content": SYSTEM_EXPLAIN},
        {"role": "user", "content": user},
    ]
    return chat(messages, temperature=0.4, max_tokens=300).strip()


def ping() -> bool:
    """모델 파일 존재 확인 (loaded 여부와 무관)"""
    return Path(LLM_MODEL_PATH).exists()


def is_loaded() -> bool:
    return _llm is not None


if __name__ == "__main__":
    print(f"모델 경로: {LLM_MODEL_PATH}")
    print(f"파일 존재: {ping()}")
    if ping():
        print("\n[parse_query 테스트]")
        result = parse_query("농구하려고 하는데 5명이고 1~2시간 정도 쓸 거야 강남구에서")
        print(json.dumps(result, ensure_ascii=False, indent=2))
