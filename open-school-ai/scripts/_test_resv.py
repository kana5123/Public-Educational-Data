import requests
B = "http://localhost:8000"

print("=== /api/availability/batch ===")
r = requests.get(B + "/api/availability/batch", params={"school":"한성여자고등학교","date":"2026-05-28"})
d = r.json()
for k, v in d["facilities"].items():
    print(f"  {k}: state={v['state']}, slots={len(v['slots'])}")

print("\n=== 예약 생성 ===")
r = requests.post(B+"/api/reservations", json={
    "school_name":"한성여자고등학교","facility":"체육관","user_name":"테스트",
    "party_size":5,"purpose":"농구",
    "start_time":"2026-05-28T14:00:00","end_time":"2026-05-28T16:00:00"
})
print(f"  status={r.status_code}, body={r.json()}")

print("\n=== 동일 시간 충돌 (409 예상) ===")
r = requests.post(B+"/api/reservations", json={
    "school_name":"한성여자고등학교","facility":"체육관","user_name":"다른사람",
    "start_time":"2026-05-28T15:00:00","end_time":"2026-05-28T17:00:00"
})
print(f"  status={r.status_code}, body={r.json()}")

print("\n=== 가용 시간 다시 (예약된 시간 표시 확인) ===")
r = requests.get(B+"/api/availability/batch", params={"school":"한성여자고등학교","date":"2026-05-28"})
slots = r.json()["facilities"]["체육관"]["slots"]
for s in slots[3:9]:
    print(f"  {s['hour_label']} available={s['available']} reserved_by={s['reserved_by']}")
