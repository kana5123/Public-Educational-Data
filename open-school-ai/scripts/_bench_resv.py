"""예약 batch API 성능 측정"""
import requests, time
B = "http://localhost:8000"

# 워밍업 (school_index 캐시 생성)
print("warming up...")
requests.get(B + "/api/availability/batch", params={"school":"한성여자고등학교","date":"2026-05-28"})

# 5회 측정
times = []
for i in range(5):
    t0 = time.time()
    r = requests.get(B + "/api/availability/batch", params={"school":"한성여자고등학교","date":"2026-05-28"})
    dt = (time.time() - t0) * 1000
    times.append(dt)
    print(f"  trial {i+1}: {dt:.1f}ms (status={r.status_code})")

print(f"\n평균: {sum(times)/len(times):.1f}ms")
print(f"최소: {min(times):.1f}ms, 최대: {max(times):.1f}ms")

# 다른 학교들
print("\n다양한 학교 테스트:")
for school in ["용산고등학교", "솔샘고등학교", "신광초등학교"]:
    t0 = time.time()
    r = requests.get(B + "/api/availability/batch", params={"school":school,"date":"2026-05-28"})
    print(f"  {school}: {(time.time()-t0)*1000:.1f}ms (status={r.status_code})")
