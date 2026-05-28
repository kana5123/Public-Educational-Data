"""
SQLite 예약 DB
- 학교 × 시설 × 시간 단위
- 시간 충돌 자동 검사
"""
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

BASE = Path(__file__).resolve().parents[1]
DB_PATH = BASE / "data" / "reservations.db"
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

_lock = threading.Lock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS reservations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    school_name TEXT NOT NULL,
    school_address TEXT,
    facility TEXT NOT NULL,
    user_name TEXT NOT NULL,
    user_phone TEXT,
    party_size INTEGER DEFAULT 1,
    purpose TEXT,
    start_time TEXT NOT NULL,  -- ISO 8601
    end_time TEXT NOT NULL,
    status TEXT DEFAULT 'confirmed',  -- confirmed / canceled
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    session_id TEXT
);
CREATE INDEX IF NOT EXISTS idx_sft ON reservations(school_name, facility, start_time, end_time);
CREATE INDEX IF NOT EXISTS idx_status ON reservations(status);
"""


def _conn():
    c = sqlite3.connect(str(DB_PATH), check_same_thread=False, isolation_level=None)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA journal_mode = WAL")
    return c


@contextmanager
def get_db():
    with _lock:
        c = _conn()
        try:
            yield c
        finally:
            c.close()


def init():
    with get_db() as c:
        c.executescript(SCHEMA)


def check_conflict(c, school_name: str, facility: str,
                   start_time: str, end_time: str,
                   exclude_id: Optional[int] = None):
    """충돌 검사: (start<other_end) AND (end>other_start) AND confirmed"""
    sql = """
        SELECT id, user_name, start_time, end_time
        FROM reservations
        WHERE school_name = ? AND facility = ?
          AND status = 'confirmed'
          AND start_time < ?
          AND end_time > ?
    """
    params = [school_name, facility, end_time, start_time]
    if exclude_id is not None:
        sql += " AND id <> ?"
        params.append(exclude_id)
    return c.execute(sql, params).fetchall()


def create_reservation(*, school_name: str, facility: str,
                       user_name: str, start_time: str, end_time: str,
                       school_address: str = "", user_phone: str = "",
                       party_size: int = 1, purpose: str = "",
                       session_id: str = "") -> dict:
    """예약 생성 (충돌 시 raise)"""
    # 시간 검증
    try:
        st = datetime.fromisoformat(start_time)
        et = datetime.fromisoformat(end_time)
    except ValueError as e:
        raise ValueError(f"잘못된 시간 형식: {e}")
    if et <= st:
        raise ValueError("종료시간이 시작시간보다 빠르거나 같습니다.")
    if et - st > timedelta(hours=8):
        raise ValueError("최대 8시간까지만 예약 가능합니다.")
    if st < datetime.now() - timedelta(minutes=5):
        raise ValueError("과거 시간은 예약할 수 없습니다.")

    with get_db() as c:
        conflicts = check_conflict(c, school_name, facility, start_time, end_time)
        if conflicts:
            other = conflicts[0]
            raise ConflictError(
                f"해당 시간에 이미 예약이 있습니다: "
                f"{other['user_name']}님 {other['start_time'][11:16]}~{other['end_time'][11:16]}"
            )
        cur = c.execute("""
            INSERT INTO reservations (school_name, school_address, facility, user_name, user_phone,
                                      party_size, purpose, start_time, end_time, session_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (school_name, school_address, facility, user_name, user_phone,
              party_size, purpose, start_time, end_time, session_id))
        return get_reservation(cur.lastrowid)


def get_reservation(rid: int):
    with get_db() as c:
        r = c.execute("SELECT * FROM reservations WHERE id = ?", (rid,)).fetchone()
        return dict(r) if r else None


def list_reservations(school_name: Optional[str] = None,
                      facility: Optional[str] = None,
                      date: Optional[str] = None,  # YYYY-MM-DD
                      status: str = "confirmed",
                      limit: int = 200):
    """예약 목록 조회"""
    sql = "SELECT * FROM reservations WHERE status = ?"
    params = [status]
    if school_name:
        sql += " AND school_name = ?"; params.append(school_name)
    if facility:
        sql += " AND facility = ?"; params.append(facility)
    if date:
        # 해당 날짜와 겹치는 예약 (start_time prefix 매칭)
        sql += " AND start_time LIKE ?"; params.append(f"{date}%")
    sql += " ORDER BY start_time ASC LIMIT ?"
    params.append(limit)
    with get_db() as c:
        return [dict(r) for r in c.execute(sql, params).fetchall()]


def cancel_reservation(rid: int) -> bool:
    with get_db() as c:
        cur = c.execute(
            "UPDATE reservations SET status = 'canceled' WHERE id = ? AND status = 'confirmed'",
            (rid,)
        )
        return cur.rowcount > 0


def get_availability(school_name: str, facility: str, date: str,
                     open_hour: int = 9, close_hour: int = 22,
                     slot_hours: int = 1) -> list[dict]:
    """해당 날짜의 시간 슬롯 가용성 반환
    각 슬롯에 대해 {start, end, available, reservation}"""
    slots = []
    base_date = datetime.fromisoformat(date + "T00:00:00")
    # 기존 예약 조회
    existing = list_reservations(school_name, facility, date)

    for h in range(open_hour, close_hour, slot_hours):
        s_dt = base_date.replace(hour=h)
        e_dt = base_date.replace(hour=h + slot_hours) if h + slot_hours <= 24 else base_date.replace(hour=23, minute=59)
        s_iso = s_dt.isoformat()
        e_iso = e_dt.isoformat()
        # 이 슬롯과 겹치는 예약 찾기
        conflict = None
        for r in existing:
            if r["start_time"] < e_iso and r["end_time"] > s_iso:
                conflict = r
                break
        slots.append({
            "start": s_iso,
            "end": e_iso,
            "hour_label": f"{h:02d}:00",
            "available": conflict is None and s_dt >= datetime.now(),
            "reserved_by": conflict["user_name"] if conflict else None,
            "reservation_id": conflict["id"] if conflict else None,
        })
    return slots


def stats() -> dict:
    """예약 통계 (대시보드용)"""
    with get_db() as c:
        total = c.execute("SELECT COUNT(*) AS n FROM reservations WHERE status='confirmed'").fetchone()["n"]
        by_facility = {r["facility"]: r["n"] for r in c.execute(
            "SELECT facility, COUNT(*) AS n FROM reservations WHERE status='confirmed' GROUP BY facility ORDER BY n DESC"
        ).fetchall()}
        top_schools = [{"school": r["school_name"], "n": r["n"]} for r in c.execute(
            "SELECT school_name, COUNT(*) AS n FROM reservations WHERE status='confirmed' GROUP BY school_name ORDER BY n DESC LIMIT 20"
        ).fetchall()]
        return {"total": total, "by_facility": by_facility, "top_schools": top_schools}


class ConflictError(Exception):
    """예약 시간 충돌"""


# 모듈 import 시 초기화
init()
