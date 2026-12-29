from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator


class Database:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._transaction() as conn:
            conn.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS students (
                    student_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL DEFAULT '',
                    roll_number TEXT UNIQUE,
                    department TEXT NOT NULL DEFAULT ''
                );
                CREATE TABLE IF NOT EXISTS attendance (
                    attendance_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id TEXT NOT NULL REFERENCES students(student_id),
                    roll_number TEXT,
                    attendance_date TEXT NOT NULL,
                    attendance_time TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'present',
                    recognition_confidence REAL NOT NULL,
                    UNIQUE(student_id, attendance_date)
                );
            """)

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        conn = self.connect()
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def upsert_student(self, student_id: str, name: str, roll_number: str | None, department: str) -> None:
        clean_roll = roll_number.strip() if roll_number else None
        if clean_roll == "":
            clean_roll = None
        with self._transaction() as conn:
            conn.execute("""INSERT INTO students(student_id,name,roll_number,department) VALUES(?,?,?,?)
                ON CONFLICT(student_id) DO UPDATE SET name=excluded.name, roll_number=excluded.roll_number, department=excluded.department""",
                (student_id, name, clean_roll, department))

    def list_students(self) -> list[dict[str, Any]]:
        with self._transaction() as conn:
            return [dict(row) for row in conn.execute("SELECT student_id AS studentId,name,roll_number AS rollNumber,department FROM students ORDER BY name")]

    def get_student(self, student_id: str) -> dict[str, Any] | None:
        with self._transaction() as conn:
            row = conn.execute("SELECT student_id AS studentId,name,roll_number AS rollNumber,department FROM students WHERE student_id=?", (student_id,)).fetchone()
            return dict(row) if row else None

    def mark_attendance(self, student_id: str, confidence: float) -> dict[str, Any]:
        now = datetime.now().astimezone()
        day = now.date().isoformat()
        stamp = now.isoformat(timespec="seconds")
        with self._transaction() as conn:
            student = conn.execute("SELECT student_id,roll_number FROM students WHERE student_id=?", (student_id,)).fetchone()
            if not student:
                raise ValueError("Recognized student is not registered in the database.")
            cursor = conn.execute("""INSERT OR IGNORE INTO attendance(student_id,roll_number,attendance_date,attendance_time,timestamp,status,recognition_confidence)
                VALUES(?,?,?,?,?,'present',?)""", (student_id, student["roll_number"], day, now.strftime("%H:%M:%S"), stamp, confidence))
            created = cursor.rowcount == 1
            row = conn.execute("SELECT attendance_id,student_id,roll_number,attendance_date,attendance_time,timestamp,status,recognition_confidence FROM attendance WHERE student_id=? AND attendance_date=?", (student_id, day)).fetchone()
            return {"marked": created, "alreadyMarked": not created, **dict(row)}

    def attendance_for_date(self, day: str) -> list[dict[str, Any]]:
        with self._transaction() as conn:
            rows = conn.execute("""SELECT a.attendance_id AS attendanceId,a.student_id AS studentId,s.name,a.roll_number AS rollNumber,s.department,
                a.attendance_date AS date,a.attendance_time AS time,a.timestamp,a.status,a.recognition_confidence AS recognitionConfidence
                FROM attendance a JOIN students s USING(student_id) WHERE a.attendance_date=? ORDER BY a.attendance_time DESC""", (day,))
            return [dict(row) for row in rows]

    def student_attendance(self, student_id: str) -> list[dict[str, Any]]:
        with self._transaction() as conn:
            rows = conn.execute("SELECT attendance_date AS date,attendance_time AS time,timestamp,status,recognition_confidence AS recognitionConfidence FROM attendance WHERE student_id=? ORDER BY attendance_date DESC", (student_id,))
            return [dict(row) for row in rows]

    def attendance_stats(self, day: str) -> dict[str, Any]:
        with self._transaction() as conn:
            total = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
            present = conn.execute("SELECT COUNT(*) FROM attendance WHERE attendance_date=?", (day,)).fetchone()[0]
            return {"date": day, "totalStudents": total, "present": present, "absent": max(0, total - present)}
