from fastapi import APIRouter

from backend.database import supabase
from backend.models import MonitoringLog

router = APIRouter()

CORE_LOG_FIELDS = {
    "student_id",
    "student_name",
    "attention_score",
    "suspicious_score",
    "phone_detected",
    "talking",
    "eyes_closed",
    "looking_forward",
    "face_count",
    "multiple_faces",
    "face_present",
}


def extract_db_log_payload(log: MonitoringLog) -> dict:
    raw = log.model_dump() if hasattr(log, "model_dump") else log.dict()
    return {k: raw[k] for k in CORE_LOG_FIELDS if k in raw}


@router.post("/log")
def save_log(log: MonitoringLog):
    data = extract_db_log_payload(log)
    response = supabase.table("monitoring_logs").insert(data).execute()

    if log.suspicious_score >= 50:
        alert_data = {
            "alert_type": "high_suspicious",
            "suspicious_score": log.suspicious_score,
            "description": build_alert_description(log),
        }
        supabase.table("alerts").insert(alert_data).execute()

    return {"status": "saved", "data": response.data}


def build_alert_description(log: MonitoringLog) -> str:
    reasons = []
    if log.phone_detected:
        reasons.append("Phone detected")
    if not log.looking_forward:
        reasons.append("Not looking forward")
    if log.talking:
        reasons.append("Talking")
    if log.eyes_closed:
        reasons.append("Eyes closed")
    if log.multiple_faces:
        reasons.append("Multiple faces")
    if not log.face_present:
        reasons.append("No face detected")

    summary = ", ".join(reasons) if reasons else "Suspicious behavior"
    student = log.student_name or log.student_id
    if log.risk_drivers:
        drivers = ", ".join(log.risk_drivers[:3])
        return f"{student}: {summary} (drivers: {drivers})"
    return f"{student}: {summary}"


def fetch_all_logs_paginated(student_id: str = None, max_rows: int = 10000):
    all_data = []
    batch_size = 1000
    offset = 0
    while offset < max_rows:
        query = supabase.table("monitoring_logs").select("*")
        if student_id:
            query = query.eq("student_id", student_id)
        query = query.order("created_at", desc=True).range(offset, offset + batch_size - 1)
        res = query.execute()
        if not res.data:
            break
        all_data.extend(res.data)
        if len(res.data) < batch_size:
            break
        offset += batch_size
    return all_data


@router.get("/logs/{student_id}")
def get_logs(student_id: str):
    data = fetch_all_logs_paginated(student_id=student_id)
    return {"logs": data}


@router.get("/logs")
def get_all_logs():
    data = fetch_all_logs_paginated()
    return {"logs": data}


@router.get("/alerts")
def get_alerts():
    response = (
        supabase.table("alerts")
        .select("*")
        .order("created_at", desc=True)
        .limit(200)
        .execute()
    )
    return {"alerts": response.data}


@router.get("/students")
def get_students():
    all_rows = []
    batch_size = 1000
    offset = 0
    while offset < 10000:
        res = (
            supabase.table("monitoring_logs")
            .select("student_id, student_name")
            .order("created_at", desc=True)
            .range(offset, offset + batch_size - 1)
            .execute()
        )
        if not res.data:
            break
        all_rows.extend(res.data)
        if len(res.data) < batch_size:
            break
        offset += batch_size

    seen = {}
    for r in all_rows:
        sid = r.get("student_id")
        if sid and sid not in seen:
            seen[sid] = r.get("student_name") or sid
    students = [{"id": k, "name": v} for k, v in seen.items()]
    return {"students": students}
