from fastapi import APIRouter, Depends, HTTPException

from backend.auth_deps import AuthenticatedUser, get_current_user, require_teacher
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


def extract_db_log_payload(log: MonitoringLog, pseudonym_id: str | None = None) -> dict:
    raw = log.model_dump() if hasattr(log, "model_dump") else log.dict()
    payload = {k: raw[k] for k in CORE_LOG_FIELDS if k in raw}
    if pseudonym_id is not None:
        # Enforce pseudonymous ID and drop free-text PII before persisting telemetry.
        payload["student_id"] = pseudonym_id
        payload["student_name"] = None
    return payload


@router.post("/log")
def save_log(
    log: MonitoringLog,
    user: AuthenticatedUser = Depends(get_current_user),
):
    data = extract_db_log_payload(log, pseudonym_id=user.pseudonym_id)
    response = supabase.table("monitoring_logs").insert(data).execute()

    if log.suspicious_score >= 50:
        alert_data = {
            "alert_type": "high_suspicious",
            "suspicious_score": log.suspicious_score,
            "description": build_alert_description(log, pseudonym_id=user.pseudonym_id),
        }
        supabase.table("alerts").insert(alert_data).execute()

    return {"status": "saved", "data": response.data}


def build_alert_description(log: MonitoringLog, pseudonym_id: str | None = None) -> str:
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
    subject_label = pseudonym_id or log.student_id
    if log.risk_drivers:
        drivers = ", ".join(log.risk_drivers[:3])
        return f"{subject_label}: {summary} (drivers: {drivers})"
    return f"{subject_label}: {summary}"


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


@router.get("/logs/me")
def get_my_logs(user: AuthenticatedUser = Depends(get_current_user)):
    data = fetch_all_logs_paginated(student_id=user.pseudonym_id)
    return {"logs": data, "pseudonym_id": user.pseudonym_id}


@router.get("/logs/{student_id}")
def get_logs(
    student_id: str,
    user: AuthenticatedUser = Depends(get_current_user),
):
    if user.role != "teacher" and student_id != user.pseudonym_id:
        raise HTTPException(status_code=403, detail="Not authorized to view another student's logs")
    data = fetch_all_logs_paginated(student_id=student_id)
    return {"logs": data}


@router.get("/logs")
def get_all_logs(_teacher: AuthenticatedUser = Depends(require_teacher)):
    data = fetch_all_logs_paginated()
    return {"logs": data}


@router.get("/alerts")
def get_alerts(_teacher: AuthenticatedUser = Depends(require_teacher)):
    response = (
        supabase.table("alerts")
        .select("*")
        .order("created_at", desc=True)
        .limit(200)
        .execute()
    )
    return {"alerts": response.data}


@router.get("/students")
def get_students(_teacher: AuthenticatedUser = Depends(require_teacher)):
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
            seen[sid] = sid
    students = [{"id": k, "name": v} for k, v in seen.items()]
    return {"students": students}
