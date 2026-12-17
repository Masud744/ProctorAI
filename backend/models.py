from typing import Optional

from pydantic import BaseModel


class MonitoringLog(BaseModel):
    student_id: str
    student_name: Optional[str] = None
    attention_score: int
    suspicious_score: int
    phone_detected: bool
    talking: bool
    eyes_closed: bool
    looking_forward: bool
    face_count: int
    multiple_faces: bool
    face_present: bool

    # Optional enriched telemetry (not required by legacy Supabase schema)
    calibration_ready: Optional[bool] = None
    risk_drivers: Optional[list[str]] = None
    fps: Optional[float] = None
    head_yaw: Optional[float] = None
    head_pitch: Optional[float] = None
    perclos: Optional[float] = None
