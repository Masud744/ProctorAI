import hashlib
import hmac
import os
import sys
import threading
import time
import tkinter as tk

import cv2
import requests
from ultralytics import YOLO

if getattr(sys, "frozen", False):
    BASE_PATH = sys._MEIPASS
else:
    BASE_PATH = os.path.dirname(os.path.abspath(__file__))

sys.path.insert(0, os.path.join(BASE_PATH, "computer_vision"))

from computer_vision.core.pipeline import FrameResult, ProctorPipeline

API_URL = os.getenv("API_URL", "http://localhost:8000/api")
FALLBACK_API_URL = "https://ai-classroom-exam-monitoring.onrender.com/api"
MODEL_BUNDLE_PATH = os.path.join(
    BASE_PATH, "computer_vision", "behavior_analysis", "temporal_fusion_model.joblib"
)


_CLIENT_SALT = os.urandom(32)


def anonymize_subject_id(raw_id: str) -> str:
    """Derive a salted pseudonymous client label from the account UUID."""
    salt = (os.getenv("TELEMETRY_SALT") or "").encode("utf-8") or _CLIENT_SALT
    digest = hmac.new(salt, raw_id.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"stu_{digest[:12]}"


def get_student_credentials():
    result = {
        "subject_id": None,
        "name": None,
        "access_token": None,
        "camera_source": 0,
        "success": False,
    }

    root = tk.Tk()
    root.title("ProctorAI — Login")
    root.geometry("400x380")
    root.configure(bg="#0a0a0f")
    root.resizable(False, False)

    root.update_idletasks()
    x = (root.winfo_screenwidth() // 2) - 200
    y = (root.winfo_screenheight() // 2) - 190
    root.geometry(f"+{x}+{y}")

    tk.Label(root, text="ProctorAI", fg="#00d4ff", bg="#0a0a0f",
             font=("Arial", 14, "bold")).pack(pady=(20, 2))
    tk.Label(root, text="Student Monitoring Login", fg="#666666", bg="#0a0a0f",
             font=("Arial", 10)).pack(pady=(0, 15))

    tk.Label(root, text="EMAIL", fg="#888888", bg="#0a0a0f",
             font=("Arial", 8)).pack(anchor="w", padx=40)
    email_var = tk.StringVar()
    tk.Entry(root, textvariable=email_var, bg="#12121a", fg="white",
             insertbackground="white", relief="flat",
             font=("Arial", 11), width=30).pack(padx=40, pady=(2, 10), ipady=5)

    tk.Label(root, text="PASSWORD", fg="#888888", bg="#0a0a0f",
             font=("Arial", 8)).pack(anchor="w", padx=40)
    pass_var = tk.StringVar()
    pass_entry = tk.Entry(root, textvariable=pass_var, show="*",
                          bg="#12121a", fg="white", insertbackground="white",
                          relief="flat", font=("Arial", 11), width=30)
    pass_entry.pack(padx=40, pady=(2, 10), ipady=5)

    tk.Label(root, text="CAMERA SOURCE (0 for Webcam or IP URL)", fg="#888888", bg="#0a0a0f",
             font=("Arial", 8)).pack(anchor="w", padx=40)
    camera_var = tk.StringVar(value="0")
    camera_entry = tk.Entry(root, textvariable=camera_var,
                            bg="#12121a", fg="white", insertbackground="white",
                            relief="flat", font=("Arial", 10), width=30)
    camera_entry.pack(padx=40, pady=(2, 12), ipady=5)

    msg_label = tk.Label(root, text="", fg="#f87171", bg="#0a0a0f", font=("Arial", 9))
    msg_label.pack()

    def do_login():
        email = email_var.get().strip()
        password = pass_var.get().strip()
        camera = camera_var.get().strip() or "0"
        if not email or not password:
            msg_label.config(text="Please fill all fields", fg="#f87171")
            return
        try:
            msg_label.config(text="Connecting to server...", fg="#00d4ff")
            root.update()

            target_url = f"{API_URL}/auth/login"
            try:
                res = requests.post(target_url, json={"email": email, "password": password}, timeout=3)
            except Exception:
                target_url = f"{FALLBACK_API_URL}/auth/login"
                res = requests.post(target_url, json={"email": email, "password": password}, timeout=25)

            try:
                data = res.json()
            except Exception:
                data = {}
            if res.ok and "user" in data:
                user_obj = data["user"]
                meta = user_obj.get("user_metadata") or {}
                role = (user_obj.get("app_metadata") or {}).get("role") or meta.get("role", "student")
                if role != "student":
                    msg_label.config(text="Only students can use this app", fg="#f87171")
                    return
                raw_uid = str(user_obj.get("id") or email)
                result["subject_id"] = anonymize_subject_id(raw_uid)
                result["name"] = meta.get("full_name", "Student")
                result["access_token"] = data.get("access_token")
                result["camera_source"] = camera
                result["success"] = True
                root.destroy()
            else:
                msg_label.config(text=data.get("detail", "Invalid email or password"), fg="#f87171")
        except requests.exceptions.Timeout:
            msg_label.config(text="Server timeout. Try again.", fg="#f87171")
        except Exception:
            msg_label.config(text="Connection error. Try again.", fg="#f87171")

    tk.Button(root, text="Start Monitoring", command=do_login,
              bg="#00d4ff", fg="black", font=("Arial", 11, "bold"),
              relief="flat", cursor="hand2", width=22, pady=6).pack(pady=8)
    pass_entry.bind("<Return>", lambda e: do_login())
    camera_entry.bind("<Return>", lambda e: do_login())

    root.mainloop()
    return result


class ThreadedCamera:
    def __init__(self, source):
        self.source = source
        self.ret = False
        self.frame = None
        self.stopped = False
        self.lock = threading.Lock()
        self.cap = None
        self._connect()
        self.thread = threading.Thread(target=self.update, daemon=True)
        self.thread.start()

    def _connect(self):
        try:
            if self.cap is not None:
                try:
                    self.cap.release()
                except Exception:
                    pass
            self.cap = cv2.VideoCapture(self.source)
            if isinstance(self.source, str) and self.source.startswith("http"):
                try:
                    self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                except Exception:
                    pass
            return self.cap.isOpened()
        except Exception:
            return False

    def update(self):
        failed_count = 0
        while not self.stopped:
            if self.cap is None or not self.cap.isOpened():
                if not self._connect():
                    time.sleep(1)
                    continue
            ret, frame = self.cap.read()
            if not ret or frame is None:
                failed_count += 1
                if failed_count > 15:
                    self._connect()
                    failed_count = 0
                    time.sleep(0.5)
                else:
                    time.sleep(0.04)
                continue
            failed_count = 0
            with self.lock:
                self.ret = True
                self.frame = frame
            time.sleep(0.005)

    def read(self):
        with self.lock:
            if self.frame is None:
                return False, None
            return self.ret, self.frame.copy()

    def isOpened(self):
        return True

    def release(self):
        self.stopped = True
        if hasattr(self, "thread"):
            self.thread.join(timeout=0.5)
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass


class AsyncPhoneDetector:
    def __init__(self, yolo_path: str) -> None:
        self._lock = threading.Lock()
        self._frame = None
        self._dirty = False
        self._stopped = False
        self.phone_detected = False
        self.phone_boxes: list[tuple[int, int, int, int]] = []
        self.model = None
        self.available = False
        self._thread = None

        if os.path.exists(yolo_path):
            try:
                self.model = YOLO(yolo_path)
                self.available = True
            except Exception:
                self.model = None
                self.available = False

        if self.available:
            self._thread = threading.Thread(target=self._worker, daemon=True)
            self._thread.start()

    def submit_frame(self, frame) -> None:
        if not self.available:
            return
        with self._lock:
            self._frame = frame.copy()
            self._dirty = True

    def get_latest(self) -> tuple[bool, list[tuple[int, int, int, int]]]:
        with self._lock:
            return self.phone_detected, list(self.phone_boxes)

    def _worker(self) -> None:
        while not self._stopped:
            with self._lock:
                if not self._dirty or self._frame is None:
                    frame = None
                else:
                    frame = self._frame.copy()
                    self._dirty = False
            if frame is None or self.model is None:
                time.sleep(0.02)
                continue
            try:
                results = self.model(frame, verbose=False, conf=0.4, imgsz=320)
                detected = False
                boxes: list[tuple[int, int, int, int]] = []
                frame_area = frame.shape[0] * frame.shape[1]
                for r in results:
                    for box in r.boxes:
                        if self.model.names[int(box.cls[0])] == "cell phone":
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            if (x2 - x1) * (y2 - y1) >= frame_area * 0.02:
                                detected = True
                                boxes.append((x1, y1, x2, y2))
                with self._lock:
                    self.phone_detected = detected
                    self.phone_boxes = boxes
            except Exception:
                pass
            time.sleep(0.06)

    def stop(self) -> None:
        self._stopped = True
        if self._thread is not None:
            self._thread.join(timeout=1.0)


def draw_panel(frame, student_name: str, res: FrameResult, fps: float) -> None:
    obs = res.observation
    att = res.assessment.attention_score
    susp = res.assessment.suspicious_score

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (260, frame.shape[0]), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    cv2.putText(frame, "ProctorAI", (10, 28), cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 200, 255), 1)
    cv2.putText(frame, student_name[:28], (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140, 140, 140), 1)
    cal_text = f"Calibrated | {fps:.0f} FPS" if res.baseline.calibrated else f"Calibrating... | {fps:.0f} FPS"
    cal_color = (80, 220, 80) if res.baseline.calibrated else (0, 200, 255)
    cv2.putText(frame, cal_text, (10, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.4, cal_color, 1)
    cv2.line(frame, (10, 74), (248, 74), (60, 60, 60), 1)

    flags = [
        ("Face present", obs.face_present),
        ("Single person", not obs.multiple_faces),
        ("Looking forward", res.looking_forward),
        ("Eyes open", not res.eyes_closed),
        ("Not talking", not res.talking),
        ("No phone", not obs.phone_detected),
        (f"Faces: {obs.face_count}", True),
    ]
    y = 94
    for label, ok in flags:
        color = (80, 220, 80) if ok else (60, 60, 220)
        cv2.putText(frame, f"* {label}", (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, color, 1)
        y += 22

    y += 6
    cv2.putText(frame, f"Attention: {att}", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1)
    y += 16
    cv2.rectangle(frame, (12, y), (248, y + 14), (50, 50, 50), -1)
    cv2.rectangle(frame, (12, y), (12 + int(236 * att / 100), y + 14), (0, 200, 255), -1)
    cv2.rectangle(frame, (12, y), (248, y + 14), (100, 100, 100), 1)

    y += 24
    cv2.putText(frame, f"Suspicious: {susp}", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1)
    y += 16
    bar_color = (60, 60, 220) if susp >= 50 else (80, 220, 80)
    cv2.rectangle(frame, (12, y), (248, y + 14), (50, 50, 50), -1)
    cv2.rectangle(frame, (12, y), (12 + int(236 * susp / 100), y + 14), bar_color, -1)
    cv2.rectangle(frame, (12, y), (248, y + 14), (100, 100, 100), 1)

    if res.assessment.top_risk_drivers:
        top_name = res.assessment.top_risk_drivers[0][0]
        cv2.putText(frame, f"Top: {top_name[:22]}", (12, y + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)


def build_telemetry_payload(
    subject_id: str,
    res: FrameResult,
    fps: float,
) -> dict:
    """Serialize compacted behavioral telemetry with zero PII (no email or real name)."""
    obs = res.observation
    return {
        "student_id": subject_id,
        "attention_score": res.assessment.attention_score,
        "suspicious_score": res.assessment.suspicious_score,
        "phone_detected": bool(obs.phone_detected),
        "talking": bool(res.talking),
        "eyes_closed": bool(res.eyes_closed),
        "looking_forward": bool(res.looking_forward),
        "face_count": int(obs.face_count),
        "multiple_faces": bool(obs.multiple_faces),
        "face_present": bool(obs.face_present),
        "calibration_ready": bool(res.baseline.calibrated),
        "risk_drivers": [k for k, _ in res.assessment.top_risk_drivers],
        "fps": round(fps, 2),
        "head_yaw": round(obs.yaw, 2),
        "head_pitch": round(obs.pitch, 2),
        "perclos": round(res.features.get("perclos", 0.0), 4),
    }


def send_log(
    subject_id: str,
    res: FrameResult,
    fps: float,
    access_token: str | None = None,
) -> None:
    payload = build_telemetry_payload(subject_id, res, fps)
    headers = {"Authorization": f"Bearer {access_token}"} if access_token else {}
    try:
        requests.post(f"{API_URL}/log", json=payload, headers=headers, timeout=3)
    except Exception:
        try:
            requests.post(f"{FALLBACK_API_URL}/log", json=payload, headers=headers, timeout=5)
        except Exception:
            pass


def run_app() -> None:
    creds = get_student_credentials()
    if not creds["success"]:
        return

    subject_id = creds["subject_id"]
    student_name = creds["name"]
    access_token = creds.get("access_token")
    camera_source = creds.get("camera_source", 0)
    if isinstance(camera_source, str) and camera_source.isdigit():
        camera_source = int(camera_source)

    yolo_path = os.path.join(BASE_PATH, "yolov8n.pt")
    phone_detector = AsyncPhoneDetector(yolo_path)
    model_bundle = MODEL_BUNDLE_PATH if os.path.exists(MODEL_BUNDLE_PATH) else None
    pipeline = ProctorPipeline(model_path=model_bundle)

    cap = ThreadedCamera(camera_source)
    window_title = f"ProctorAI - {student_name}"
    try:
        cv2.namedWindow(window_title, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
        cv2.resizeWindow(window_title, 640, 360)
    except Exception:
        try:
            cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window_title, 640, 360)
        except Exception:
            pass

    last_log_time = time.time()
    prev_t = time.perf_counter()
    fps_ema = 30.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(0.005)
                continue

            h_orig, w_orig = frame.shape[:2]
            if w_orig > 640:
                new_h = int(h_orig * (640.0 / w_orig))
                frame = cv2.resize(frame, (640, new_h), interpolation=cv2.INTER_LINEAR)

            phone_detector.submit_frame(frame)
            phone_detected, phone_boxes = phone_detector.get_latest()

            now = time.perf_counter()
            dt = max(now - prev_t, 1e-4)
            prev_t = now
            fps_ema = 0.85 * fps_ema + 0.15 * (1.0 / dt)

            res = pipeline.process_frame(
                frame,
                timestamp=time.time(),
                phone_detected=phone_detected,
                phone_boxes=phone_boxes,
            )

            for (bx, by, bw, bh) in res.face_boxes:
                cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (0, 200, 255), 2)
            for (x1, y1, x2, y2) in res.observation.phone_boxes:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 220), 2)
                cv2.putText(frame, "PHONE", (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 220), 2)

            if time.time() - last_log_time >= 5.0:
                threading.Thread(
                    target=send_log,
                    args=(subject_id, res, fps_ema, access_token),
                    daemon=True,
                ).start()
                last_log_time = time.time()

            draw_panel(frame, student_name, res, fps_ema)
            if res.assessment.suspicious_score >= 50:
                cv2.rectangle(frame, (260, 0), (frame.shape[1], 36), (0, 0, 180), -1)
                cv2.putText(
                    frame, "SUSPICIOUS BEHAVIOR DETECTED", (268, 24),
                    cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1,
                )

            cv2.imshow(window_title, frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break
    finally:
        phone_detector.stop()
        pipeline.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_app()
