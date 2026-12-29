from __future__ import annotations

from datetime import date

from flask import Flask, jsonify, request, send_from_directory
from werkzeug.exceptions import BadRequest

from config import Config
from database import Database
from services.face_recognition import FaceRecognitionService, RecognitionUnavailable

app = Flask(__name__, static_folder="static", static_url_path="")
app.config.from_object(Config)
db = Database(Config.DATABASE_PATH)
recognizer = FaceRecognitionService(Config)


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/favicon.ico")
def favicon():
    return ("", 204)


@app.get("/api/health")
def health():
    ready = recognizer.ready
    message = "Ready" if ready and recognizer.status_message.startswith("Recognition models") else recognizer.status_message
    return jsonify({"ok": True, "recognitionReady": ready, "message": message})


@app.get("/api/students")
def students():
    return jsonify(db.list_students())


@app.post("/api/students")
def register_student():
    required = ("studentId", "name", "rollNumber", "department")
    values = {key: (request.form.get(key) or "").strip() for key in required}
    if not all(values.values()) or any(len(value) > 120 for value in values.values()):
        return jsonify(error="Provide studentId, name, rollNumber, and department (up to 120 characters each)."), 400
    uploaded = request.files.get("image")
    if uploaded is None or not uploaded.mimetype or not uploaded.mimetype.startswith("image/"):
        return jsonify(error="Provide one enrollment image in the 'image' field."), 400
    raw = uploaded.read(Config.MAX_FRAME_BYTES + 1)
    if not raw or len(raw) > Config.MAX_FRAME_BYTES:
        return jsonify(error="Enrollment image is empty or exceeds the size limit."), 413
    try:
        embedding = recognizer.embed_one_face(raw)
        db.upsert_student(values["studentId"], values["name"], values["rollNumber"], values["department"])
        recognizer.store_enrollment(values["studentId"], embedding)
    except RecognitionUnavailable as exc:
        return jsonify(error=str(exc), code="recognition_unavailable"), 503
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    except Exception:
        app.logger.exception("Student enrollment failed")
        return jsonify(error="Student could not be enrolled. Check for duplicate student IDs or roll numbers."), 409
    return jsonify({"student": db.get_student(values["studentId"]), "enrolled": True}), 201


@app.post("/api/recognize")
def recognize():
    if "image" not in request.files:
        return jsonify(error="Send one webcam frame in the 'image' field."), 400
    uploaded = request.files["image"]
    if not uploaded.mimetype or not uploaded.mimetype.startswith("image/"):
        return jsonify(error="The uploaded frame must be an image."), 400
    frame = uploaded.read(Config.MAX_FRAME_BYTES + 1)
    if not frame or len(frame) > Config.MAX_FRAME_BYTES:
        return jsonify(error="Frame is empty or exceeds the size limit."), 413
    try:
        result = recognizer.recognize(frame)
    except RecognitionUnavailable as exc:
        return jsonify(error=str(exc), code="recognition_unavailable"), 503
    if result["status"] != "recognized":
        return jsonify(result)

    student = db.get_student(result["studentId"])
    if student is None:
        app.logger.error("Embedding references missing student id %s", result["studentId"])
        return jsonify(error="Recognized identity has no student record; rebuild the dataset index."), 503
    try:
        attendance = db.mark_attendance(student["studentId"], result["confidence"])
    except ValueError as exc:
        return jsonify(error=str(exc)), 409
    return jsonify({**result, "student": student, "attendance": attendance})


@app.get("/api/attendance/today")
def today_attendance():
    return jsonify(db.attendance_for_date(date.today().isoformat()))


@app.get("/api/students/<student_id>/attendance")
def student_attendance(student_id: str):
    return jsonify(db.student_attendance(student_id))


@app.get("/api/attendance/stats")
def attendance_stats():
    return jsonify(db.attendance_stats(date.today().isoformat()))


@app.errorhandler(BadRequest)
def bad_request(error):
    return jsonify(error="Invalid request."), 400


@app.errorhandler(Exception)
def unhandled_error(error):
    app.logger.exception("Unhandled request error")
    return jsonify(error="The request could not be completed."), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=Config.PORT, debug=False)
