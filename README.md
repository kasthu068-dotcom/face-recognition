# Student Attendance

A local Flask attendance app using OpenCV YuNet face detection and pretrained SFace embeddings. It keeps the original images in `datasets/`, keeps generated biometric embeddings and SQLite data in ignored `data/`, and never stores submitted camera frames.

## Important dataset setup

The project contains 11 original JPEGs in `datasets/`, but they are flat, generically named files with no student identity/roll/department mapping. The application cannot determine who is in them or safely invent identities. Fill every row in `datasets/students.csv` using verified student details; repeated rows with the same `student_id` allow multiple reference photos per student. The processor requires exactly one detectable face per photo. It never modifies original JPEGs.

Alternatively, enroll a single image through `POST /api/students` (multipart fields `studentId`, `name`, `rollNumber`, `department`, and `image`). Enrollment creates a face embedding in local storage and a student database record. Restrict access to this local service.

## Windows setup

From the project directory, create and activate a virtual environment, then install dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Fetch the official OpenCV Zoo YuNet and SFace ONNX model files:

```powershell
python scripts\fetch_models.py
```

After completing the dataset CSV, generate the local embedding index and sync student records into SQLite:

```powershell
python scripts\process_dataset.py
```

Start the site:

```powershell
python app.py
```

Open http://127.0.0.1:5000. Camera access is permitted on localhost. Use Start camera or Scan face and grant permission. Keep the service bound to localhost; it has no authentication and is not designed for public/network exposure.

## API

- `GET /api/health`
- `GET /api/students`
- `POST /api/students` (multipart enrollment)
- `POST /api/recognize` (multipart field `image`; records attendance only after a match)
- `GET /api/attendance/today`
- `GET /api/students/<student_id>/attendance`
- `GET /api/attendance/stats`

SQLite enforces one attendance record per student per local calendar day. A repeat successful scan returns the existing record and does not create another.

## Accuracy and privacy notes

A face match is not proof of liveness. This baseline does not provide dependable anti-spoofing, demographic-bias validation, or a calibrated institutional threshold. Do not rely on it for consequential decisions until it has been tested with consent, representative enrollment images, an alternative check-in method, and human oversight. The displayed similarity is not exposed to the UI; the API stores it internally for audit. Biometric reference embeddings remain on the host filesystem and are sensitive data. Apply access controls, retention limits, backups, and applicable consent/privacy requirements.

The included photos have not been used or interpreted to assign identities. The project is not fully operational for recognition until valid identity mappings or explicit enrollments and model files are provided.
