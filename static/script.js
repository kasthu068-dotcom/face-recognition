const video = document.querySelector('#video');
const view = document.querySelector('#cameraView');
const placeholder = document.querySelector('#cameraPlaceholder');
const cameraLive = document.querySelector('#cameraLive');
const scanButton = document.querySelector('#scanButton');
let cameraStream = null;
let scanning = false;
let scanTimer = null;
let inFlight = false;

const el = (selector) => document.querySelector(selector);
const setText = (selector, value) => { el(selector).textContent = value ?? '—'; };

function updateClock() {
  const now = new Date();
  setText('#clock', now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }));
  setText('#todayDate', now.toLocaleDateString([], { weekday: 'short', month: 'short', day: 'numeric', year: 'numeric' }));
}
updateClock();
setInterval(updateClock, 15000);

function setResult(kind, title, message) {
  const badge = el('#statusBadge');
  const icon = el('#resultIcon');
  badge.className = `status-badge status-${kind}`;
  badge.textContent = kind === 'success' ? 'VERIFIED' : kind === 'error' ? 'NOT RECOGNIZED' : kind === 'warning' ? 'NOTICE' : 'READY';
  icon.className = `result-icon icon-${kind === 'error' ? 'failure' : kind}`;
  icon.innerHTML = kind === 'success' ? '<span>✓</span>' : kind === 'error' ? '<span>✕</span>' : kind === 'warning' ? '<span>!</span>' : '<span>•</span>';
  setText('#resultTitle', title);
  setText('#resultMessage', message);
}

async function startCamera() {
  if (cameraStream) return true;
  if (!navigator.mediaDevices?.getUserMedia) {
    setResult('warning', 'CAMERA UNAVAILABLE', 'Open this page on localhost or HTTPS and use a browser with camera support.');
    return false;
  }
  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: 'user', width: { ideal: 720 }, height: { ideal: 540 } } });
    video.srcObject = cameraStream;
    await video.play();
    view.classList.add('active');
    placeholder.hidden = true;
    cameraLive.hidden = false;
    return true;
  } catch (error) {
    const denied = error.name === 'NotAllowedError' || error.name === 'PermissionDeniedError';
    setResult(
      denied ? 'error' : 'warning',
      denied ? 'CAMERA ACCESS DENIED' : 'CAMERA UNAVAILABLE',
      denied ? 'Please allow camera access in your browser and click SCAN FACE again.' : 'The camera could not be started. Check that it is available and try again.'
    );
    return false;
  }
}

function stopScanning(keepCamera = false) {
  scanning = false;
  if (scanTimer) {
    clearTimeout(scanTimer);
    scanTimer = null;
  }
  scanButton.innerHTML = '<span aria-hidden="true">⌕</span> SCAN FACE';
  scanButton.disabled = false;
  if (!keepCamera) {
    cameraStream?.getTracks().forEach((track) => track.stop());
    cameraStream = null;
    video.srcObject = null;
    view.classList.remove('active');
    placeholder.hidden = false;
    cameraLive.hidden = true;
  }
}

async function captureAndRecognize() {
  if (!scanning || inFlight) return;
  if (!video.videoWidth || !video.videoHeight) {
    if (scanning) scanTimer = setTimeout(captureAndRecognize, 350);
    return;
  }
  inFlight = true;
  try {
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext('2d').drawImage(video, 0, 0, canvas.width, canvas.height);
    const blob = await new Promise((resolve) => canvas.toBlob(resolve, 'image/jpeg', 0.88));
    if (!blob) throw new Error('Could not capture a camera frame.');
    const body = new FormData();
    body.append('image', blob, 'camera-frame.jpg');
    const response = await fetch('/api/recognize', { method: 'POST', body });
    const result = await response.json();
    if (response.status === 503) throw new Error(result.error || 'Recognition is not configured.');
    if (!response.ok) throw new Error(result.error || 'Recognition request failed.');

    if (result.status === 'recognized') {
      setResult('success', 'FACE RECOGNIZED SUCCESSFULLY!', 'PERSON FOUND IN DATASET');
      const student = result.student || {};
      const hasIdentity = Boolean(student.name || student.rollNumber);
      if (hasIdentity) {
        setText('#studentName', student.name || student.studentId);
        setText('#studentRoll', student.rollNumber || '—');
        setText('#studentDepartment', student.department || '—');
        el('#studentDetails').hidden = false;
      } else {
        el('#studentDetails').hidden = true;
      }
      el('#attendanceState').classList.add('attendance-ok');
      setText('#attendanceTitle', result.attendance.marked ? 'Attendance Marked Successfully!' : 'Attendance already marked today');
      setText('#attendanceMessage', `${result.attendance.attendance_time} · ${result.attendance.attendance_date}`);
      stopScanning(true);
      el('#retryButton').hidden = false;
      await loadAttendance();
      return;
    }

    el('#studentDetails').hidden = true;
    el('#attendanceState').classList.remove('attendance-ok');
    setText('#attendanceTitle', 'Attendance not marked');
    setText('#attendanceMessage', 'A verified match is required to check in.');

    if (result.status === 'no_face') {
      setResult('warning', 'NO FACE DETECTED', 'Please position your face in front of the camera.');
    } else if (result.status === 'multiple_faces') {
      setResult('warning', 'MULTIPLE FACES DETECTED', 'Please ensure only one person is in front of the camera.');
    } else {
      setResult('error', 'NOT RECOGNIZED', 'PERSON NOT FOUND IN DATASET');
    }
  } catch (error) {
    setResult('warning', 'SCAN ERROR', error.message);
    stopScanning(false);
    el('#retryButton').hidden = false;
    return;
  } finally {
    inFlight = false;
  }
  if (scanning) {
    scanTimer = setTimeout(captureAndRecognize, 850);
  }
}

async function beginScan() {
  if (scanning) {
    stopScanning(false);
    setResult('idle', 'Ready when you are', 'Click SCAN FACE to start camera recognition.');
    return;
  }
  el('#retryButton').hidden = true;
  el('#studentDetails').hidden = true;
  el('#attendanceState').classList.remove('attendance-ok');
  setText('#attendanceTitle', 'Checking identity…');
  setText('#attendanceMessage', 'Comparing detected face against the dataset.');
  setResult('idle', 'Starting camera…', 'Please allow camera access and look at the camera.');

  if (!await startCamera()) return;

  scanning = true;
  scanButton.innerHTML = '<span aria-hidden="true">■</span> STOP SCANNING';
  setResult('idle', 'Scanning face…', 'Looking for a face in front of the camera.');
  scanTimer = setTimeout(captureAndRecognize, 500);
}

scanButton.addEventListener('click', beginScan);
el('#retryButton').addEventListener('click', () => {
  if (!scanning) beginScan();
});
el('#refreshButton').addEventListener('click', loadAttendance);

async function loadAttendance() {
  try {
    const [statsResponse, rowsResponse] = await Promise.all([fetch('/api/attendance/stats'), fetch('/api/attendance/today')]);
    if (!statsResponse.ok || !rowsResponse.ok) throw new Error('Unable to fetch attendance.');
    const stats = await statsResponse.json();
    const rows = await rowsResponse.json();
    setText('#totalStudents', stats.totalStudents);
    setText('#presentStudents', stats.present);
    setText('#absentStudents', stats.absent);
    const tbody = el('#attendanceRows');
    tbody.replaceChildren();
    if (!rows.length) {
      const tr = document.createElement('tr');
      const td = document.createElement('td');
      td.colSpan = 5;
      td.className = 'empty-table';
      td.textContent = 'No check-ins recorded yet today.';
      tr.append(td);
      tbody.append(tr);
      return;
    }
    for (const row of rows) {
      const tr = document.createElement('tr');
      for (const value of [row.name || row.studentId, row.rollNumber || '—', row.department || '—', row.time]) {
        const td = document.createElement('td');
        td.textContent = value;
        tr.append(td);
      }
      const status = document.createElement('td');
      const pill = document.createElement('span');
      pill.className = 'present-pill';
      pill.textContent = 'Present';
      status.append(pill);
      tr.append(status);
      tbody.append(tr);
    }
  } catch {
    setText('#systemState', 'Server unavailable');
  }
}

async function checkHealth() {
  try {
    const response = await fetch('/api/health');
    const health = await response.json();
    setText('#systemState', health.recognitionReady ? 'System ready' : 'Setup required');
    await loadAttendance();
  } catch {
    setText('#systemState', 'Server unavailable');
  }
}
window.addEventListener('pagehide', () => stopScanning(false));
checkHealth();
