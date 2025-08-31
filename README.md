# rpi-facial-cam

Facial-recognition **camera daemon** for Raspberry Pi using OpenCV. Detects and tracks faces **in real time**, saves event snapshots, and logs to CSV for **basic security monitoring**. Optimized for low-power devices by combining infrequent detection with lightweight tracking in between.

> Works on laptops too for development (USB webcam). On the Pi, use the camera module or a USB camera.

## Features
- Fast Haar-cascade face detection (built into OpenCV).
- Periodic detection (e.g., every 10th frame) + MOSSE/KCF tracker in-between for speed.
- CSV event log + snapshot images written to `events/`.
- Config via `.env` (camera index, frame size, detection interval, confidence, etc.).
- Systemd unit to run headless at boot.
- Optional live preview window during development (disable for headless).

## Quick start (Pi or laptop)

```bash
git clone YOUR_REPO_URL rpi-facial-cam
cd rpi-facial-cam
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# edit .env (optional) then:
python -m src.facial_cam
```

### Event outputs
- CSV: `events/events.csv` (timestamp, num_faces, image_path, frame_id, fps)
- Images: `events/YYYYmmdd_HHMMSS_frame123.jpg`

### Tuning tips for the Pi
- Lower `FRAME_WIDTH` (e.g., 640) and `DETECT_EVERY_N` (e.g., 10–15).
- Prefer MOSSE tracker (default); falls back to KCF.
- Set `cv2.setNumThreads(1)` via env `OPENCV_THREADS=1` to reduce overhead.

## Configuration (`.env`)
- `CAM_INDEX` (default `0`) — camera device index
- `FRAME_WIDTH` (default `640`) — frames resized to this width (keeps aspect ratio)
- `DETECT_EVERY_N` (default `10`) — run face *detection* every N frames; track otherwise
- `PREVIEW` (default `0`) — `1` to show window (dev), `0` for headless
- `SNAPSHOT_ON_ZERO_TO_POSITIVE` (default `1`) — save snapshot when going from 0 → ≥1 faces
- `EVENTS_DIR` (default `events`) — directory for logs and snapshots

## Run at boot (systemd on the Pi)
```bash
sudo cp systemd/facial-cam.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable facial-cam
sudo systemctl start facial-cam
sudo systemctl status facial-cam
```

## License
MIT
