"""
Facial detection + tracking daemon.
- Detects with Haar cascades every N frames
- Tracks between detections for speed
- Logs events to CSV and saves snapshots
"""
import os, time, csv, signal, sys
from datetime import datetime
from dataclasses import dataclass
import cv2
import numpy as np
from dotenv import load_dotenv
from .tracker_pool import create_tracker

load_dotenv()

@dataclass
class Config:
    cam_index: int = int(os.getenv("CAM_INDEX", "0"))
    frame_width: int = int(os.getenv("FRAME_WIDTH", "640"))
    detect_every_n: int = int(os.getenv("DETECT_EVERY_N", "10"))
    preview: bool = os.getenv("PREVIEW","0") in ("1","true","True","yes")
    events_dir: str = os.getenv("EVENTS_DIR","events")
    snapshot_on_zero_to_positive: bool = os.getenv("SNAPSHOT_ON_ZERO_TO_POSITIVE","1") in ("1","true","True","yes")

cfg = Config()

os.makedirs(cfg.events_dir, exist_ok=True)
events_csv_path = os.path.join(cfg.events_dir, "events.csv")
if not os.path.exists(events_csv_path):
    with open(events_csv_path, "w", newline="") as f:
        csv.writer(f).writerow(["timestamp","num_faces","image_path","frame_id","fps"])

stop_flag = False
def _sigint(sig,frame):
    global stop_flag
    stop_flag = True
signal.signal(signal.SIGINT,_sigint)
signal.signal(signal.SIGTERM,_sigint)

def _timestamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def main():
    # Reduce OpenCV threading overhead on small CPUs
    try:
        cv2.setNumThreads(int(os.getenv("OPENCV_THREADS","1")))
    except Exception:
        pass

    # Haar cascade path baked into OpenCV
    cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        print("Failed to load Haar cascade at:", cascade_path, file=sys.stderr)
        sys.exit(2)

    cap = cv2.VideoCapture(cfg.cam_index)
    if not cap.isOpened():
        print(f"Could not open camera index {cfg.cam_index}", file=sys.stderr); sys.exit(2)

    # Queue properties that help some V4L2 devices
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass

    trackers = []
    last_face_count = 0
    frame_id = 0
    t0 = time.time()
    fps = 0.0

    while not stop_flag:
        ok, frame = cap.read()
        if not ok:
            print("Frame grab failed; retrying...")
            time.sleep(0.05)
            continue

        # Resize for speed
        h, w = frame.shape[:2]
        scale = cfg.frame_width / float(w)
        if scale != 1.0:
            frame_small = cv2.resize(frame, (int(w*scale), int(h*scale)))
        else:
            frame_small = frame

        # Detect or track?
        do_detect = (frame_id % cfg.detect_every_n == 0) or len(trackers) == 0

        faces = []
        if do_detect:
            gray = cv2.cvtColor(frame_small, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)
            rects = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30,30))
            faces = [(int(x), int(y), int(w), int(h)) for (x,y,w,h) in rects]
            # Rebuild trackers
            trackers = []
            for (x,y,w_,h_) in faces:
                trk = create_tracker()
                trk.init(frame_small, (x,y,w_,h_))
                trackers.append(trk)
        else:
            # Update trackers
            new_trackers = []
            for trk in trackers:
                ok, bbox = trk.update(frame_small)
                if ok:
                    x,y,w_,h_ = [int(v) for v in bbox]
                    faces.append((x,y,w_,h_))
                    new_trackers.append(trk)
            trackers = new_trackers

        # Draw & preview / snapshots
        face_count = len(faces)
        if cfg.preview:
            draw = frame_small.copy()
            for (x,y,w_,h_) in faces:
                cv2.rectangle(draw, (x,y), (x+w_, y+h_), (0,255,0), 2)
            cv2.putText(draw, f"faces:{face_count} fps:{fps:.1f}", (8,22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
            cv2.imshow("rpi-facial-cam", draw)
            if cv2.waitKey(1) & 0xFF == 27:
                break

        # Log event when transitioning 0 -> positive (or anytime you want)
        should_snapshot = (cfg.snapshot_on_zero_to_positive and last_face_count == 0 and face_count > 0)
        img_path = ""
        if should_snapshot:
            img_path = os.path.join(cfg.events_dir, f"{_timestamp()}_frame{frame_id}.jpg")
            cv2.imwrite(img_path, frame_small)

        # Always append a CSV row when faces detected (basic monitoring)
        if face_count > 0 or should_snapshot:
            with open(events_csv_path, "a", newline="") as f:
                csv.writer(f).writerow([datetime.now().isoformat(), face_count, img_path, frame_id, f"{fps:.2f}"])

        # Update FPS every ~30 frames
        frame_id += 1
        if frame_id % 30 == 0:
            now = time.time()
            fps = 30.0 / (now - t0 + 1e-9)
            t0 = now
        last_face_count = face_count

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
