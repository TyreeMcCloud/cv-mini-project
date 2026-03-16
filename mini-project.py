import cv2
import mediapipe as mp
import numpy as np
import os
from scipy.spatial import distance as dist

VIDEO_DIR = 'Tyree_Subject22'

# Calibration
KNOWN_PUPIL_DIST_INCHES = 2.7
EAR_THRESHOLD = 0.21
EAR_CONSEC_FRAMES = 3
FRAME_SKIP = 3

# Eye landmarks
LEFT_EYE = [33,160,158,133,153,144]
RIGHT_EYE = [362,385,387,263,373,380]

# Iris centers
LEFT_PUPIL = 468
RIGHT_PUPIL = 473

# Face measurements
FACE_TOP = 10
FACE_BOTTOM = 152

FACE_LEFT = 234
FACE_RIGHT = 454

# Nose landmarks (bridge → tip)
NOSE_TOP = 6
NOSE_BOTTOM = 195

MOUTH_LEFT = 61
MOUTH_RIGHT = 291


def calculate_ear(eye):
    v1 = dist.euclidean(eye[1], eye[5])
    v2 = dist.euclidean(eye[2], eye[4])
    h = dist.euclidean(eye[0], eye[3])
    return (v1 + v2) / (2.0 * h)


def process_experiment():

    print("\nStarting experiment processing...\n")

    mp_face_mesh = mp.solutions.face_mesh

    face_mesh = mp_face_mesh.FaceMesh(
        refine_landmarks=True,
        max_num_faces=1
    )

    total_blinks = 0
    total_seconds = 0
    blink_frames = 0

    measurements = {
        "face_height": [],
        "face_width": [],
        "nose_length": [],
        "mouth_width": [],
        "left_eye_width": [],
        "right_eye_width": []
    }

    videos = [f for f in os.listdir(VIDEO_DIR) if f.endswith(('.mp4','.avi'))]

    print("Videos found:", videos, "\n")

    for vid in videos:

        path = os.path.join(VIDEO_DIR, vid)
        print(f"\nProcessing video: {vid}")

        cap = cv2.VideoCapture(path)

        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)

        if fps == 0 or frame_count == 0:
            print(f" Skipping corrupted video: {vid}")
            cap.release()
            continue

        duration = frame_count / fps
        total_seconds += duration

        print(f"FPS: {fps}")
        print(f"Total Frames: {frame_count}")
        print(f"Duration: {duration/60:.2f} minutes\n")

        frame_idx = 0

        while cap.isOpened():

            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1

            # Progress update every 1000 frames
            if frame_idx % 1000 == 0:
                percent = (frame_idx / frame_count) * 100
                print(f"Frame {frame_idx}/{frame_count}  ({percent:.2f}% complete)  |  Blinks detected: {total_blinks}")

            if frame_idx % FRAME_SKIP != 0:
                continue

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb)

            if not results.multi_face_landmarks:
                continue

            mesh = results.multi_face_landmarks[0].landmark
            h, w, _ = frame.shape
            pts = np.array([(int(p.x*w), int(p.y*h)) for p in mesh])

            # Calibration
            pupil_dist_pixels = dist.euclidean(pts[LEFT_PUPIL], pts[RIGHT_PUPIL])
            if pupil_dist_pixels == 0:
                continue
            pixels_per_inch = pupil_dist_pixels / KNOWN_PUPIL_DIST_INCHES
            inch_to_cm = 2.54

            def to_cm(p1, p2):
                pixel_dist = dist.euclidean(pts[p1], pts[p2])
                return (pixel_dist / pixels_per_inch) * inch_to_cm

            # Blink Detection
            leftEAR = calculate_ear(pts[LEFT_EYE])
            rightEAR = calculate_ear(pts[RIGHT_EYE])
            ear = (leftEAR + rightEAR) / 2

            if ear < EAR_THRESHOLD:
                blink_frames += 1
            else:
                if blink_frames >= EAR_CONSEC_FRAMES:
                    total_blinks += 1
                    print(f"Blink detected! Total blinks: {total_blinks}")
                blink_frames = 0

            # Measurements
            face_h = to_cm(FACE_TOP, FACE_BOTTOM)
            nose_len = to_cm(NOSE_TOP, NOSE_BOTTOM)

            # Skip obviously wrong measurements (too small or too large)
            if 10 < face_h < 30:
                measurements["face_height"].append(face_h)
            if 2 < nose_len < 7:
                measurements["nose_length"].append(nose_len)

            measurements["face_width"].append(to_cm(FACE_LEFT, FACE_RIGHT))
            measurements["mouth_width"].append(to_cm(MOUTH_LEFT, MOUTH_RIGHT))
            measurements["left_eye_width"].append(to_cm(LEFT_EYE[0], LEFT_EYE[3]))
            measurements["right_eye_width"].append(to_cm(RIGHT_EYE[0], RIGHT_EYE[3]))

        cap.release()
        print(f"\nFinished processing {vid}\n")

    print("\n----- Experiment Results -----")
    blink_rate = total_blinks / total_seconds
    print(f"(A) Blink Rate: {blink_rate:.4f} blinks/second")
    print("\n(B) Estimated Dimensions (Average in cm):")
    for key, val in measurements.items():
        if len(val) > 0:
            print(f"{key.replace('_',' ').title()}: {np.mean(val):.2f} cm")


if __name__ == "__main__":
    process_experiment()