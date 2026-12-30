import cv2
import mediapipe as mp
import numpy as np
import time
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from features import extract_angles

#modell utvonalának megadása
base_options = python.BaseOptions(model_asset_path="pose_landmarker_full.task")

#utilitik, amik segitenek vizualizálni a pozokat
mp_drawing = mp.tasks.vision.drawing_utils

#importáljuk a poz közelitési modult
mp_pose = mp.tasks.vision.PoseLandmark

#webcam megnyitása
cap = cv2.VideoCapture(0)

options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    min_pose_detection_confidence=0.5,
    min_pose_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)

#mediapipe példa felsetuppolása
with vision.PoseLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        ret, frame = cap.read()

        #alanyok észlelése
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data = rgb_frame)

        timestamp_ms = int(time.monotonic()*1000)

        #actually csinálja az észlelést
        results = landmarker.detect_for_video(mp_image, timestamp_ms)

        #észlelések renderelése az eredeti bgr frame-re
        if results.pose_landmarks:
            height, width, _ = frame.shape

            for pose_landmarks in results.pose_landmarks:
                #vonalak renderelése
                for connection in vision.PoseLandmarksConnections.POSE_LANDMARKS:
                    start = pose_landmarks[connection.start]
                    end = pose_landmarks[connection.end]

                    start_point = (int(start.x * width), int(start.y * height))
                    end_point = (int(end.x * width), int(end.y * height))
                    cv2.line(frame, start_point, end_point, (245, 66, 230), 2)

                #izületi pontok kirajzolása
                for landmark in pose_landmarks:
                    cx, cy = int(landmark.x * width), int(landmark.y * height)
                    cv2.circle(frame, (cx, cy), 4, (245, 117, 66), -1)

        if results.pose_world_landmarks:
            angles = extract_angles(results.pose_world_landmarks[0])
            text = f"Right elbow: {angles['right_elbow']:.1f}"
            cv2.putText(frame, text, (40, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

        cv2.imshow('Mediapipe Feed', frame)

        #és bezárása
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows