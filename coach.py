import cv2
import mediapipe as mp
import os
import time

# --- TTS function ---
def speak(text):
    print("[TTS] Saying:", text)
    os.system(f'say -v Alex "{text}"')

# --- Mediapipe Pose setup ---
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose(min_detection_confidence=0.5,
                    min_tracking_confidence=0.5)

# --- Camera setup ---
cap = cv2.VideoCapture(1) or cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("Error: Cannot open camera")
    exit()

speak("AI Coach initialized. Mirrored camera with pose detection started.")

last_time = 0
interval = 3  # seconds between feedback

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # ✅ Always mirrored
    frame = cv2.flip(frame, 1)

    # Convert to RGB for Mediapipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb_frame)

    # Draw pose landmarks
    if results.pose_landmarks:
        mp_drawing.draw_landmarks(
            frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        # Example feedback: Check if arms are raised
        landmarks = results.pose_landmarks.landmark
        left_wrist = landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value]
        right_wrist = landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value]
        nose = landmarks[mp_pose.PoseLandmark.NOSE.value]

        now = time.time()
        if now - last_time > interval:
            if left_wrist.y < nose.y and right_wrist.y < nose.y:
                speak("Both arms up detected")
            elif left_wrist.y < nose.y:
                speak("Left arm up detected")
            elif right_wrist.y < nose.y:
                speak("Right arm up detected")
            else:
                speak("Keep moving")
            last_time = now

    cv2.putText(frame, "AI COACH ACTIVE", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("Coach - Pose Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
