# realtime_detection.py
import cv2
import numpy as np
from tensorflow.keras.models import load_model
import os

# Load model
model_path = 'models/emotion_model.h5'  # ensure this exists after training
if not os.path.exists(model_path):
    print("Model not found at", model_path)
    raise SystemExit

model = load_model(model_path)

# Labels (must match training)
emotion_labels = ['Angry','Disgust','Fear','Happy','Sad','Surprise','Neutral']

# Load Haar cascade (use local file if present, else use cv2 default path)
cascade_path = 'haarcascade_frontalface_default.xml'
if os.path.exists(cascade_path):
    face_cascade = cv2.CascadeClassifier(cascade_path)
else:
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

cap = cv2.VideoCapture(0)  # change to 1 if your webcam is at index 1
if not cap.isOpened():
    print("Cannot open webcam")
    raise SystemExit

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    for (x,y,w,h) in faces:
        roi_gray = gray[y:y+h, x:x+w]
        try:
            roi = cv2.resize(roi_gray, (48,48))
        except Exception as e:
            continue
        roi = roi.astype('float32')/255.0
        roi = np.expand_dims(roi, axis=0)   # shape (1,48,48)
        roi = np.expand_dims(roi, axis=-1)  # shape (1,48,48,1)

        preds = model.predict(roi, verbose=0)[0]
        label = emotion_labels[np.argmax(preds)]
        confidence = np.max(preds)

        # Draw
        color = (255, 255, 0)
        cv2.rectangle(frame, (x,y), (x+w, y+h), color, 2)
        cv2.putText(frame, f"{label} {confidence:.2f}", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow('Emotion Detector', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
