import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="Emotion Recognition System",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 Real-time Emotion Recognition")
st.markdown("**Internship Project** | Built with TensorFlow & OpenCV")

# ==========================================
# 2. LOAD RESOURCES (Cached for Speed)
# ==========================================
@st.cache_resource
def load_resources():
    # Load the specific model we trained
    # Ensure 'emotion_model.h5' exists in the 'models' folder!
    model = load_model(r'D:\IT\Mini Projects\P4\Emotion-Recognition-Project\models\emotion_model.h5')
    
    # Load the OpenCV face detector
    face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
    
    return model, face_cascade

# Load them now
try:
    model, face_cascade = load_resources()
    st.success("✅ Model & Face Detector Loaded Successfully")
except Exception as e:
    st.error(f"❌ Error loading resources: {e}")
    st.stop()

# Define the 7 emotions (Must match the training order!)
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

# ==========================================
# 3. APPLICATION LOGIC
# ==========================================
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Webcam Feed")
    run = st.checkbox('Start Camera')
    FRAME_WINDOW = st.image([]) # Placeholder for the video frame

with col2:
    st.subheader("Prediction Stats")
    kpi1, kpi2 = st.columns(2)
    with kpi1:
        st.markdown("**Detected Face**")
        face_count_txt = st.empty()
    with kpi2:
        st.markdown("**Dominant Emotion**")
        emotion_txt = st.empty()

# Camera Loop
camera = cv2.VideoCapture(0) # 0 is usually the default webcam

while run:
    ret, frame = camera.read()
    if not ret:
        st.error("Failed to capture video.")
        break
    
    # 1. Convert to Grayscale (Face detection needs gray, not color)
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # 2. Detect Faces
    faces = face_cascade.detectMultiScale(
        gray_frame, 
        scaleFactor=1.3, 
        minNeighbors=5
    )
    
    face_count_txt.write(f"{len(faces)}")

    for (x, y, w, h) in faces:
        # Draw the bounding box
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        
        # 3. Extract the Face (Region of Interest)
        roi_gray = gray_frame[y:y+h, x:x+w]
        
        # 4. Preprocess for the Model (CRITICAL STEP)
        # We must repeat the exact same steps we did in training!
        roi_gray = cv2.resize(roi_gray, (48, 48)) # Resize to 48x48
        roi_gray = roi_gray.astype('float') / 255.0 # Normalize pixel values (0-1)
        roi_gray = np.expand_dims(roi_gray, axis=0) # Add batch dimension (1, 48, 48)
        roi_gray = np.expand_dims(roi_gray, axis=-1) # Add channel dimension (1, 48, 48, 1)

        # 5. Predict
        prediction = model.predict(roi_gray, verbose=0)
        label_index = np.argmax(prediction)
        label = emotion_labels[label_index]
        
        # Update the UI
        emotion_txt.write(f"**{label}**")
        
        # Draw label on the frame
        cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    # Convert BGR (OpenCV standard) to RGB (Streamlit standard)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Update the image placeholder
    FRAME_WINDOW.image(rgb_frame)

else:
    # Release the camera when the checkbox is unchecked
    camera.release()
    st.info("Camera is off.")