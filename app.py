import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import tempfile
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import time
import pandas as pd
from datetime import datetime

# Windows specifics for audio alarm
try:
    import winsound
except ImportError:
    winsound = None

st.set_page_config(layout="wide", page_title="Facial Expression Monitor")
st.title("🧠 Real-Time Patient Expression Monitor")

IMG_SIZE = (48, 48)
EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
DISTRESS_EMOTIONS = ['angry', 'fear', 'sad']
COOLDOWN_SECONDS = 60

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("expression_model.h5")

@st.cache_resource
def load_cascade():
    return cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Initialize components
model = load_model()
face_cascade = load_cascade()

# State initialization
if "email_cooldown" not in st.session_state:
    st.session_state.email_cooldown = 0
if "logs" not in st.session_state:
    st.session_state.logs = []
if "emotion_history" not in st.session_state:
    st.session_state.emotion_history = []

def send_email_alert(expression, recipient_email):
    sender_email = "u2334716@gmail.com"
    sender_password = "escs rgmd jufz ovpl"  

    subject = "🚨 Patient Expression Alert"
    body = f"Alert: Patient is showing a '{expression.upper()}' expression.\nPlease check on the patient immediately."

    msg = MIMEMultipart()
    msg["From"] = sender_email
    msg["To"] = recipient_email
    msg["Subject"] = subject
    msg.attach(MIMEText(body, "plain"))

    try:
        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()
        server.login(sender_email, sender_password)
        server.sendmail(sender_email, recipient_email, msg.as_string())
        server.quit()
        return True
    except Exception as e:
        st.sidebar.error(f"Failed to send email: {e}")
        return False

def add_log(message, message_type="info"):
    st.session_state.logs.insert(0, {"time": datetime.now().strftime("%H:%M:%S"), "msg": message, "type": message_type})
    if len(st.session_state.logs) > 50:
        st.session_state.logs.pop()

def play_alarm():
    if winsound:
        winsound.Beep(1000, 500)

def detect_faces_and_emotions(frame, draw=True):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
    
    detected_emotions = []
    
    for (x, y, w, h) in faces:
        roi_color = frame[y:y+h, x:x+w]
        resized = cv2.resize(roi_color, IMG_SIZE)
        
        input_array = np.expand_dims(resized / 255.0, axis=0)
        prediction = model.predict(input_array, verbose=0)[0]
        detected_emotion = EMOTIONS[np.argmax(prediction)]
        detected_emotions.append(detected_emotion)
        
        if draw:
            # Determine bounding box color
            if detected_emotion in DISTRESS_EMOTIONS:
                color = (0, 0, 255) # Red for distress (in BGR because frame is BGR before conversion)
            elif detected_emotion == 'happy':
                color = (0, 255, 0) # Green for happy
            else:
                color = (255, 255, 0) # Cyan for neutral
                
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            # Add semi-transparent background for text
            cv2.rectangle(frame, (x, y - 35), (x + w, y), color, -1)
            cv2.putText(frame, detected_emotion.upper(), (x + 5, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
            
    return frame, detected_emotions

# UI SETTINGS SIDEBAR
st.sidebar.header("⚙️ Alert Settings")
recipient_email = st.sidebar.text_input("Caretaker Email", placeholder="example@gmail.com")
enable_audio_alarm = st.sidebar.checkbox("Enable Audio Beep on Distress", value=True)

st.sidebar.markdown("---")
st.sidebar.subheader("Recent Activity Logs")
log_container = st.sidebar.empty()

def render_logs():
    log_html = "<div style='background-color:#1E1E1E; padding:10px; border-radius:5px; height: 350px; overflow-y: auto; font-family: monospace; font-size: 13px;'>"
    if not st.session_state.logs:
        log_html += "<span style='color:gray;'>No activity recorded yet...</span>"
    for log in st.session_state.logs:
        color = "#FF4B4B" if log["type"] == "error" else ("#FFA500" if log["type"] == "warning" else "#FFFFFF")
        log_html += f"<p style='color: {color}; margin: 5px 0;'>[{log['time']}] {log['msg']}</p>"
    log_html += "</div>"
    log_container.markdown(log_html, unsafe_allow_html=True)

# TABS FOR MODES
tab1, tab2, tab3 = st.tabs(["🔴 Live Monitor", "📷 Image Upload", "📼 Video Upload"])

with tab1:
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📷 Live Camera Stream")
        run_camera = st.checkbox("Start Live Monitoring")
        frame_window = st.empty()
        
    with col2:
        st.subheader("📊 Live Analytics")
        current_emotion_ui = st.empty()
        status_ui = st.empty()
        st.markdown("**Emotion Frequency (Last 100 Frames)**")
        chart_ui = st.empty()

    if run_camera:
        cap = cv2.VideoCapture(0)
        
        while run_camera:
            ret, frame = cap.read()
            if not ret:
                st.error("Failed to capture from webcam.")
                break
                
            frame, emotions = detect_faces_and_emotions(frame, draw=True)
            dominant_emotion = "neutral"
            
            # Use the most severe emotion if multiple faces, or just the first
            for emo in emotions:
                if emo in DISTRESS_EMOTIONS:
                    dominant_emotion = emo
                    break
            if not any(e in DISTRESS_EMOTIONS for e in emotions) and len(emotions) > 0:
                dominant_emotion = emotions[0]

            # Track history
            if len(emotions) > 0:
                st.session_state.emotion_history.append(dominant_emotion)
                if len(st.session_state.emotion_history) > 100: 
                    st.session_state.emotion_history.pop(0)

            # Analytics Dashboard Updates
            with current_emotion_ui.container():
                color = "red" if dominant_emotion in DISTRESS_EMOTIONS else "green"
                st.markdown(f"<h3 style='text-align: center; color: {color}; border: 1px solid {color}; padding: 10px; border-radius: 10px;'>{dominant_emotion.upper()}</h3>", unsafe_allow_html=True)
                
            with status_ui.container():
                if dominant_emotion in DISTRESS_EMOTIONS:
                    st.error("⚠️ STATUS: DISTRESSED")
                elif dominant_emotion == 'happy':
                    st.success("✅ STATUS: STABLE & HAPPY")
                else:
                    st.info("ℹ️ STATUS: NEUTRAL / MONITORING")
                    
            if len(st.session_state.emotion_history) > 0:
                df = pd.Series(st.session_state.emotion_history).value_counts().reset_index()
                df.columns = ['Emotion', 'Frames']
                chart_ui.bar_chart(df.set_index('Emotion'), use_container_width=True)

            # Alert Logic
            if dominant_emotion in DISTRESS_EMOTIONS:
                current_time = time.time()
                if current_time - st.session_state.email_cooldown > COOLDOWN_SECONDS:
                    if enable_audio_alarm:
                        play_alarm()
                        
                    if recipient_email.strip() != "":
                        success = send_email_alert(dominant_emotion, recipient_email)
                        if success:
                            add_log(f"Distress '{dominant_emotion}' detected. Email sent to {recipient_email}.", "error")
                            st.session_state.email_cooldown = current_time
                        else:
                            add_log(f"Distress detected but failed to send email.", "warning")
                    else:
                        add_log("Distress detected! No caretaker email provided.", "warning")
                        st.session_state.email_cooldown = current_time

            # Convert BGR to RGB for Streamlit displaying
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_window.image(frame_rgb, use_container_width=True)
            
            render_logs()
            
            # Small sleep to stabilize Streamlit WebSockets
            time.sleep(0.05)
            
        cap.release()
    else:
        render_logs()

with tab2:
    st.header("Upload Image")
    uploaded_image = st.file_uploader("Upload a facial image", type=["jpg", "png", "jpeg"])
    if uploaded_image:
        file_bytes = np.asarray(bytearray(uploaded_image.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        
        processed_img, emotions = detect_faces_and_emotions(img, draw=True)
        img_rgb = cv2.cvtColor(processed_img, cv2.COLOR_BGR2RGB)
        
        st.image(img_rgb, caption="Processed Image", use_container_width=True)
        
        if emotions:
            for emotion in emotions:
                if emotion in DISTRESS_EMOTIONS:
                    st.error(f"🚨 EMERGENCY ALERT: distress ({emotion}) detected.")
                elif emotion == "happy":
                    st.success("😊 Patient appears happy and stable.")
                else:
                    st.info(f"Monitor reads: {emotion.upper()}")
        else:
            st.warning("No face detected in the image.")

with tab3:
    st.header("Upload Video")
    uploaded_video = st.file_uploader("Upload a video file", type=["mp4", "avi", "mov"])
    if uploaded_video:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_video.read())
        cap = cv2.VideoCapture(tfile.name)
        stframe = st.empty()
        
        st.info("⏳ Processing video...")
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            processed_img, emotions = detect_faces_and_emotions(frame, draw=True)
            img_rgb = cv2.cvtColor(processed_img, cv2.COLOR_BGR2RGB)
            stframe.image(img_rgb, channels="RGB")
            
        cap.release()
        st.success("Video processing complete.")
