import streamlit as st
from streamlit_webrtc import webrtc_streamer
import av
import cv2
import mediapipe as mp

# 1. UI Setup
st.set_page_config(page_title="AI Fatigue Guard")
st.title("AI-Powered Fatigue Detection")
st.write("This app monitors your eye status to detect fatigue in real-time.")

# 2. AI Model Setup
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)

# 3. Processing Function (The "Backend" Logic)
class VideoProcessor:
    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        
        # Convert to RGB for Mediapipe
        results = face_mesh.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                # Logic for detecting closed eyes would go here
                # Let's draw the face landmarks for now
                mp.solutions.drawing_utils.draw_landmarks(
                    image=img,
                    landmark_list=face_landmarks,
                    connections=mp_face_mesh.FACEMESH_CONTOURS,
                    landmark_drawing_spec=None
                )
        
        return av.VideoFrame.from_ndarray(img, format="bgr24")

# 4. Starting the Webcam Stream (The "Frontend" Video Box)
webrtc_streamer(key="fatigue-check", video_processor_factory=VideoProcessor)