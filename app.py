import json
import threading
from collections import Counter, deque
from pathlib import Path

import av
import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from streamlit_webrtc import RTCConfiguration, WebRtcMode, webrtc_streamer

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "asl_model.keras"
CLASSES_PATH = BASE_DIR / "class_names.json"
IMG_SIZE = (128, 128)

RTC_CONFIG = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)

st.set_page_config(page_title="Hand Gestures Recognition", page_icon="🤟", layout="wide")


@st.cache_resource
def load_model_and_classes(model_path: str, classes_path: str):
    model_file = Path(model_path)
    classes_file = Path(classes_path)

    if not model_file.is_file():
        raise FileNotFoundError(
            "asl_model.keras is missing. Run the notebook export cell and "
            "place the exported model beside app.py."
        )
    if not classes_file.is_file():
        raise FileNotFoundError(
            "class_names.json is missing. Run the notebook export cell and "
            "place the exported JSON beside app.py."
        )

    loaded_model = tf.keras.models.load_model(model_file)
    class_names = json.loads(classes_file.read_text(encoding="utf-8"))

    if not isinstance(class_names, list) or not class_names:
        raise ValueError("class_names.json must contain a non-empty JSON list.")
    if loaded_model.output_shape[-1] != len(class_names):
        raise ValueError(
            "Model output count does not match class_names.json. "
            "Re-export both files from the same notebook run."
        )
    return loaded_model, class_names


def preprocess(rgb_crop: np.ndarray) -> np.ndarray:
    """Match notebook inference: RGB, 128x128, pixel values scaled to [0, 1]."""
    if rgb_crop is None or rgb_crop.size == 0:
        raise ValueError("The selected image crop is empty.")
    resized = cv2.resize(rgb_crop, IMG_SIZE, interpolation=cv2.INTER_AREA)
    return np.expand_dims(resized.astype(np.float32) / 255.0, axis=0)


def get_roi(height: int, width: int, size_ratio: float):
    side = max(1, int(min(height, width) * size_ratio))
    x1 = (width - side) // 2
    y1 = (height - side) // 2
    return x1, y1, x1 + side, y1 + side


try:
    model, CLASS_NAMES = load_model_and_classes(str(MODEL_PATH), str(CLASSES_PATH))
except Exception as exc:
    st.error(f"Could not load the trained model: {exc}")
    st.info(
        "Required files: asl_model.keras and class_names.json. "
        "Generate them by running the export cell in the Jupyter notebook."
    )
    st.stop()


class ASLProcessor:
    def __init__(self):
        self.lock = threading.Lock()
        self.roi_ratio = 0.6
        self.min_conf = 0.7
        self.history = deque(maxlen=7)
        self.letter = "-"
        self.conf = 0.0

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        image = frame.to_ndarray(format="bgr24")
        image = cv2.flip(image, 1)
        height, width = image.shape[:2]

        with self.lock:
            roi_ratio = self.roi_ratio
            min_conf = self.min_conf

        x1, y1, x2, y2 = get_roi(height, width, roi_ratio)
        rgb_crop = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)

        try:
            probabilities = model.predict(preprocess(rgb_crop), verbose=0)[0]
            predicted_index = int(np.argmax(probabilities))
            confidence = float(probabilities[predicted_index])
        except Exception:
            predicted_index, confidence = -1, 0.0

        with self.lock:
            self.history.append(
                predicted_index if confidence >= min_conf else -1
            )
            vote, count = Counter(self.history).most_common(1)[0]

            if vote >= 0 and count >= 4:
                self.letter = CLASS_NAMES[vote]
                self.conf = confidence
            elif vote == -1:
                self.letter = "-"
                self.conf = confidence

            letter, conf = self.letter, self.conf

        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 120), 3)
        cv2.rectangle(image, (0, 0), (300, 70), (0, 0, 0), -1)
        cv2.putText(
            image, f"{letter}  {conf * 100:.0f}%",
            (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 120), 2
        )
        return av.VideoFrame.from_ndarray(image, format="bgr24")


st.title("🤟 Hand Gestures Recognition")
st.caption(
    "ضع يدك داخل المربع الأخضر واصنع إشارة من حروف لغة الإشارة الأمريكية (ASL)."
)

mode = st.sidebar.radio("Recognition mode", ["Live camera", "Take a photo"])
roi_ratio = st.sidebar.slider("Detection box size", 0.3, 1.0, 0.6, 0.05)
min_conf = st.sidebar.slider("Minimum confidence", 0.3, 0.99, 0.7, 0.01)

if mode == "Live camera":
    col_video, col_word = st.columns([3, 1])

    with col_video:
        context = webrtc_streamer(
            key="asl-live-camera",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=RTC_CONFIG,
            video_processor_factory=ASLProcessor,
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )

    processor = context.video_processor
    if processor is not None:
        with processor.lock:
            processor.roi_ratio = roi_ratio
            processor.min_conf = min_conf

    with col_word:
        st.subheader("Word builder")
        if "word" not in st.session_state:
            st.session_state.word = ""

        st.markdown(f"### {st.session_state.word or '…'}")

        if st.button("➕ Add current sign", disabled=(processor is None)):
            with processor.lock:
                current_sign = processor.letter
            if current_sign == "space":
                st.session_state.word += " "
            elif current_sign == "del":
                st.session_state.word = st.session_state.word[:-1]
            elif current_sign not in ("-", "nothing"):
                st.session_state.word += current_sign
            st.rerun()

        if st.button("🗑 Clear word"):
            st.session_state.word = ""
            st.rerun()

else:
    shot = st.camera_input("Take a photo of your hand sign")
    if shot is not None:
        file_bytes = np.frombuffer(shot.getvalue(), dtype=np.uint8)
        bgr_image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if bgr_image is None:
            st.error("The camera image could not be decoded. Please try again.")
        else:
            rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
            height, width = rgb_image.shape[:2]
            x1, y1, x2, y2 = get_roi(height, width, roi_ratio)
            crop = rgb_image[y1:y2, x1:x2]

            probabilities = model.predict(preprocess(crop), verbose=0)[0]
            top_indices = np.argsort(probabilities)[::-1][:min(5, len(CLASS_NAMES))]

            st.image(rgb_image, caption="Captured image", use_container_width=True)
            best_index = int(top_indices[0])
            st.markdown(
                f"## Prediction: **{CLASS_NAMES[best_index]}** "
                f"({probabilities[best_index] * 100:.1f}%)"
            )
            for index in top_indices:
                st.progress(
                    float(probabilities[index]),
                    text=f"{CLASS_NAMES[index]} — {probabilities[index] * 100:.1f}%"
                )
