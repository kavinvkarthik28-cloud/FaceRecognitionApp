from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from demo_faces import DEMO_LABELS, demo_face, demo_training_data
from eigenfaces_core import IMG_SIZE, compute_pca_eigenfaces, load_dataset, recognize_face

DATASET_DIR = Path(__file__).with_name("Dataset")
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
SYNTHETIC = "Synthetic demo"
BROWSER = "Browser snapshots"
LOCAL = "Local dataset"
MAX_SNAPSHOTS = 80

st.set_page_config(page_title="Face Recognition | Eigenfaces", page_icon="📷", layout="wide")


def camera_face(key):
    snapshot = st.camera_input("Take a photo", key=key)
    if snapshot is None:
        return None

    photo = cv2.imdecode(np.frombuffer(snapshot.getvalue(), np.uint8), cv2.IMREAD_GRAYSCALE)
    if photo is None:
        st.warning("This photo could not be read. Take another one.")
        return None

    cascade = cv2.CascadeClassifier(CASCADE_PATH)
    faces = cascade.detectMultiScale(photo, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40))
    if len(faces) != 1:
        st.warning("Keep one face centered in the frame and try again in good light.")
        return None

    x, y, width, height = faces[0]
    return cv2.resize(photo[y:y + height, x:x + width], IMG_SIZE)


def active_dataset(source):
    if source == SYNTHETIC:
        return demo_training_data()
    if source == LOCAL:
        return load_dataset(DATASET_DIR)

    snapshots = st.session_state.snapshots
    images = np.array([face.flatten() for _, face in snapshots], dtype=np.float32)
    labels = np.array([label for label, _ in snapshots])
    return images, labels


def register_face():
    st.header("Register a person")
    st.caption("Use only photos you have permission to submit. Snapshots are held in this browser session's server memory.")
    name = st.text_input("Person label", max_chars=40).strip()
    face = camera_face(f"register-{st.session_state.capture_number}")
    if not st.button("Add snapshot", disabled=not name or face is None, type="primary"):
        return

    if len(st.session_state.snapshots) >= MAX_SNAPSHOTS:
        st.error("This session has reached its snapshot limit. Clear the snapshots to start over.")
        return

    st.session_state.snapshots.append((name, face))
    st.session_state.models.pop(BROWSER, None)
    st.session_state.capture_number += 1
    st.session_state.saved_snapshot = True
    st.rerun()


def train(source):
    st.header("Train Eigenfaces")
    st.write("PCA keeps enough components to explain 95% of the training variance.")
    if not st.button("Train model", type="primary"):
        return

    try:
        images, labels = active_dataset(source)
    except (OSError, RuntimeError) as error:
        st.error(f"Could not load the dataset. {error}")
        return

    if len(images) < 2 or not np.any(images != images[0]):
        st.warning("Training needs at least two different snapshots.")
        return

    with st.spinner("Computing eigenfaces…"):
        mean, eigenfaces, pca, _, projections = compute_pca_eigenfaces(images)

    st.session_state.models[source] = (mean, eigenfaces, pca, projections, labels)
    st.success(f"Trained on {len(images)} images across {len(set(labels))} labels using {len(eigenfaces)} components.")
    st.image(mean.reshape(IMG_SIZE) / 255, caption="Mean training face", width=200)


def match_face(source, model):
    st.header("Recognize a face")
    if model is None:
        st.info("Train a model for the selected data source first.")
        return

    if source == SYNTHETIC:
        expected = st.selectbox("Held-out sample", DEMO_LABELS)
        face = demo_face(DEMO_LABELS.index(expected), variation=8)
    else:
        st.caption("Submit a snapshot using your browser camera.")
        face = camera_face("recognition")
        if face is None:
            return

    mean, _, pca, projections, labels = model
    label, _, distances = recognize_face(face, mean, pca, projections, labels)
    st.image(face, caption="Query image", width=200)
    st.metric("Closest training label", str(label))
    st.write(f"Euclidean distance in PCA space: {float(np.min(distances)):.2f}")
    if source == SYNTHETIC:
        st.caption(f"Expected label: {expected}")
    st.caption("The matcher always returns the closest training example, including for an unfamiliar face.")


def view_dataset(source):
    st.header("Dataset viewer")
    if source == BROWSER and st.button("Clear browser snapshots"):
        st.session_state.snapshots.clear()
        st.session_state.models.pop(BROWSER, None)
        st.session_state.capture_number += 1
        st.session_state.pop("saved_snapshot", None)

    try:
        images, labels = active_dataset(source)
    except (OSError, RuntimeError) as error:
        st.error(f"Could not load the dataset. {error}")
        return

    if not len(images):
        st.info("Use Register Person to add a snapshot.")
        return

    selected = st.selectbox("Person label", sorted(set(labels)), key=f"viewer-{source}")
    columns = st.columns(5)
    for index, image in enumerate(images[labels == selected]):
        columns[index % len(columns)].image(image.reshape(IMG_SIZE) / 255, width=128)


def view_eigenfaces(model):
    st.header("Eigenfaces visualizer")
    if model is None:
        st.info("Train a model for the selected data source first.")
        return

    contrast = st.slider("Contrast", 0.5, 3.0, 1.5)
    columns = st.columns(5)
    for index, component in enumerate(model[1][:20]):
        image = component.reshape(IMG_SIZE)
        image = (image - image.min()) / max(float(np.ptp(image)), 1e-9)
        image = np.clip(image * contrast, 0, 1)
        columns[index % len(columns)].image(image, caption=f"Component {index + 1}", width=140)


if "snapshots" not in st.session_state:
    st.session_state.snapshots = []
    st.session_state.models = {}
    st.session_state.capture_number = 0

sources = [SYNTHETIC, BROWSER]
if DATASET_DIR.is_dir():
    sources.append(LOCAL)

st.sidebar.title("Face Recognition")
source = st.sidebar.selectbox("Data source", sources)
pages = ["Home", "Train Model", "Recognition", "Dataset Viewer", "Eigenfaces Visualizer", "About"]
if source == BROWSER:
    pages.insert(1, "Register Person")
page = st.sidebar.radio("Navigation", pages)
model = st.session_state.models.get(source)

if page == "Home":
    st.title("Face Recognition with Eigenfaces")
    st.write("A Semester 1 project exploring how principal component analysis can represent and compare faces.")
    st.subheader("Try it")
    st.write("1. Choose **Synthetic demo** in the sidebar.")
    st.write("2. Open **Train Model** and click **Train model**.")
    st.write("3. Open **Recognition** to classify a held-out sample, or **Eigenfaces Visualizer** to see what the model learned.")
    st.caption("Choose Browser snapshots to train on your own captures. The bundled demo uses generated portraits.")
elif page == "Register Person":
    if st.session_state.pop("saved_snapshot", False):
        st.success("Snapshot added.")
    st.write(f"{len(st.session_state.snapshots)} of {MAX_SNAPSHOTS} snapshots in this session.")
    register_face()
elif page == "Train Model":
    train(source)
elif page == "Recognition":
    match_face(source, model)
elif page == "Dataset Viewer":
    view_dataset(source)
elif page == "Eigenfaces Visualizer":
    view_eigenfaces(model)
else:
    st.header("About")
    st.write("OpenCV detects and crops faces in camera snapshots. PCA represents each grayscale crop as a vector of eigenface coefficients. Nearest-neighbor matching compares those coefficients using Euclidean distance.")
    st.write("The synthetic demo uses pre-cropped illustrations. It demonstrates training and matching independently of the camera.")
