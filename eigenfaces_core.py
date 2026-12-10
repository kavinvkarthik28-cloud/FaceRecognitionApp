import os
import cv2
import numpy as np
from sklearn.decomposition import PCA

IMG_SIZE = (100, 100)
VARIANCE_KEEP = 0.95

# ----------------------------------------------
# Load dataset
# ----------------------------------------------
def load_dataset(dataset_dir="dataset"):
    X, labels = [], []

    people = sorted([
        d for d in os.listdir(dataset_dir)
        if os.path.isdir(os.path.join(dataset_dir, d))
    ])

    if not people:
        raise RuntimeError("No folders inside dataset/")

    for person in people:
        folder = os.path.join(dataset_dir, person)
        files = sorted([f for f in os.listdir(folder) if f.lower().endswith(".pgm")])

        for f in files:
            p = os.path.join(folder, f)
            img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue

            img = cv2.resize(img, IMG_SIZE)
            X.append(img.flatten())
            labels.append(person)

    return np.array(X, dtype=np.float32), np.array(labels)


# ----------------------------------------------
# PCA and Eigenfaces
# ----------------------------------------------
def compute_pca_eigenfaces(X):
    mean_face = np.mean(X, axis=0)
    X_centered = X - mean_face

    pca = PCA(n_components=VARIANCE_KEEP, svd_solver="full")
    X_pca = pca.fit_transform(X_centered)

    eigenfaces = pca.components_

    return mean_face, eigenfaces, pca, X_centered, X_pca


# ----------------------------------------------
# Recognize a test image
# ----------------------------------------------
def recognize_face(test_img, mean_face, pca, X_pca, labels):
    test_vec = test_img.flatten().astype(np.float32)
    test_centered = test_vec - mean_face
    test_proj = pca.transform([test_centered])

    dists = np.linalg.norm(X_pca - test_proj, axis=1)
    min_idx = np.argmin(dists)

    return labels[min_idx], min_idx, dists
