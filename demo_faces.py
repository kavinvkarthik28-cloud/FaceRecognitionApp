"""Generate small, deterministic face illustrations for the public Eigenfaces demo."""

import cv2
import numpy as np

from eigenfaces_core import IMG_SIZE

DEMO_LABELS = ("Portrait A", "Portrait B", "Portrait C")
PORTRAITS = (
    ((25, 35), 17, 182, 19, 72),
    ((33, 28), 14, 211, 13, 66),
    ((22, 37), 11, 151, 16, 76),
)


def demo_face(person, variation):
    outline, eye_spacing, tone, mouth_width, mouth_y = PORTRAITS[person]
    image = np.full(IMG_SIZE, 34, dtype=np.uint8)
    cv2.ellipse(image, (50, 50), outline, 0, 0, 360, tone, -1, cv2.LINE_AA)

    for eye_x in (50 - eye_spacing, 50 + eye_spacing):
        cv2.ellipse(image, (eye_x, 44), (6, 3), 0, 0, 360, 238, -1, cv2.LINE_AA)
        cv2.circle(image, (eye_x, 44), 2, 38, -1, cv2.LINE_AA)
        cv2.line(image, (eye_x - 6, 38), (eye_x + 6, 37), 65, 2, cv2.LINE_AA)

    cv2.line(image, (50, 48), (47, 59), tone - 32, 2, cv2.LINE_AA)
    cv2.ellipse(image, (50, mouth_y), (mouth_width, 4), 0, 0, 180, 67, 2, cv2.LINE_AA)

    rng = np.random.default_rng(100 * person + variation)
    angle = rng.uniform(-5, 5)
    transform = cv2.getRotationMatrix2D((50, 50), angle, 1.0)
    transform[:, 2] += rng.uniform(-2, 2, size=2)
    image = cv2.warpAffine(image, transform, IMG_SIZE, borderValue=34)
    lighting = rng.uniform(-16, 16) + np.linspace(-8, 8, IMG_SIZE[0])
    noise = rng.normal(0, 2, IMG_SIZE)
    return np.clip(image + lighting + noise, 0, 255).astype(np.uint8)


def demo_training_data():
    images, labels = [], []
    for person, label in enumerate(DEMO_LABELS):
        for variation in range(8):
            images.append(demo_face(person, variation).flatten())
            labels.append(label)
    return np.array(images, dtype=np.float32), np.array(labels)
