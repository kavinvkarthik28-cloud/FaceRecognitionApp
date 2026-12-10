# Face Recognition with Eigenfaces

A Semester 1 computer science project that uses **OpenCV**, **principal component analysis (PCA)** and **nearest-neighbor matching** to explore face recognition in Streamlit.

[**Open Live Demo**](https://kavin-face-recognition.streamlit.app/)

## Try the demo

1. Select **Synthetic demo** in the sidebar.
2. Go to **Train Model** and click **Train model**.
3. Open **Recognition** to classify a held-out portrait, or open **Eigenfaces Visualizer** to see the learned components.

The app generates 24 grayscale training portraits across three synthetic labels. The recognition page uses a separate generated image for each label. In **Browser snapshots** mode, you can register photos using your webcam, train a session model, and compare a new snapshot. The server holds session photos in memory. Use **Dataset Viewer → Clear browser snapshots** to remove them and its trained model.

## How it works

1. OpenCV detects a face in each webcam snapshot and resizes the grayscale crop to 100 × 100 pixels.
2. The app subtracts the mean training face, then uses PCA to keep components explaining 95% of the training variance.
3. It projects the query into the same space and reports the label of the closest training sample by Euclidean distance.

The matcher is a classroom demonstration. It returns a closest label for every valid face crop, including unfamiliar faces.

## Run locally

Use Python 3.12 or 3.13 from the project folder.

```bash
python -m venv .venv
```

Activate the environment, then run:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

To load your own existing cropped PGM dataset, place the images under `Dataset/<person-label>/` and select **Local dataset**. This directory is ignored by Git.
