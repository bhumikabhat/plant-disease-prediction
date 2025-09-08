# Plant Disease Detection from Leaf Images

This project classifies plant diseases using a CNN (Keras/TensorFlow), OpenCV for preprocessing, and a Streamlit GUI for inference.

## Project Structure

- `data/plantvillage_selected/` — Put your selected classes here in class-per-folder structure (e.g., `Tomato___Early_blight`, `Tomato___Late_blight`, etc.)
- `data/prepared/` — Auto-generated train/val/test splits
- `artifacts/` — Auto-saved `plant_disease_cnn.keras`, `labels.json`, `normalization.json`
- `scripts/` — Python scripts for data prep, training, evaluation, and CLI inference
- `streamlit_app.py` — Streamlit GUI for upload & predict
- `requirements.txt` — Python dependencies

## Quick Start

1) Create a class-per-folder directory (4–5 classes recommended):

\`\`\`
data/plantvillage_selected/
  ClassA/
    img1.jpg
    img2.jpg
    ...
  ClassB/
  ClassC/
  ClassD/
  (optional) ClassE/
\`\`\`

You can obtain images from the PlantVillage dataset. Choose a few disease categories to keep training time reasonable.

2) Prepare dataset and splits (optionally select classes):

\`\`\`
python scripts/data_prep.py --classes ClassA ClassB ClassC ClassD
\`\`\`

If you omit `--classes`, it uses all folders under `data/plantvillage_selected`.

3) Train the model:

\`\`\`
python scripts/train_cnn.py --epochs 15 --batch_size 32
\`\`\`

This saves:
- `artifacts/plant_disease_cnn.keras`
- `artifacts/labels.json`
- `artifacts/normalization.json`

4) Evaluate on test set:

\`\`\`
python scripts/evaluate.py
\`\`\`

5) Predict from CLI:

\`\`\`
python scripts/predict.py path/to/leaf.jpg
\`\`\`

6) Run Streamlit app:

\`\`\`
streamlit run streamlit_app.py
\`\`\`

## Notes

- Adjust image size, splits, and paths in `scripts/config.py`.
- The model includes on-the-fly data augmentation and per-channel normalization.
- Ensure you have a working Python 3.10+ environment and install deps with:
  `pip install -r requirements.txt`

## Deliverables

- Trained model: produced in `artifacts/plant_disease_cnn.keras`
- GUI app: `streamlit_app.py`
- Dataset used: `data/plantvillage_selected/` (you select PlantVillage classes)
- Video demo: After you train and run the app, record a short screen capture demonstrating upload → prediction.
