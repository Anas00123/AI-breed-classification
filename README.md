# Livestock Vision Studio

An end-to-end deep learning application for cattle and buffalo breed recognition from images.

## What this project includes

- Robust detection stage using a gatekeeper model to reject non-livestock or low-confidence images.
- Breed recognition stage using an EfficientNet-B3 classifier.
- ARR module (Adaptive Reliability Re-ranking) to stabilize class confidence distribution.
- Transformer-inspired calibration branch (temperature-scaled logits).
- Fusion scoring that combines ARR and Transformer outputs for improved final predictions.
- Material-style UI built in Streamlit with confidence cards and a fusion graph.

## Inference flow

1. Upload image in Streamlit app.
2. API checks whether the image confidently contains cattle or buffalo.
3. Breed logits are processed through:
   - Base softmax branch
   - Transformer-calibrated branch
   - ARR reweighting branch
4. Fusion branch computes the final Top-K breeds.
5. UI shows final prediction and ARR-Transformer fusion graph.

## Project structure

```bash
app/
  server.py           # Flask backend for detection + classification + fusion outputs
  streamlit_app.py    # Material-style frontend with analytics graph
models/
  gatekeeper_model.pt
  best_breed_classifier_b3.pt
  breed_class_names.json
src/
  train.py
  train_gatekeeper.py
  evaluate.py
requirements.txt
README.md
```

## Run locally

```bash
pip install -r requirements.txt
python app/server.py
streamlit run app/streamlit_app.py
```

## Notes

- Keep model files inside the `models/` folder.
- For best results, use clear side-profile livestock images with good lighting.
