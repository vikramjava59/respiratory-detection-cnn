# Respiratory Disease Detection using CNN

This repository contains code to preprocess audio cough/breathing recordings, train a CNN model to classify respiratory conditions, evaluate the model, and serve predictions via a Flask web app.

## Structure

- `data/` - expected location for datasets (not included)
- `preprocess.py` - audio preprocessing and feature extraction (MFCC, spectrogram)
- `model.py` - Keras model definition
- `train.py` - training script
- `evaluate.py` - evaluation script that prints metrics and plots
- `app.py` - Flask app for inference
- `utils.py` - helper functions
- `requirements.txt` - Python dependencies
- `README.md` - this file

## Quickstart (local)

1. Create a Python virtual environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

2. Prepare dataset:
   Place audio files under `data/train/<label>/` and `data/val/<label>/`.
   Example:
   ```
   data/
     train/
       healthy/
         h1.wav
       covid/
         c1.wav
     val/
       healthy/
       covid/
   ```
   Recommended datasets: COUGHVID, Coswara (download separately and follow their license).

3. Extract features and save npz (optional):
   ```bash
   python preprocess.py --input_folder data/train --output features/train.npz
   python preprocess.py --input_folder data/val --output features/val.npz
   ```

4. Train:
   ```bash
   python train.py --train features/train.npz --val features/val.npz --epochs 30
   ```

5. Evaluate:
   ```bash
   python evaluate.py --model checkpoints/best_model.h5 --val features/val.npz
   ```

6. Run the Flask app:
   ```bash
   FLASK_APP=app.py flask run
   ```
   Then POST a `.wav` file to `/predict` to get predictions.

## Notes
- This repository is a reference scaffold. You must supply your own dataset and may need to tune hyperparameters.
- For production deployment, containerize the app, secure endpoints, and add proper logging & monitoring.

