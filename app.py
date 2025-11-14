from flask import Flask, request, jsonify
import numpy as np
import os
from model import build_cnn_model
import librosa
import soundfile as sf

app = Flask(__name__)

# config
MODEL_PATH = 'checkpoints/best_model.h5'
LABELS_PATH = 'labels.txt'  # optional: contains newline separated labels

def load_labels():
    if os.path.exists(LABELS_PATH):
        with open(LABELS_PATH,'r') as f:
            return [l.strip() for l in f]
    return None

def preprocess_audio_file(file_path, n_mfcc=40, max_len=174):
    y, sr = sf.read(file_path)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != 22050:
        y = librosa.resample(y, orig_sr=sr, target_sr=22050)
        sr = 22050
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    if mfcc.shape[1] < max_len:
        pad_width = max_len - mfcc.shape[1]
        mfcc = np.pad(mfcc, ((0,0),(0,pad_width)), mode='constant')
    else:
        mfcc = mfcc[:, :max_len]
    return mfcc[np.newaxis, ...]

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error':'no file provided'}), 400
    f = request.files['file']
    tmp = '/tmp/' + f.filename
    f.save(tmp)
    x = preprocess_audio_file(tmp)
    labels = load_labels()
    # build model dynamically (requires knowledge of input shape & classes)
    # For production, load a serialized model directly.
    from tensorflow.keras.models import load_model
    model = load_model(MODEL_PATH)
    preds = model.predict(x)
    idx = int(np.argmax(preds, axis=1)[0])
    score = float(np.max(preds))
    label = labels[idx] if labels else str(idx)
    return jsonify({'label': label, 'score': score})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
