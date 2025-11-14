import numpy as np
import librosa
import soundfile as sf

def load_audio(path, sr=22050, mono=True):
    y, orig_sr = sf.read(path)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if orig_sr != sr:
        y = librosa.resample(y, orig_sr, sr)
    return y, sr
