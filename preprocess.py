import os
import argparse
import numpy as np
import librosa
import soundfile as sf

def extract_mfcc(file_path, sr=22050, n_mfcc=40, max_len=174):
    y, sr = sf.read(file_path)
    if y.ndim > 1:
        y = y.mean(axis=1)
    # resample if needed
    if sr != 22050:
        y = librosa.resample(y, orig_sr=sr, target_sr=22050)
        sr = 22050
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    # pad / truncate
    if mfcc.shape[1] < max_len:
        pad_width = max_len - mfcc.shape[1]
        mfcc = np.pad(mfcc, ((0,0),(0,pad_width)), mode='constant')
    else:
        mfcc = mfcc[:, :max_len]
    return mfcc

def extract_spectrogram(file_path, sr=22050, n_fft=2048, hop_length=512, max_len=174):
    y, sr = sf.read(file_path)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != 22050:
        y = librosa.resample(y, orig_sr=sr, target_sr=22050)
        sr = 22050
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))
    S_db = librosa.amplitude_to_db(S, ref=np.max)
    if S_db.shape[1] < max_len:
        pad_width = max_len - S_db.shape[1]
        S_db = np.pad(S_db, ((0,0),(0,pad_width)), mode='constant')
    else:
        S_db = S_db[:, :max_len]
    return S_db

def folder_to_features(input_folder, labels=None, feature_type='mfcc'):
    X = []
    y = []
    if labels is None:
        labels = sorted([d for d in os.listdir(input_folder) if os.path.isdir(os.path.join(input_folder,d))])
    for idx, label in enumerate(labels):
        lab_folder = os.path.join(input_folder, label)
        for fname in os.listdir(lab_folder):
            if not fname.lower().endswith('.wav'): continue
            path = os.path.join(lab_folder, fname)
            try:
                if feature_type == 'mfcc':
                    feat = extract_mfcc(path)
                else:
                    feat = extract_spectrogram(path)
                X.append(feat)
                y.append(idx)
            except Exception as e:
                print('skipping', path, e)
    X = np.array(X)
    y = np.array(y)
    return X, y, labels

def save_npz(X, y, labels, out_file):
    np.savez(out_file, X=X, y=y, labels=np.array(labels))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_folder', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--feature', choices=['mfcc','spec'], default='mfcc')
    args = parser.parse_args()
    X, y, labels = folder_to_features(args.input_folder, feature_type=args.feature)
    save_npz(X, y, labels, args.output)
    print('Saved', args.output, 'with', X.shape, 'samples, labels:', labels)
