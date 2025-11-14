import argparse
import numpy as np
import os
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from model import build_cnn_model

def load_npz(path):
    d = np.load(path, allow_pickle=True)
    return d['X'], d['y'], list(d['labels'])

def main(args):
    X_train, y_train, labels = load_npz(args.train)
    X_val, y_val, _ = load_npz(args.val)
    # expected shape: (n_samples, n_features, timesteps)
    input_shape = X_train.shape[1], X_train.shape[2]
    n_classes = len(labels)
    model = build_cnn_model(input_shape, n_classes)
    os.makedirs('checkpoints', exist_ok=True)
    ckpt = ModelCheckpoint('checkpoints/best_model.h5', monitor='val_accuracy', save_best_only=True, verbose=1)
    es = EarlyStopping(monitor='val_accuracy', patience=8, restore_best_weights=True)
    rlr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3)
    history = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                        epochs=args.epochs, batch_size=args.batch_size,
                        callbacks=[ckpt, es, rlr])
    model.save('checkpoints/final_model.h5')
    print('Training complete. Labels:', labels)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', required=True)
    parser.add_argument('--val', required=True)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=32)
    args = parser.parse_args()
    main(args)
