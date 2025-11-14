import argparse
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from tensorflow.keras.models import load_model

def load_npz(path):
    d = np.load(path, allow_pickle=True)
    return d['X'], d['y'], list(d['labels'])

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--val', required=True)
    args = parser.parse_args()
    X_val, y_val, labels = load_npz(args.val)
    model = load_model(args.model)
    preds = model.predict(X_val)
    y_pred = preds.argmax(axis=1)
    print('Classification Report:')
    print(classification_report(y_val, y_pred, target_names=labels))
    try:
        if preds.shape[1] == 2:
            auc = roc_auc_score(y_val, preds[:,1])
            print('ROC-AUC:', auc)
    except Exception:
        pass
