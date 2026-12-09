# -*- coding: utf-8 -*-
"""Demo of DNOF on the sample dataset warpAR10P with an 8:2 holdout split."""
import numpy as np
import scipy.io
import torch
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset

from dnof import DNOFLightning

SEED = 42
DATA_PATH = "data/warpAR10P.mat"

HEIGHT = 7
N_TREES = 10
ENSEMBLE_METHOD = "weighted"
WT_INIT = True
GATING_A = 1.0
NOISE_SIGMA = 0.1
GATING_ACTIVATION = "relu"
GATING_HIDDEN_LAYERS = [64, 32]
USE_FEATURE_SELECTION = True
SELECTION_RATE = 0.8
LEARNING_RATE = 0.01
OPTIMIZER = "adam"
WEIGHT_DECAY = 0.0
BATCH_SIZE = 16
MAX_EPOCHS = 50
PATIENCE = 10


def load_mat_dataset(path):
    mat = scipy.io.loadmat(path)
    X = mat["X"].astype(float)
    y = mat["Y"][:, 0]
    return X, y


def make_loader(X, y, shuffle):
    dataset = TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.long),
    )
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle)


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    X, y = load_mat_dataset(DATA_PATH)
    print(f"Dataset shape: {X.shape}, classes: {np.unique(y, return_counts=True)[1]}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    scaler = MinMaxScaler().fit(X_train)
    X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)
    encoder = LabelEncoder().fit(y_train)
    y_train, y_test = encoder.transform(y_train), encoder.transform(y_test)

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.2, stratify=y_train, random_state=SEED)

    model = DNOFLightning(
        in_dim=X_tr.shape[1],
        out_dim=len(encoder.classes_),
        is_regression=False,
        height=HEIGHT,
        n_trees=N_TREES,
        ensemble_method=ENSEMBLE_METHOD,
        wt_init=WT_INIT,
        gating_a=GATING_A,
        noise_sigma=NOISE_SIGMA,
        gating_activation=GATING_ACTIVATION,
        gating_hidden_layers=GATING_HIDDEN_LAYERS,
        use_feature_selection=USE_FEATURE_SELECTION,
        selection_rate=SELECTION_RATE,
        learning_rate=LEARNING_RATE,
        optimizer=OPTIMIZER,
        weight_decay=WEIGHT_DECAY,
    )

    trainer = Trainer(
        max_epochs=MAX_EPOCHS,
        callbacks=[
            ModelCheckpoint(monitor="val_loss", mode="min", save_top_k=1),
            EarlyStopping(monitor="val_loss", patience=PATIENCE, mode="min"),
        ],
        logger=False,
        enable_progress_bar=False,
    )
    trainer.fit(model, make_loader(X_tr, y_tr, True), make_loader(X_val, y_val, False))

    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X_test, dtype=torch.float32))
        proba = torch.softmax(logits, dim=1).numpy()
    pred = proba.argmax(axis=1)

    print(f"F1 (macro): {f1_score(y_test, pred, average='macro'):.4f}")

if __name__ == "__main__":
    main()
