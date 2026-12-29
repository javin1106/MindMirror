"""Runs the old LSTM (artifacts/model.keras) with NumPy only, so the comparison
does not need TensorFlow. Gives the same 0.8905 test accuracy as train.ipynb."""
import io
import pickle
import zipfile

import h5py
import numpy as np

LSTM_LABELS = ["anger", "fear", "joy", "love", "sadness", "surprise"]


class _Tokenizer:
    def __setstate__(self, state):
        self.__dict__.update(state)


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        return _Tokenizer if name == "Tokenizer" else super().find_class(module, name)


class OldLSTM:
    def __init__(self, folder):
        with open(f"{folder}/tokenizer.pkl", "rb") as f:
            self.tok = _Unpickler(f).load()
        raw = zipfile.ZipFile(f"{folder}/model.keras").read("model.weights.h5")
        with h5py.File(io.BytesIO(raw), "r") as f:
            get = lambda path, n: [f[f"layers/{path}/vars/{i}"][()] for i in range(n)]
            self.emb = get("embedding", 1)[0]
            self.fw = get("bidirectional/forward_layer/cell", 3)
            self.bw = get("bidirectional/backward_layer/cell", 3)
            self.d1, self.d2 = get("dense", 2), get("dense_1", 2)
        self.table = str.maketrans({c: " " for c in self.tok.filters})

    def _encode(self, text):
        words = text.lower().strip().translate(self.table).split()
        ids = [self.tok.word_index.get(w, 1) for w in words]
        ids = [i if i < 20000 else 1 for i in ids][-50:]
        return ids + [0] * (50 - len(ids))

    @staticmethod
    def _lstm(x, weights):
        sigmoid = lambda v: 1 / (1 + np.exp(-v))
        kernel, recurrent, bias = weights
        h = c = np.zeros((len(x), 64))
        for t in range(x.shape[1]):
            i, f, new, o = np.split(x[:, t] @ kernel + h @ recurrent + bias, 4, axis=1)
            c = sigmoid(f) * c + sigmoid(i) * np.tanh(new)
            h = sigmoid(o) * np.tanh(c)
        return h

    def predict(self, texts):
        x = self.emb[np.array([self._encode(t) for t in texts])]
        h = np.concatenate([self._lstm(x, self.fw), self._lstm(x[:, ::-1], self.bw)], axis=1)
        z = np.maximum(h @ self.d1[0] + self.d1[1], 0) @ self.d2[0] + self.d2[1]
        e = np.exp(z - z.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)
