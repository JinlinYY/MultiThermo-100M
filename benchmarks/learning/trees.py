"""One XGBoost row per component, with each thermodynamic state contributing unit weight."""

import json
import time

import numpy as np
import torch
import xgboost as xgb

from benchmarks.common import CONFIG, TEMP, grid, labels, save_json, systems
from benchmarks.evaluation.metrics import Score
from benchmarks.learning.samples import complete, scaler, standardized


def features(d, x):
    """One row group per curve, temperature then component. Output is float32."""
    mean = (x[..., None] * d).sum(1, keepdims=True)
    diff = d - mean
    var = (x[..., None] * diff**2).sum(1, keepdims=True)
    out = np.empty((len(x), 5, x.shape[1], 50), np.float32)
    out[..., :12] = d[:, None]
    out[..., 12] = x[:, None]
    out[..., 13] = ((TEMP - 318.15) / 40)[None, :, None]
    out[..., 14:26] = mean[:, None]
    out[..., 26:38] = var[:, None]
    out[..., 38:] = diff[:, None]
    return out.reshape(-1, 50)


class CurveIterator(xgb.DataIter):
    """Provide quantile matrices in blocks, especially for the full validation fold."""

    def __init__(self, n, ids, scale):
        super().__init__()
        self.n, self.ids = n, ids
        self.mol, self.x, self.y = (
            systems(n)[1],
            grid(n)[1].astype("float32"),
            labels(n),
        )
        self.d = standardized(scale)
        self.reset()

    def reset(self):
        self.i = 0

    def next(self, input_data):
        if self.i >= len(self.ids):
            return False
        s, c = np.divmod(self.ids[self.i : self.i + 16384], len(self.x))
        self.i += len(s)
        x = features(self.d[self.mol[s]], self.x[c])
        y = self.y[s, :, c, : self.n].astype("float32").ravel()
        input_data(data=x, label=y, weight=np.full(len(y), 1 / self.n, np.float32))
        return True


def fit(root, n, ids, b, scale, seed):
    start = time.monotonic()
    params = dict(CONFIG["xgb"], seed=seed, device="cuda", nthread=8)
    rounds = params.pop("n_estimators")
    patience = params.pop("early_stopping_rounds")
    tr = xgb.QuantileDMatrix(CurveIterator(n, ids, scale), nthread=8)
    va = xgb.QuantileDMatrix(CurveIterator(n, complete(n, b), scale), ref=tr, nthread=8)
    history = {}
    model = xgb.train(
        params,
        tr,
        num_boost_round=rounds,
        evals=[(va, "validation")],
        early_stopping_rounds=patience,
        evals_result=history,
        verbose_eval=100,
    )
    save_json(root / "history.json", history)
    model.save_model(root / "weights.ubj")
    save_json(
        root / "done.json",
        dict(
            model="xgb",
            seed=seed,
            chosen=model.best_iteration + 1,
            ran=len(history["validation"]["mae"]),
            val=model.best_score,
            unique_states=tr.num_row() // n,
            validation_states=va.num_row() // n,
            seconds=time.monotonic() - start,
            gpu=torch.cuda.get_device_name(),
        ),
    )


def tree_run(root, n, ids, b, c, roles, name, seed):
    root.mkdir(exist_ok=True, parents=True)
    scale = scaler({n: ids})
    if not (root / "done.json").exists():
        save_json(root / "scale.json", scale)
        fit(root, n, ids, b, scale, seed)
    assert scale == json.loads((root / "scale.json").read_text())
    model = xgb.Booster()
    model.load_model(root / "weights.ubj")
    model.set_param({"device": "cuda", "nthread": 8})
    d, x, mol = standardized(scale), grid(n)[1], systems(n)[1]
    score = Score(name, n, c, roles=roles)
    for start in range(0, len(c), 256):
        sub = c[start : start + 256]
        s, z = np.divmod(complete(n, sub), len(x))
        data = xgb.DMatrix(features(d[mol[s]], x[z].astype("float32")), nthread=8)
        ell = model.predict(data, iteration_range=(0, model.best_iteration + 1))
        ell = ell.reshape(len(sub), len(x), 5, n).transpose(0, 2, 1, 3)
        f = (ell * x).sum(-1, keepdims=True)
        score.add(labels(n)[sub], np.concatenate([ell, f], axis=-1))
    score.finish()
