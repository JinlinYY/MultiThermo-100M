"""AdamW optimization and validation of component activity coefficients."""

import math
import time
from copy import deepcopy

import numpy as np
import torch

from benchmarks.common import CONFIG, RESULTS, TEMP, grid, labels, save_json, systems
from benchmarks.evaluation.metrics import Score
from benchmarks.learning.models import MixtureNet
from benchmarks.learning.samples import Samples, scaler, standardized


@torch.no_grad()
def validate(net, validation):
    # Each validation source contains equal counts per system; source scores have equal weight.
    vals = []
    for data in validation:
        acc = torch.zeros((), device=data.device, dtype=torch.float64)
        for start in range(0, data.size, 8192):
            idx = torch.arange(start, min(start + 8192, data.size), device=data.device)
            d, x, t, y = data.batch(idx)
            err = (net(d, x, t) - y).abs()
            acc += ((err * (x > 0)).sum(1) / (x > 0).sum(1)).sum(dtype=torch.float64)
        vals.append(acc.item() / data.size)
    return float(np.mean(vals))


class Updates:
    def __init__(self, net, data):
        self.net, self.data = net, data
        self.opt = torch.optim.AdamW(
            net.parameters(),
            lr=CONFIG["lr"],
            weight_decay=CONFIG["weight_decay"],
            capturable=True,
            fused=True,
        )
        self.idx = torch.zeros(CONFIG["batch"], device=data.device, dtype=torch.long)
        self.weight = torch.ones_like(self.idx, dtype=torch.float32)
        self.loss = torch.zeros((), device=data.device)
        self.calls = 0
        self.graph = None

    def update(self):
        self.opt.zero_grad(set_to_none=True)
        d, x, t, y = self.data.batch(self.idx)
        error = (self.net(d, x, t) - y).square()
        mask = x > 0
        per_state = (error * mask).sum(1) / mask.sum(1)
        loss = (per_state * self.weight).sum() / self.weight.sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), CONFIG["clip"])
        self.opt.step()
        self.loss.add_(loss.detach())

    def step(self, ids):
        k = len(ids)
        self.idx[:k].copy_(ids)
        self.weight.fill_(1.0)
        if k < len(self.idx):
            self.weight[k:].zero_()
        if self.calls < 5:
            self.update()
        else:
            if self.graph is None:
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                    self.update()
            self.graph.replay()
        self.calls += 1


def train(
    folder,
    kind,
    seed,
    curves,
    val=None,
    epochs=None,
    balanced=False,
    init=None,
    steps=None,
    fixed=False,
):
    """A run starts from a fresh optimizer. Only source selection and supervised jobs see validation."""
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "done.json").exists():
        import json

        return json.loads((folder / "done.json").read_text())
    device = "cuda"
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    scale = scaler(curves)
    save_json(folder / "scale.json", scale)
    torch.manual_seed(seed)
    net = MixtureNet(kind).to(device)
    if init:
        import json

        assert scale == json.loads((init / "scale.json").read_text())
        net.load_state_dict(torch.load(init / "weights.pt", map_location=device, weights_only=True))
    net.set_order(max(curves))
    train_data = Samples(curves, scale, device)
    validation = [Samples({n: ids}, scale, device, max(curves)) for n, ids in (val or {}).items()]
    engine = Updates(net, train_data)
    limit = epochs or CONFIG["epochs"]
    if steps:
        # A partial final batch would give different effective budgets across datasets.
        limit = 1
        requested = steps * CONFIG["batch"]
        stream = torch.cat(
            [train_data.epoch(False) for _ in range(math.ceil(requested / train_data.size))]
        )
    best, chosen, history, reads = float("inf"), 0, [], 0
    best_weights = None
    print("Start", folder.relative_to(RESULTS), train_data.size, "states", flush=True)
    for epoch in range(1, limit + 1):
        engine.loss.zero_()
        before = engine.calls
        order = stream[:requested] if steps else train_data.epoch(balanced)
        for ids in order.split(CONFIG["batch"]):
            engine.step(ids)
            reads += len(ids)
            if steps and engine.calls >= steps:
                break
        mse = engine.loss.item() / (engine.calls - before)
        mae = validate(net, validation) if validation else None
        if not math.isfinite(mse) or (validation and not math.isfinite(mae)):
            raise FloatingPointError(f"Nonfinite loss at epoch {epoch}")
        history.append(
            dict(
                epoch=epoch,
                steps=engine.calls,
                mse=mse,
                val=mae,
                seconds=time.monotonic() - start,
            )
        )
        save_json(folder / "history.json", history)
        if epoch == 1 or epoch % 5 == 0:
            print(history[-1], flush=True)
        if validation and not fixed:
            if mae < best:
                best, chosen, best_weights = mae, epoch, deepcopy(net.state_dict())
            elif epoch - chosen >= CONFIG["patience"]:
                break
    torch.cuda.synchronize()
    rec = dict(
        seed=seed,
        model=kind,
        chosen=chosen or epoch,
        ran=epoch,
        val=mae if fixed else (best if validation else None),
        unique_states=train_data.size,
        validation_states=sum(d.size for d in validation),
        steps=engine.calls,
        reads=reads,
        batch=CONFIG["batch"],
        balanced=balanced,
        params=sum(p.numel() for p in net.parameters()),
        seconds=time.monotonic() - start,
        gpu=torch.cuda.get_device_name(),
        peak_bytes=torch.cuda.max_memory_allocated(),
        init=init.relative_to(RESULTS).as_posix() if init else None,
    )
    torch.save(best_weights or net.state_dict(), folder / "weights.pt")
    save_json(folder / "done.json", rec)
    return rec


@torch.no_grad()
def predict(folder, kind, n, rows, name, roles=None, keep=False):
    import json

    if (RESULTS / name / "metrics.csv").exists():
        return
    start = time.monotonic()
    net = MixtureNet(kind).cuda()
    net.set_order(n)
    net.load_state_dict(torch.load(folder / "weights.pt", map_location="cuda", weights_only=True))
    net.eval()
    scale = json.loads((folder / "scale.json").read_text())
    d = torch.as_tensor(standardized(scale), device="cuda")
    x = grid(n)[1]
    x_gpu = torch.tensor(x, device="cuda", dtype=torch.float32)
    temp = torch.tensor((TEMP - 318.15) / 40, device="cuda", dtype=torch.float32)
    score = Score(name, n, rows, roles=roles)
    mol = systems(n)[1]
    if keep:
        out = np.lib.format.open_memmap(
            score.folder / "ell.npy",
            "w+",
            dtype="float32",
            shape=(len(rows), 5, len(x), n),
        )
    batch = max(1, 8192 // (len(x) * 5))
    for i in range(0, len(rows), batch):
        sub = rows[i : i + batch]
        count = len(sub)
        m = torch.as_tensor(mol[sub].astype("int64"), device="cuda")
        desc = d[m][:, None, None].expand(count, 5, len(x), n, 12).reshape(-1, n, 12)
        frac = x_gpu.repeat(count * 5, 1)
        t = temp.repeat_interleave(len(x)).repeat(count)
        y = net(desc, frac, t).reshape(count, 5, len(x), n).cpu().numpy()
        if keep:
            out[i : i + count] = y
        f = (x * y).sum(-1, keepdims=True)
        score.add(labels(n)[sub], np.concatenate([y, f], axis=-1))
    if keep:
        out.flush()
    save_json(
        score.folder / "inference.json",
        dict(seconds=time.monotonic() - start, source=folder.relative_to(RESULTS).as_posix()),
    )
    score.finish()
