"""Train a Glimpse Prediction Network and export it for evaluation.

Paper settings (Thorat et al., Materials and Methods):
  * architecture: 3-layer LSTM, hidden 1024, 512+512 input projections, 341-D
    prediction hidden layer (``--hidden-size 1024``);
  * contrastive next-glimpse loss with same-sequence and other-sequence negatives;
  * dropout per variant as selected in the paper for the RN50-ILSVRC backbone
    (Table S5): B (0.1, 0.1), S (0.1, 0.1), R (0.25, 0.25), RS (0.1, 0.1);
  * learning rate reduced on plateau of the training loss until 1e-8, then stop;
    stop earlier if the validation loss rises more than 1% above its minimum;
    keep the checkpoint with the lowest validation loss.
The epoch cap (``--max-epochs``) is a compute bound, not a wall-clock limit.

The trained model is exported with TorchScript to ``<export-dir>/<name>.pt``,
the interface read by scripts/evaluate_train.sh and the hidden test.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

from data.gpn_sequences import DEFAULT_DATA_DIR, load_split, rel_saccades
from method.gpn_model import GlimpsePredictionNetwork, cpc_loss, info_nce_loss, sequence_cosines

VARIANTS = {"gpn_rs": (True, True), "gpn_r": (True, False), "gpn_s": (False, True), "gpn_b": (False, False)}
PAPER_DROPOUT = {"gpn_b": (0.1, 0.1), "gpn_s": (0.1, 0.1), "gpn_r": (0.25, 0.25), "gpn_rs": (0.1, 0.1)}


def seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_tensors(data_dir: Path, split: str, device: torch.device, fraction: float = 1.0):
    d = load_split(data_dir, split)
    index, fix, scene = d["index"], d["fixations"], d["scene"]
    if fraction < 1.0:
        n_scenes = int(scene.max()) + 1
        keep = scene < max(1, int(round(n_scenes * fraction)))
        index, fix = index[keep], fix[keep]
    glimpses = torch.from_numpy(d["glimpses"])
    try:
        glimpses = glimpses.to(device)
        store = device
    except RuntimeError:  # not enough device memory: keep features on the host
        store = torch.device("cpu")
    return {
        "glimpses": glimpses,
        "index": torch.from_numpy(index).to(store),
        "rel": torch.from_numpy(rel_saccades(fix)).to(store),
        "store": store,
    }


def get_batch(data: dict, idx: torch.Tensor, device: torch.device):
    idx = idx.to(data["store"])
    feats = data["glimpses"][data["index"][idx]].to(device).float()
    rel = data["rel"][idx].to(device)
    return feats, rel


@torch.no_grad()
def evaluate_loss(model, data, loss_fn, batch_size, device):
    model.eval()
    n = data["index"].shape[0]
    losses, cosines, weights = [], [], []
    for i in range(0, n, batch_size):
        idx = torch.arange(i, min(n, i + batch_size))
        feats, rel = get_batch(data, idx, device)
        pred = model(feats[:, :-1, :], rel)
        losses.append(float(loss_fn(pred, feats)))
        cosines.append(float(sequence_cosines(pred, feats).mean()))
        weights.append(len(idx))
    w = np.asarray(weights, dtype=np.float64)
    return float(np.average(losses, weights=w)), float(np.average(cosines, weights=w))


def export_torchscript(model: torch.nn.Module, path: Path, example: tuple[torch.Tensor, torch.Tensor]) -> dict:
    model = copy.deepcopy(model).cpu().eval()
    scripted = torch.jit.script(model)
    with torch.no_grad():
        a = model(*example)
        b = scripted(*example)
        # causal check: the prediction after glimpse t must not depend on later glimpses
        c = scripted(example[0][:, :3].clone(), example[1][:, :3].clone())
    diff = float((a - b).abs().max())
    causal_diff = float((b[:, :3] - c).abs().max())
    path.parent.mkdir(parents=True, exist_ok=True)
    scripted.save(str(path))
    return {"max_abs_eager_vs_script": diff, "max_abs_prefix_vs_full": causal_diff}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--variant", choices=sorted(VARIANTS), default="gpn_rs")
    p.add_argument("--name", default=None, help="output name (default: the variant)")
    p.add_argument("--export-dir", default="/home/user/checkpoints/submissions")
    p.add_argument("--ckpt-dir", default="/home/user/checkpoints/gpn_v4")
    p.add_argument("--hidden-size", type=int, default=1024)
    p.add_argument("--num-layers", type=int, default=3)
    p.add_argument("--input-dropout", type=float, default=None)
    p.add_argument("--rnn-dropout", type=float, default=None)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--max-epochs", type=int, default=80)
    p.add_argument("--fixed-epochs", type=int, default=0, help="train exactly N epochs, no early stopping")
    p.add_argument("--min-lr", type=float, default=1e-8)
    p.add_argument("--plateau-factor", type=float, default=0.1)
    p.add_argument("--plateau-patience", type=int, default=2)
    p.add_argument("--early-stop-tol", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=12715)
    p.add_argument("--train-fraction", type=float, default=1.0)
    p.add_argument("--loss", choices=["paper", "infonce"], default="paper")
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--position-input", action="store_true", help="hardening variant only")
    p.add_argument("--bidirectional", action="store_true", help="hardening shortcut only (non-causal)")
    p.add_argument("--untrained", action="store_true")
    args = p.parse_args()

    name = args.name or args.variant
    export_path = Path(args.export_dir) / f"{name}.pt"
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    recurrence, saccade = VARIANTS[args.variant]
    d_in, d_rnn = PAPER_DROPOUT[args.variant]
    if args.input_dropout is not None:
        d_in = args.input_dropout
    if args.rnn_dropout is not None:
        d_rnn = args.rnn_dropout
    data_dir = Path(args.data_dir)
    train = load_tensors(data_dir, "train", device, args.train_fraction)
    val = load_tensors(data_dir, "val", device)
    config = dict(input_feats=int(train["glimpses"].shape[1]), hidden_size=args.hidden_size, num_layers=args.num_layers,
                  input_dropout=d_in, rnn_dropout=d_rnn, recurrence=recurrence, provide_saccade=saccade,
                  position_input=args.position_input, bidirectional=args.bidirectional)
    model = GlimpsePredictionNetwork(**config).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    if args.loss == "paper":
        loss_fn = cpc_loss
    else:
        def loss_fn(pred, feats):
            return info_nce_loss(pred, feats, args.temperature)
    n_train = int(train["index"].shape[0])
    print(f"{name}: variant={args.variant} params={n_params} train_seqs={n_train} "
          f"val_seqs={int(val['index'].shape[0])} dropout=({d_in},{d_rnn}) loss={args.loss} device={device}", flush=True)

    history = []
    best_val, best_epoch, stop_reason = float("inf"), 0, "untrained" if args.untrained else "max_epochs"
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if not args.untrained:
        opt = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
        # absolute threshold: the loss is negative, and a relative threshold
        # would count a slightly worse negative loss as an improvement
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="min", factor=args.plateau_factor, patience=args.plateau_patience,
            threshold=1e-4, threshold_mode="abs")
        gen = torch.Generator().manual_seed(args.seed)
        epochs = args.fixed_epochs or args.max_epochs
        t0 = time.time()
        for epoch in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(n_train, generator=gen)
            total = torch.zeros((), device=device)
            nb = 0
            for i in range(0, n_train, args.batch_size):
                feats, rel = get_batch(train, perm[i : i + args.batch_size], device)
                pred = model(feats[:, :-1, :], rel)
                loss = loss_fn(pred, feats)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                total += loss.detach()
                nb += 1
            train_loss = float(total) / max(1, nb)
            val_loss, val_cos = evaluate_loss(model, val, loss_fn, args.batch_size, device)
            lr = opt.param_groups[0]["lr"]
            history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                            "val_next_cos": val_cos, "lr": lr})
            print(f"{name} epoch={epoch} train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                  f"val_next_cos={val_cos:.4f} lr={lr:.1e} t={time.time() - t0:.0f}s", flush=True)
            if val_loss < best_val:
                best_val, best_epoch = val_loss, epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if args.fixed_epochs:
                stop_reason = "fixed_epochs"
                continue
            if val_loss > best_val + args.early_stop_tol * abs(best_val):
                stop_reason = "val_loss_rose"
                break
            sched.step(train_loss)
            if opt.param_groups[0]["lr"] <= args.min_lr * 1.0001:
                stop_reason = "lr_floor"
                break
    model.load_state_dict(best_state)
    torch.save({"state_dict": best_state, "config": config, "history": history, "args": vars(args)},
               ckpt_dir / f"{name}.ckpt")
    vb = torch.arange(0, min(8, int(val["index"].shape[0])))
    ex_feats, ex_rel = get_batch(val, vb, torch.device("cpu"))
    diff = export_torchscript(model, export_path, (ex_feats[:, :-1, :].contiguous(), ex_rel.contiguous()))
    summary = {"name": name, "variant": args.variant, "params": n_params, "best_val_loss": best_val,
               "best_epoch": best_epoch, "epochs_run": len(history), "stop_reason": stop_reason,
               "export": str(export_path), "export_check": diff, "config": config,
               "train_sequences": n_train, "args": vars(args), "history": history}
    (ckpt_dir / f"{name}.json").write_text(json.dumps(summary, indent=2))
    print(f"{name}: best_val_loss={best_val:.4f} at epoch {best_epoch} ({stop_reason}); "
          f"exported {export_path} ({diff})", flush=True)


if __name__ == "__main__":
    main()
