from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.gpn_sequences import GPNFeatureDataset, SequenceConfig, build_metadata, extract_features
from method.gpn_model import GlimpsePredictionNetwork, cpc_loss, sequence_cosines


def seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one(args, recurrence: bool, provide_saccade: bool, name: str) -> dict:
    data_dir = Path(args.data_dir)
    train_ds = GPNFeatureDataset(data_dir / "train_features.npz")
    val_ds = GPNFeatureDataset(data_dir / "val_features.npz")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GlimpsePredictionNetwork(
        input_feats=train_ds.features.shape[-1],
        hidden_size=args.hidden_size,
        num_layers=3,
        input_dropout=args.input_dropout,
        rnn_dropout=args.rnn_dropout,
        recurrence=recurrence,
        provide_saccade=provide_saccade,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    best_val = float("inf")
    best_state = None
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            feats = batch["features"].to(device)
            rel = batch["rel_saccades"].to(device)
            opt.zero_grad(set_to_none=True)
            pred = model(feats[:, :-1, :], rel)
            loss = cpc_loss(pred, feats)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            train_loss += loss.item()
        val_loss, val_cos = evaluate_loss(model, val_loader, device)
        train_loss /= max(1, len(train_loader))
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_next_cos": val_cos})
        print(f"{name} epoch={epoch} train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_next_cos={val_cos:.4f}", flush=True)
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": {
                "hidden_size": args.hidden_size,
                "recurrence": recurrence,
                "provide_saccade": provide_saccade,
                "input_feats": train_ds.features.shape[-1],
            },
            "history": history,
        },
        out_dir / f"{name}.pt",
    )
    write_predictions(model, data_dir / "test_features.npz", out_dir / f"{name}_predictions.npz", device)
    return {"name": name, "history": history, "best_val_loss": best_val}


@torch.no_grad()
def evaluate_loss(model, loader, device):
    model.eval()
    losses, cosines = [], []
    for batch in loader:
        feats = batch["features"].to(device)
        rel = batch["rel_saccades"].to(device)
        pred = model(feats[:, :-1, :], rel)
        losses.append(cpc_loss(pred, feats).item())
        cosines.append(sequence_cosines(pred, feats).mean().item())
    return float(np.mean(losses)), float(np.mean(cosines))


@torch.no_grad()
def write_predictions(model, npz_path: Path, out_path: Path, device: torch.device) -> None:
    ds = GPNFeatureDataset(npz_path)
    loader = DataLoader(ds, batch_size=128, shuffle=False)
    preds, lstm_outs, feats, rels, image_idx = [], [], [], [], []
    model.eval()
    for batch in loader:
        f = batch["features"].to(device)
        rel = batch["rel_saccades"].to(device)
        act = model(f[:, :-1, :], rel, return_activations=True)
        preds.append(act["glimpse_output"].cpu().numpy())
        lstm_outs.append(act["lstm_out"].cpu().numpy())
        feats.append(batch["features"].numpy())
        rels.append(batch["rel_saccades"].numpy())
        image_idx.append(batch["image_index"].numpy())
    np.savez_compressed(
        out_path,
        predictions=np.concatenate(preds),
        lstm_out=np.concatenate(lstm_outs),
        features=np.concatenate(feats),
        rel_saccades=np.concatenate(rels),
        image_index=np.concatenate(image_idx),
        param_count=sum(p.numel() for p in model.parameters()),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="/home/user/data/downloads/gpn_small_v3")
    parser.add_argument("--output-dir", default="/home/user/checkpoints/gpn_repro_v6_lstmcontrol")
    parser.add_argument("--epochs", type=int, default=36)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--hidden-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--input-dropout", type=float, default=0.1)
    parser.add_argument("--rnn-dropout", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=12715)
    parser.add_argument("--prepare-data", action="store_true")
    parser.add_argument("--train-images", type=int, default=1536)
    parser.add_argument("--val-images", type=int, default=192)
    parser.add_argument("--test-images", type=int, default=192)
    parser.add_argument("--sequences-per-image", type=int, default=2)
    parser.add_argument("--only", choices=["all", "gpn_rs", "gpn_r", "gpn_s", "gpn_b"], default="all")
    args = parser.parse_args()
    seed_everything(args.seed)
    if args.prepare_data:
        data_dir = Path(args.data_dir)
        if not (data_dir / "metadata.json").exists():
            build_metadata(
                data_dir,
                SequenceConfig(
                    train_images=args.train_images,
                    val_images=args.val_images,
                    test_images=args.test_images,
                    sequences_per_image=args.sequences_per_image,
                    seed=args.seed,
                ),
            )
        extract_features(data_dir)
    results = []
    if args.only in {"all", "gpn_rs"}:
        results.append(train_one(args, recurrence=True, provide_saccade=True, name="gpn_rs"))
    if args.only in {"all", "gpn_r"}:
        results.append(train_one(args, recurrence=True, provide_saccade=False, name="gpn_r"))
    if args.only in {"all", "gpn_s"}:
        results.append(train_one(args, recurrence=False, provide_saccade=True, name="gpn_s"))
    if args.only in {"all", "gpn_b"}:
        results.append(train_one(args, recurrence=False, provide_saccade=False, name="gpn_b"))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "training_summary.json"
    existing = []
    if summary_path.exists():
        existing_data = json.loads(summary_path.read_text())
        if isinstance(existing_data, list):
            existing = existing_data
    merged = {item["name"]: item for item in existing if isinstance(item, dict) and "name" in item}
    merged.update({item["name"]: item for item in results})
    summary_path.write_text(json.dumps(list(merged.values()), indent=2))


if __name__ == "__main__":
    main()
