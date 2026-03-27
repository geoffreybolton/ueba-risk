#!/usr/bin/env python
"""
Sequence autoencoder training (server-side).

This script is optional for the endpoint: it trains a simple GRU-based
sequence autoencoder, picks an anomaly threshold from the reconstruction
loss distribution, and writes out a TorchScript model plus a small metadata
file.

Example:
    Train on synthetic demo data:
        $ python train_seq_ae.py --demo --out dist_model

    Train on real sessions data:
        $ python train_seq_ae.py --sessions sessions.parquet --out dist_model
"""
import argparse, pathlib, json, sys


def _log(m):
    """Lightweight logger with a consistent prefix."""
    print(f"[train_seq_ae] {m}", flush=True)


def main():
    """
    CLI entry point: load sequences, train a sequence autoencoder, and export
    artifacts.

    Writes two files to `--out`:
        - seq_ae.ts: TorchScript sequence autoencoder
        - seq_ae_meta.json: JSON with a suggested anomaly threshold and schema
          tag
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dist_model")
    ap.add_argument("--sessions",
                    help="Parquet with columns (session_id,user,t,f1..fF)")
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args()

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    try:
        import numpy as np
        import torch, torch.nn as nn
    except Exception as e:
        # If PyTorch is unavailable, write a stub meta file so the endpoint can
        # start with the AE effectively disabled
        _log(
            f"PyTorch not installed; skipping training. pip install torch. "
            f"{e}")
        (out / "seq_ae_meta.json").write_text(
            json.dumps({"thresh": 1.0, "schema": "stub"}))
        return

    if args.demo:
        # Synthetic demo data: mostly N(0,1) sequences plus a small set of
        # shifted "anomalous" sequences at the start
        rng = np.random.default_rng(7)
        B, T, F = 256, 20, 8
        X = rng.normal(0, 1, (B, T, F)).astype("float32")
        X[:10] += rng.normal(5, 1, (10, T, F)).astype("float32")
    else:
        try:
            import pandas as pd
        except Exception as e:
            _log(
                f"pandas not installed; rerun with --demo or pip install "
                f"pandas")
            sys.exit(2)
        if not args.sessions:
            _log("Provide --sessions or use --demo")
            sys.exit(2)
        S = pd.read_parquet(args.sessions)
        Fcols = [c for c in S.columns if c not in ("session_id", "user", "t")]
        # Assume `t` is an integer time index per session; reshape to (B, T, F)
        T = S["t"].max() + 1
        X = S.pivot_table(index="session_id", columns="t",
                          values=Fcols).sort_index(axis=1).values
        import numpy as np  # local import to avoid relying on outer scope
        X = np.nan_to_num(X).reshape(-1, T, len(Fcols)).astype("float32")

    class AE(nn.Module):
        """
        Simple GRU-based sequence autoencoder that returns per-sequence loss.

        Encoder: GRU over feature sequences that maps each sequence to a
        hidden state h.
        Decoder: GRU that repeats h across the time axis to reconstruct x.

        forward(x) returns the mean squared reconstruction error per sequence.
        """

        def __init__(self, f, h=128):
            super().__init__()
            self.enc = nn.GRU(f, h, batch_first=True)
            self.dec = nn.GRU(h, f, batch_first=True)

        def forward(self, x):
            _, h = self.enc(x)
            y, _ = self.dec(h.repeat(1, x.size(1), 1))
            return ((x - y) ** 2).mean(dim=(1, 2))

    ae = AE(X.shape[-1])
    opt = torch.optim.Adam(ae.parameters(), lr=1e-3)
    X_t = torch.from_numpy(X)

    # Short fixed-epoch training loop for this demo baseline AE
    for epoch in range(10):
        opt.zero_grad()
        loss = ae(X_t).mean()
        loss.backward()
        opt.step()

    scores = ae(X_t).detach().numpy()
    import numpy as np
    # Use a high quantile of the reconstruction error, so rare high losses
    # define the anomaly threshold
    thresh = float(np.quantile(scores, 0.99))

    torch.jit.script(ae).save(str(out / "seq_ae.ts"))
    (out / "seq_ae_meta.json").write_text(
        json.dumps({"thresh": thresh, "schema": "v1"}, indent=2))
    _log(f"Saved model and meta to {out.resolve()}")


if __name__ == "__main__":
    main()
