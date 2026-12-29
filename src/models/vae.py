"""Variational autoencoder (VAE) that learns what a DENTEX radiograph looks like.

It never sees a diagnosis. Trained on Train radiographs only, it compresses each
image to ``LATENT`` numbers and rebuilds it. Two values describe a new image:

- ``error``: mean squared difference between the image and its reconstruction;
- ``distance``: how far its code is from the codes of the training radiographs
  (squared Mahalanobis distance divided by ``LATENT``).

A high value means "unlike the training data", not "sick" or "healthy": every
training radiograph carries at least one anomaly. PyTorch is imported on use only.

The VAE misses changes of exposure and sharpness, which simple image statistics
see; it sees changes of content, which they miss. An image is therefore unusual
when any of the three scores passes its limit (``error``, ``distance``, and
``statistics``: the same distance on five image statistics). The limits come from
Train images kept out of the training, never from Dev, so that the three scores
together flag at most ``FALSE_ALARMS`` of them. The API uses it in ``/detect``.

Examples::

    python -m src.models.vae train --mlflow
    python -m src.models.vae check --images data/processed/yolo_dataset/images/dev
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.data.tabular_features import intensity_features
from src.models.tracking import MlflowTracker, NullTracker

WIDTH, HEIGHT = 256, 128
LATENT = 32
SIGMA = 0.1  # expected pixel error: balances reconstruction and regularisation
EPOCHS = 25  # the loss on held-out images rises after about 18
HELD_OUT = 0.2  # share of Train that sets the limits
FALSE_ALARMS = 0.05  # largest share of held-out images flagged by any score
SCORES = ("error", "distance", "statistics")
# What the user is told; the first two scores come from the VAE
REASONS = {"error": "content", "distance": "content", "statistics": "exposure"}
SUFFIXES = {".png", ".jpg", ".jpeg"}
TRAIN_IMAGES = Path("data/processed/yolo_dataset/images/train")
MODEL = Path("models/vae/vae.pt")


def prepare(image: Image.Image) -> np.ndarray:
    """Grayscale image reduced to WIDTH x HEIGHT, values from 0 to 1."""
    small = image.convert("L").resize((WIDTH, HEIGHT), Image.Resampling.BOX)
    return np.asarray(small, dtype=np.float32) / 255


def build_vae(latent: int = LATENT) -> Any:
    """Small convolutional VAE; ``forward`` returns reconstruction, mean, log-var."""
    import torch
    from torch import nn

    widths = (1, 16, 32, 64, 128)
    shape = (widths[-1], HEIGHT // 16, WIDTH // 16)
    flat = shape[0] * shape[1] * shape[2]

    def down(a: int, b: int) -> list[Any]:
        return [nn.Conv2d(a, b, 4, 2, 1), nn.BatchNorm2d(b), nn.LeakyReLU(0.1)]

    def up(a: int, b: int) -> list[Any]:
        return [nn.ConvTranspose2d(a, b, 4, 2, 1), nn.BatchNorm2d(b), nn.LeakyReLU(0.1)]

    class VAE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            steps = [m for a, b in zip(widths, widths[1:]) for m in down(a, b)]
            self.encoder = nn.Sequential(*steps, nn.Flatten())
            self.mean = nn.Linear(flat, latent)
            self.log_variance = nn.Linear(flat, latent)
            back = widths[:0:-1]
            steps = [m for a, b in zip(back, back[1:]) for m in up(a, b)]
            self.decoder = nn.Sequential(
                nn.Linear(latent, flat),
                nn.Unflatten(1, shape),
                *steps,
                nn.ConvTranspose2d(back[-1], 1, 4, 2, 1),
                nn.Sigmoid(),
            )

        def forward(self, x: Any) -> tuple[Any, Any, Any]:
            hidden = self.encoder(x)
            mean = self.mean(hidden)
            log_variance = self.log_variance(hidden).clamp(-10, 10)
            code = mean
            if self.training:  # sampled in training, deterministic afterwards
                code = mean + torch.randn_like(mean) * (log_variance / 2).exp()
            return self.decoder(code), mean, log_variance

    return VAE()


def loss_terms(x: Any, output: tuple[Any, Any, Any]) -> tuple[Any, Any]:
    """Reconstruction and KL terms of the ELBO, averaged over the images."""
    rebuilt, mean, log_variance = output
    reconstruction = ((x - rebuilt) ** 2).flatten(1).sum(1) / (2 * SIGMA**2)
    kl = 0.5 * (mean**2 + log_variance.exp() - 1 - log_variance).sum(1)
    return reconstruction.mean(), kl.mean()


def train_vae(
    fit: np.ndarray,
    check: np.ndarray,
    epochs: int = EPOCHS,
    batch: int = 16,
    learning_rate: float = 1e-3,
    seed: int = 42,
    on_epoch: Any = None,
) -> tuple[Any, dict[str, float]]:
    """Train on ``fit``; keep the epoch with the lowest loss on ``check``."""
    import torch

    torch.manual_seed(seed)
    model = build_vae()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    x, held = (torch.from_numpy(a).unsqueeze(1) for a in (fit, check))
    best: dict[str, float] = {"loss": float("inf")}
    weights = None
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for index in torch.randperm(len(x)).split(batch):
            if len(index) < 2:  # batch normalisation needs two images
                continue
            reconstruction, kl = loss_terms(x[index], model(x[index]))
            loss = reconstruction + kl
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(index)
        model.eval()
        with torch.no_grad():
            reconstruction, kl = loss_terms(held, model(held))
        values = {
            "train_loss": total / len(x),
            "loss": (reconstruction + kl).item(),
            "kl": kl.item(),
        }
        if on_epoch:
            on_epoch(epoch, values)
        if values["loss"] < best["loss"]:
            best = {"epoch": epoch, **values}
            weights = {k: v.clone() for k, v in model.state_dict().items()}
    if weights is None:
        raise RuntimeError("training diverged: no finite loss")
    model.load_state_dict(weights)
    return model.eval(), best


def encode(model: Any, images: np.ndarray, batch: int = 32) -> dict[str, np.ndarray]:
    """Reconstruction error and code of each image."""
    import torch

    errors, codes = [], []
    with torch.no_grad():
        for x in torch.from_numpy(images).unsqueeze(1).split(batch):
            rebuilt, mean, _ = model(x)
            errors.append(((x - rebuilt) ** 2).flatten(1).mean(1).numpy())
            codes.append(mean.numpy())
    return {"error": np.concatenate(errors), "code": np.concatenate(codes)}


def mahalanobis(reference: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Squared distance to the reference rows, divided by the number of columns."""
    centre = reference.mean(0)
    covariance = np.cov(reference, rowvar=False)
    covariance += np.eye(len(centre)) * 1e-6 * np.trace(covariance) / len(centre)
    gap = values - centre
    return (gap @ np.linalg.inv(covariance) * gap).sum(1) / len(centre)


def image_statistics(image: Image.Image) -> list[float]:
    """Brightness, contrast, entropy, spread and (log) sharpness of an image."""
    values = intensity_features(np.asarray(image.convert("L")))
    values["sharpness"] = float(np.log1p(values["sharpness"]))
    return [values[name] for name in sorted(values)]


def read_folder(folder: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Names, prepared images and statistics of every PNG or JPEG of a folder."""
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in SUFFIXES)
    if not paths:
        raise ValueError(f"No PNG or JPEG image in {folder}")

    def read(path: Path) -> tuple[np.ndarray, list[float]]:
        with Image.open(path) as image:
            gray = image.convert("L")
        return prepare(gray), image_statistics(gray)

    with ThreadPoolExecutor(4) as pool:
        images, statistics = zip(*pool.map(read, paths))
    return [p.name for p in paths], np.stack(images), np.array(statistics)


def scores(
    model: Any, reference: dict[str, np.ndarray], images: np.ndarray, stats: np.ndarray
) -> dict[str, np.ndarray]:
    """The three scores of each image; higher means less like Train."""
    encoded = encode(model, images)
    return {
        "error": encoded["error"],
        "distance": mahalanobis(reference["codes"], encoded["code"]),
        "statistics": mahalanobis(reference["statistics"], stats),
    }


def unusual(
    values: dict[str, np.ndarray], limits: dict[str, float]
) -> dict[str, np.ndarray]:
    """For each score, which images pass the limit; ``any`` combines them."""
    flags = {name: values[name] > limit for name, limit in limits.items()}
    return {**flags, "any": np.any(list(flags.values()), axis=0)}


def set_limits(
    values: dict[str, np.ndarray], target: float = FALSE_ALARMS
) -> dict[str, float]:
    """Same quantile for each score, the lowest that flags at most ``target``."""
    limits: dict[str, float] = {}
    for share in np.linspace(target, 0, 51):  # 0: the maximum, which flags nothing
        limits = {n: float(np.quantile(values[n], 1 - share)) for n in SCORES}
        if unusual(values, limits)["any"].mean() <= target:
            break
    return limits


def fit_detector(
    images: np.ndarray, stats: np.ndarray, epochs: int = EPOCHS, on_epoch: Any = None
) -> dict[str, Any]:
    """Train the VAE and set the limits on held-out images."""
    order = np.random.default_rng(42).permutation(len(images))
    held = order[: round(len(images) * HELD_OUT)]
    fit = order[len(held) :]
    model, best = train_vae(images[fit], images[held], epochs, on_epoch=on_epoch)
    reference = {
        "codes": encode(model, images[fit])["code"],
        "statistics": stats[fit],
    }
    values = scores(model, reference, images[held], stats[held])
    limits = set_limits(values)
    return {"model": model, "reference": reference, "limits": limits, "best": best}


def unusual_reasons(detector: dict[str, Any], image: Image.Image) -> list[str]:
    """Why an image is unlike Train: ``content``, ``exposure``, both or nothing."""
    values = scores(
        detector["model"],
        detector["reference"],
        prepare(image)[None],
        np.array([image_statistics(image)]),
    )
    flags = unusual(values, detector["limits"])
    return sorted({REASONS[name] for name in SCORES if flags[name][0]})


def save_detector(detector: dict[str, Any], path: Path) -> None:
    """Weights, reference and limits in one file (tensors and numbers only)."""
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    reference = {k: torch.from_numpy(v) for k, v in detector["reference"].items()}
    torch.save(
        {
            "weights": detector["model"].state_dict(),
            "reference": reference,
            "limits": detector["limits"],
            "best": detector["best"],
        },
        path,
    )


def load_detector(path: Path) -> dict[str, Any]:
    """Read a file written by ``save_detector``; it cannot execute code."""
    import torch

    saved = torch.load(path, weights_only=True)
    model = build_vae()
    model.load_state_dict(saved["weights"])
    reference = {k: v.numpy() for k, v in saved["reference"].items()}
    return {**saved, "model": model.eval(), "reference": reference}


def main(argv: list[str] | None = None) -> int:
    """CLI: ``train`` writes the detector, ``check`` applies it to a folder."""
    parser = argparse.ArgumentParser(description="Unusual radiographs (VAE).")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("--images", type=Path, default=TRAIN_IMAGES)
    train.add_argument("--epochs", type=int, default=EPOCHS)
    train.add_argument("--mlflow", action="store_true")
    check = commands.add_parser("check")
    check.add_argument("--images", type=Path, required=True)
    for command in (train, check):
        command.add_argument("--model", type=Path, default=MODEL)
    args = parser.parse_args(argv)
    names, images, stats = read_folder(args.images)

    if args.command == "check":
        detector = load_detector(args.model)
        values = scores(detector["model"], detector["reference"], images, stats)
        flags = unusual(values, detector["limits"])
        for index in np.flatnonzero(flags["any"]):
            reasons = [name for name in SCORES if flags[name][index]]
            print(f"{names[index]}: {', '.join(reasons)}")
        counts = {name: int(flag.sum()) for name, flag in flags.items()}
        print(f"unusual: {counts['any']} of {len(names)} {json.dumps(counts)}")
        return 0

    tracker = (
        MlflowTracker("dentvision-vae", "sqlite:///mlflow.db")
        if args.mlflow
        else NullTracker()
    )
    with tracker.run("vae-256x128"):

        def on_epoch(epoch: int, values: dict[str, float]) -> None:
            tracker.log_metrics(values, step=epoch)
            print(f"epoch {epoch}: {values['loss']:.0f}", flush=True)

        detector = fit_detector(images, stats, args.epochs, on_epoch)
        save_detector(detector, args.model)
        tracker.log_params(
            {"images": len(names), "latent": LATENT, "epochs": args.epochs}
        )
        tracker.log_metrics({f"limit_{k}": v for k, v in detector["limits"].items()})
        tracker.log_metrics({"best_epoch": detector["best"]["epoch"]})
        tracker.log_artifact(args.model)
    print(f"written {args.model}, best epoch {detector['best']['epoch']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
