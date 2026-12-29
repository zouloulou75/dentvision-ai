"""Unusual-image detector: scores without PyTorch, then the real VAE if installed."""

import numpy as np
import pytest
from PIL import Image

from src.models import vae


def radiograph(seed: int) -> Image.Image:
    """Synthetic image: bright band on a dark background, never a real radiograph."""
    rng = np.random.default_rng(seed)
    pixels = rng.normal(60, 8, (260, 520))
    pixels[100 + seed % 10 : 160 + seed % 10] += 90
    return Image.fromarray(np.clip(pixels, 0, 255).astype("uint8"))


@pytest.fixture
def folder(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    for seed in range(20):
        radiograph(seed).save(images / f"{seed:02}.png")
    return images


def test_prepare_gives_a_small_image_between_0_and_1():
    small = vae.prepare(radiograph(0).convert("RGB"))
    assert small.shape == (vae.HEIGHT, vae.WIDTH)
    assert small.dtype == np.float32
    assert 0 <= small.min() < small.max() <= 1


def test_mahalanobis_is_about_1_on_the_reference_and_high_far_away():
    reference = np.random.default_rng(0).normal(5, 2, (500, 4))
    assert vae.mahalanobis(reference, reference).mean() == pytest.approx(1, abs=0.05)
    assert vae.mahalanobis(reference, np.full((1, 4), 25.0))[0] > 50


def test_an_image_is_unusual_when_one_score_passes_its_limit():
    values = {"error": np.array([1, 3]), "distance": np.array([1, 1])}
    flags = vae.unusual(values, {"error": 2, "distance": 2})
    assert flags["any"].tolist() == [False, True]
    assert flags["distance"].tolist() == [False, False]


def test_limits_keep_the_false_alarms_under_the_target():
    rng = np.random.default_rng(0)
    values = {name: rng.normal(size=200) for name in vae.SCORES}
    limits = vae.set_limits(values, 0.05)
    assert 0.02 < vae.unusual(values, limits)["any"].mean() <= 0.05


def test_read_folder(folder, tmp_path):
    names, images, statistics = vae.read_folder(folder)
    assert names[0] == "00.png"
    assert images.shape == (20, vae.HEIGHT, vae.WIDTH)
    assert statistics.shape == (20, 5)
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="No PNG"):
        vae.read_folder(tmp_path / "empty")


def test_train_save_and_check(folder, tmp_path, capsys):
    pytest.importorskip("torch")
    model = tmp_path / "vae.pt"
    common = ["--images", str(folder), "--model", str(model)]
    assert vae.main(["train", "--epochs", "2", *common]) == 0
    detector = vae.load_detector(model)
    assert set(detector["limits"]) == set(vae.SCORES)

    _, images, statistics = vae.read_folder(folder)
    first, second = (
        vae.scores(detector["model"], detector["reference"], images, statistics)
        for _ in range(2)
    )
    np.testing.assert_allclose(first["error"], second["error"])  # deterministic

    Image.fromarray(255 - np.asarray(radiograph(0))).save(folder / "negative.png")
    assert "content" in vae.unusual_reasons(
        detector, Image.open(folder / "negative.png").convert("RGB")
    )
    capsys.readouterr()
    assert vae.main(["check", *common]) == 0
    assert "negative.png" in capsys.readouterr().out
