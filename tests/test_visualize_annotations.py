"""Visualization tests on synthetic fixtures."""

import pytest
from PIL import Image

from src.data.visualize_annotations import draw_shapes, load_annotated_image, main


def test_draw_shapes_colours_polygon_outline():
    image = Image.new("L", (40, 60))
    points = [(5, 30), (30, 30), (30, 50), (5, 50)]  # label text is drawn above y=30
    drawn = draw_shapes(image, [{"label": "Caries", "tooth": 27, "points": points}], 1)
    assert drawn.mode == "RGB" and drawn.size == (40, 60)
    assert drawn.getpixel((5, 40)) != (0, 0, 0)  # on the outline
    assert drawn.getpixel((18, 40)) == (0, 0, 0)  # inside stays untouched
    assert image.getpixel((5, 40)) == 0  # source not modified


def test_load_validation_image_builds_fdi_labels(dentex_root):
    image, shapes = load_annotated_image(dentex_root, "validation", "val_0.png")
    assert image.size == (40, 20)
    assert [(s["label"], s["tooth"]) for s in shapes] == [
        ("Caries", 27),
        ("Impacted", 11),
    ]


def test_load_test_image_keeps_malformed_labels(dentex_root):
    _, shapes = load_annotated_image(dentex_root, "test", "test_0.png")
    assert [s["tooth"] for s in shapes] == [27, 38, None, None]


def test_unknown_image_raises(dentex_root):
    with pytest.raises(KeyError):
        load_annotated_image(dentex_root, "validation", "val_404.png")
    with pytest.raises(KeyError):
        load_annotated_image(
            dentex_root, "test", "test_1.png"
        )  # image has no label file


@pytest.mark.parametrize(
    "split,name", [("validation", "val_0.png"), ("test", "test_0.png")]
)
def test_cli_writes_overlay(dentex_root, tmp_path, split, name):
    output = tmp_path / "overlay.png"
    args = [
        "--root",
        str(dentex_root),
        "--split",
        split,
        "--image",
        name,
        "--output",
        str(output),
    ]
    assert main(args) == 0
    assert Image.open(output).size == (40, 20)
