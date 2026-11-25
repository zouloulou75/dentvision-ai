"""Split tests on a synthetic DENTEX-like training set (no real radiographs).

The fixture builds 30 smooth random images with known traps:
- train_28.png is a byte-identical copy of train_0.png (exact duplicate)
- train_29.png is train_1.png brightened by 5 % (near-duplicate)
- the validation zip holds train_2.png brightened (near leak)
- the test zip holds a byte-identical copy of train_3.png (exact leak)
- Periapical Lesion appears on 6 images only (minority class)
"""

import json
from collections import Counter

import pytest
from synthetic import CLASSES, PREFIX, brighter, smooth_image

from src.data.split_dataset import (
    load_config,
    main,
    pair_distances,
    split_dataset,
    stratify,
    write_outputs,
)
from src.data.zip_images import dhash, hamming, map_zip_images


def test_dhash_matches_copies_and_separates_images():
    base = smooth_image(7)
    assert dhash(base) == dhash(base.copy())
    assert hamming(dhash(base), dhash(brighter(base))) <= 5
    assert hamming(dhash(base), dhash(smooth_image(8))) > 40


def test_parallel_and_serial_decoding_agree(split_root):
    root, _, _ = split_root
    archive = root / "data/raw/dentex/training_data.zip"
    members = [PREFIX + f"train_{i}.png" for i in range(6)]
    assert map_zip_images(archive, members, dhash, 1) == map_zip_images(
        archive, members, dhash, 2
    )


def test_split_is_reproducible_and_seed_dependent(split_root):
    root, config, _ = split_root
    first = [r["partition"] for r in split_dataset(config, root)["rows"]]
    again = [r["partition"] for r in split_dataset(config, root)["rows"]]
    assert first == again
    config["split"]["seed"] = 7
    assert [r["partition"] for r in split_dataset(config, root)["rows"]] != first


def test_partitions_are_disjoint_and_annotations_conserved(split_root):
    root, config, n_annotations = split_root
    result = split_dataset(config, root)
    names = Counter(r["file_name"] for r in result["rows"])
    assert len(names) == 30 and max(names.values()) == 1
    report = result["split_report"]
    assert sum(report["annotations"].values()) == n_annotations
    assert report["checks"]["annotations_conserved"]
    assert report["checks"]["no_image_in_both_partitions"]
    assert report["checks"]["no_identical_content_across_partitions"]
    assert abs(report["images"]["dev"] - 6) <= 2


def test_minority_class_reaches_both_partitions(split_root):
    root, config, _ = split_root
    distribution = split_dataset(config, root)["distribution"]
    minority = {
        d["partition"]: d["images_with_class"]
        for d in distribution
        if d["class"] == "Periapical Lesion"
    }
    assert minority["train"] >= 1 and minority["dev"] >= 1
    assert sum(minority.values()) == 7  # 6 originals + the near-duplicate train_29


def test_duplicates_are_grouped_in_one_partition(split_root):
    root, config, _ = split_root
    result = split_dataset(config, root)
    rows = {r["file_name"]: r for r in result["rows"]}
    assert rows["train_0.png"]["group_id"] == rows["train_28.png"]["group_id"]
    assert rows["train_1.png"]["group_id"] == rows["train_29.png"]["group_id"]
    assert rows["train_1.png"]["partition"] == rows["train_29.png"]["partition"]
    near = result["leakage_report"]["within_training"]["near"]
    assert {(p["a"], p["b"]) for p in near} >= {
        ("train_0.png", "train_28.png"),
        ("train_1.png", "train_29.png"),
    }
    assert all(p["same_partition"] for p in near)
    assert result["split_report"]["checks"]["no_near_duplicate_across_partitions"]


def test_leakage_against_evaluation_sets_is_reported_not_removed(split_root):
    root, config, _ = split_root
    result = split_dataset(config, root)
    found = result["leakage_report"]["against_evaluation_sets"]
    assert found["test"]["exact"] == [
        {"training": "train_3.png", "reference": "disease/input/test_0.png"}
    ]
    assert any(p["training"] == "train_2.png" for p in found["validation"]["near"])
    assert len(result["rows"]) == 30  # nothing deleted
    assert not result["split_report"]["checks"][
        "no_exact_duplicate_with_evaluation_sets"
    ]


def test_stratify_balances_each_class_deterministically():
    groups = {f"g{i}": Counter({"A": 1, "B": int(i % 5 == 0)}) for i in range(50)}
    sizes = {g: 1 for g in groups}
    first = stratify(groups, sizes, ["A", "B"], 0.2, 42)
    assert first == stratify(groups, sizes, ["A", "B"], 0.2, 42)
    dev = [g for g, p in first.items() if p == "dev"]
    assert len(dev) == 10
    assert sum(groups[g]["B"] for g in dev) == 2  # 20 % of the 10 rare-class groups


def test_pair_distances_lists_each_pair_once():
    pairs = pair_distances({"a": 0b0000, "b": 0b0011, "c": 0b1111})
    assert pairs == [(2, "a", "b"), (2, "b", "c"), (4, "a", "c")]
    assert pair_distances({"a": 0}, {"x": 1}) == [(1, "a", "x")]


@pytest.mark.parametrize(
    "section,key,value,message",
    [
        ("split", "dev_fraction", 1.5, "dev_fraction"),
        ("split", "seed", "42", "seed"),
        ("near_duplicates", "max_hamming", 999, "max_hamming"),
    ],
)
def test_invalid_configuration_is_rejected(tmp_path, section, key, value, message):
    config = {
        "classes": CLASSES,
        "split": {"dev_fraction": 0.2, "seed": 42},
        "near_duplicates": {"hash_size": 16, "max_hamming": 12},
    }
    config[section][key] = value
    path = tmp_path / "dataset.yaml"
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_config(path)


def test_duplicate_class_names_are_rejected(tmp_path):
    config = {
        "classes": ["Caries", "Caries"],
        "split": {"dev_fraction": 0.2, "seed": 42},
        "near_duplicates": {"hash_size": 16, "max_hamming": 12},
    }
    path = tmp_path / "dataset.yaml"
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="unique"):
        load_config(path)


def test_missing_image_and_unknown_class_are_rejected(split_root):
    root, config, _ = split_root
    manifest = root / "data/processed/yolo_train/manifest.csv"
    original = manifest.read_text(encoding="utf-8")
    manifest.write_text(original + "999,99,train_404.png,labels/x.txt,1,1,Caries,11\n")
    with pytest.raises(ValueError, match="not in archive"):
        split_dataset(config, root)
    manifest.write_text(
        original + "999,0,train_0.png,labels/train_0.txt,9,9,Healthy,11\n"
    )
    with pytest.raises(ValueError, match="unknown classes"):
        split_dataset(config, root)


def test_outputs_and_cli(split_root, monkeypatch):
    root, config, _ = split_root
    paths = write_outputs(split_dataset(config, root), root / "out")
    names = sorted(p.name for p in paths)
    assert names == sorted(
        [
            "train_manifest.csv",
            "dev_manifest.csv",
            "class_distribution.csv",
            "split_report.json",
            "leakage_report.json",
            "dataset_fingerprint.json",
            "split_report.md",
            "class_distribution.png",
        ]
    )
    fingerprint = json.loads((root / "out/dataset_fingerprint.json").read_text("utf-8"))
    assert fingerprint["dataset_version"].startswith("dentex-train-qed-")
    assert "## Limitations" in (root / "out/split_report.md").read_text("utf-8")
    config_path = root / "dataset.yaml"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.chdir(root)
    # The synthetic test zip holds an exact copy of a training image: check fails.
    assert main(["--config", str(config_path), "--workers", "1"]) == 1
    assert (root / "data/splits/train_manifest.csv").exists()
