"""Materialisation, remote bundle and notebook tests on synthetic data."""

import importlib.util
import json
import zipfile
from pathlib import Path

import pytest

from src.data import materialize_yolo

REPO = Path(__file__).resolve().parents[1]


def test_plan_covers_every_partition_and_subsets_cover_classes(prepared):
    root, config = prepared
    entries = materialize_yolo.plan(config, root)
    counts = {
        p: sum(e["partition"] == p for e in entries)
        for p in materialize_yolo.PARTITIONS
    }
    assert counts["train"] + counts["dev"] == 30 and counts["benchmark"] == 1
    smoke = materialize_yolo.plan(config, root, {"train": 4, "dev": 2})
    train = [e for e in smoke if e["partition"] == "train"]
    assert len(train) == 4 and not [e for e in smoke if e["partition"] == "benchmark"]
    covered = set().union(*(e["classes"] for e in train))
    assert covered == set(config["classes"])
    assert materialize_yolo.estimate_bytes(smoke) > 0


def test_materialize_folder_copies_bytes_and_refuses_reuse(prepared):
    root, config = prepared
    entries = materialize_yolo.plan(
        config, root, {"train": 2, "dev": 1, "benchmark": 1}
    )
    out = root / "dataset"
    summary = materialize_yolo.materialize(entries, out)
    assert summary["radiographs"] == {"train": 2, "dev": 1, "benchmark": 1}
    first = entries[0]
    with zipfile.ZipFile(first["archive"]) as archive:
        original = archive.read(first["member"])
    copied = out / "images" / first["partition"] / first["file_name"]
    assert copied.read_bytes() == original
    label = (
        out / "labels" / first["partition"] / (Path(first["file_name"]).stem + ".txt")
    )
    assert label.read_bytes() == Path(first["label"]).read_bytes()
    assert (
        json.loads((out / "dataset_manifest.json").read_text())["radiographs"]["train"]
        == 2
    )
    with pytest.raises(FileExistsError):
        materialize_yolo.materialize(entries, out)


def test_materialize_zip_with_prefix_and_extra_files(prepared):
    root, config = prepared
    entries = materialize_yolo.plan(config, root, {"train": 1, "dev": 1})
    extra = root / "note.txt"
    extra.write_text("code", encoding="utf-8")
    bundle = root / "build/bundle.zip"
    materialize_yolo.materialize(
        entries,
        bundle,
        {"src/note.txt": extra},
        {"kind": "smoke"},
        prefix="data/processed/yolo_smoke/",
    )
    with zipfile.ZipFile(bundle) as archive:
        names = archive.namelist()
        assert "src/note.txt" in names
        assert all(
            n.startswith("data/processed/yolo_smoke/")
            for n in names
            if n != "src/note.txt"
        )
        info = json.loads(
            archive.read("data/processed/yolo_smoke/dataset_manifest.json")
        )
        assert info["kind"] == "smoke"


def test_disk_check(tmp_path):
    fits, message = materialize_yolo.disk_check(tmp_path / "new/x.zip", 1000, 0.0)
    assert fits and "GB free" in message
    assert materialize_yolo.disk_check(tmp_path, 1000, 1e9)[0] is False


def test_materialize_cli(prepared, monkeypatch):
    root, _ = prepared
    monkeypatch.chdir(root)
    assert materialize_yolo.main(["--dry-run"]) == 0
    assert not (root / "data/processed/yolo_dataset").exists()
    assert materialize_yolo.main(["--smoke"]) == 0
    assert (root / "data/processed/yolo_smoke/images/train").is_dir()
    assert materialize_yolo.main(["--margin-gb", "1e9", "--output", "elsewhere"]) == 1


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_remote_bundle_needs_write_and_licence_review(prepared, capsys):
    root, _ = prepared
    script = load_script("prepare_remote_training")
    assert script.main(["--smoke"], root=root) == 0
    assert not (root / "build").exists()
    assert script.main(["--smoke", "--write"], root=root) == 2
    assert "REFUSED" in capsys.readouterr().out
    assert (
        script.main(
            ["--smoke", "--write", "--licence-reviewed", "--margin-gb", "1e9"],
            root=root,
        )
        == 1
    )
    assert script.main(["--smoke", "--write", "--licence-reviewed"], root=root) == 0
    with zipfile.ZipFile(root / "build/dentvision_remote_bundle_smoke.zip") as archive:
        names = archive.namelist()
    assert "data/splits/train_manifest.csv" in names
    assert any(n.startswith("data/processed/yolo_smoke/images/train/") for n in names)


def test_code_files_skip_caches(tmp_path):
    script = load_script("prepare_remote_training")
    (tmp_path / "src/pkg/__pycache__").mkdir(parents=True)
    (tmp_path / "src/pkg/a.py").write_text("x = 1\n")
    (tmp_path / "src/pkg/__pycache__/a.py").write_text("cached\n")
    assert list(script.code_files(tmp_path)) == ["src/pkg/a.py"]


def test_notebook_reuses_project_modules_without_training_logic():
    notebook = json.loads(
        (REPO / "notebooks/01_remote_gpu_training.ipynb").read_text(encoding="utf-8")
    )
    assert notebook["nbformat"] == 4
    code = "\n".join(
        "".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"
    )
    text = "\n".join("".join(c["source"]) for c in notebook["cells"])
    for required in (
        "src.models.train_yolo",
        "src.models.evaluate_yolo",
        "scripts/check_environment.py",
        "--resume",
        "ALLOW_WEIGHTS_DOWNLOAD = False",
    ):
        assert required in code
    for duplicated in ("YOLO(", ".train(", ".val(", "import ultralytics"):
        assert duplicated not in code
    assert "pas un dispositif médical" in text and "licence" in text
