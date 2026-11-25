"""Integration tests on the real stack: off by default, not yet run on this project.

They import torch, Ultralytics and MLflow for real; the slow ones train for
one epoch and need local pretrained weights. Run them only after installing
the smoke-cpu profile (docs/13-AUDIT-TECHNIQUE.md)::

    pytest -m integration                    # imports, devices, dataset reading
    pytest -m "integration or slow"          # + 1-epoch training, MLflow, registry
    pytest -m gpu                            # on a CUDA host
"""

import subprocess
from pathlib import Path

import pytest

from src.models.yolo_common import load_config, resolve_device, write_data_yaml

pytestmark = pytest.mark.integration
REPO = Path(__file__).resolve().parents[2]
WEIGHTS = REPO / "models/pretrained/yolo11n.pt"
SMOKE = REPO / "data/processed/yolo_smoke"
CLASSES = ["Impacted", "Caries", "Periapical Lesion", "Deep Caries"]


def test_torch_imports():
    torch = pytest.importorskip("torch")
    assert torch.__version__


def test_torch_and_torchvision_are_a_matching_pair():
    torch = pytest.importorskip("torch")
    torchvision = pytest.importorskip("torchvision")
    torch_minor = int(torch.__version__.split(".")[1])
    vision_minor = int(torchvision.__version__.split(".")[1])
    assert (
        vision_minor == torch_minor + 15
    )  # torchvision 0.N is built for torch 2.(N-15)
    boxes = torch.tensor([[0, 0, 10, 10], [1, 1, 11, 11]], dtype=torch.float32)
    keep = torchvision.ops.nms(boxes, torch.tensor([0.9, 0.8]), 0.5)
    assert keep.tolist() == [0]  # the compiled operator really loads


def test_ultralytics_imports():
    ultralytics = pytest.importorskip("ultralytics")
    assert hasattr(ultralytics, "YOLO")


def test_device_detection_matches_torch():
    torch = pytest.importorskip("torch")
    expected = "0" if torch.cuda.is_available() else "cpu"
    assert resolve_device("auto", torch.cuda.is_available()) == expected


@pytest.mark.gpu
def test_cuda_is_usable():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    assert torch.ones(2, device="cuda").sum().item() == 2


def test_smoke_dataset_is_readable_by_ultralytics():
    pytest.importorskip("ultralytics")
    if not (SMOKE / "images" / "train").is_dir():
        pytest.skip("run: python -m src.data.materialize_yolo --smoke")
    from ultralytics.data.utils import check_det_dataset

    data = check_det_dataset(str(write_data_yaml(SMOKE, CLASSES)))
    assert data["nc"] == 4 and list(data["names"].values()) == CLASSES


@pytest.mark.slow
def test_model_loads_from_local_weights():
    ultralytics = pytest.importorskip("ultralytics")
    if not WEIGHTS.is_file():
        pytest.skip(f"{WEIGHTS} absent (weights are never downloaded by tests)")
    assert ultralytics.YOLO(str(WEIGHTS)).names


@pytest.mark.slow
def test_one_epoch_training_is_tracked_and_registered(tmp_path, monkeypatch):
    pytest.importorskip("ultralytics")
    mlflow = pytest.importorskip("mlflow")
    if not WEIGHTS.is_file() or not (SMOKE / "images" / "train").is_dir():
        pytest.skip("needs local weights and the materialised smoke dataset")
    from src.models.tracking import MlflowTracker, register_candidate
    from src.models.train_yolo import train

    monkeypatch.chdir(REPO)
    config = load_config(REPO / "configs/yolo_baseline.yaml")
    config.update(project=str(tmp_path / "runs"), weights_dir=str(WEIGHTS.parent))
    config["smoke"]["dataset_dir"] = str(SMOKE)
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    summary = train(
        config, mode="smoke", device="cpu", tracker=MlflowTracker("it", uri)
    )
    weights = Path(summary["save_dir"]) / "weights"
    assert (weights / "best.pt").is_file() and (weights / "last.pt").is_file()
    assert all(isinstance(v, float) for v in summary["metrics"]["overall"].values())
    client = mlflow.MlflowClient(uri)
    assert client.get_run(summary["run_id"]).data.params["seed"] == "42"
    logged = [a.path for a in client.list_artifacts(summary["run_id"], "weights")]
    assert any(path.endswith("best.pt") for path in logged)
    version = register_candidate(client, "dentvision-integration", summary["run_id"])
    alias = client.get_model_version_by_alias("dentvision-integration", "candidate")
    assert alias.version == version


def test_dvc_pipeline_is_valid():
    pytest.importorskip("dvc")
    if not (REPO / ".dvc").is_dir():
        pytest.skip("DVC not initialised (dvc init is a team decision)")
    result = subprocess.run(["dvc", "dag"], cwd=REPO, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
