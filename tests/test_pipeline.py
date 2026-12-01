"""Automated tests for all modules: DICOM I/O, audit, preprocessing, model, masked loss, Grad-CAM, HPA, and evaluation."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.data.audit import run_dataset_audit
from src.data.io import extract_patient_id, load_medical_image
from src.models.densenet_dual_attention import DenseNet121DualAttention
from src.models.gradcam import GradCAMExplainer
from src.models.losses import MultiTaskChestXrayLoss
from src.preprocessing.pipeline import (
    ChestXrayPreprocessor,
    PreprocessingConfig,
    compare_denoisers,
)
from src.training.evaluate import run_test_evaluation
from src.training.hpa import run_hpa_study
from src.training.metrics import compute_regression_metrics, score_to_severity_grade
from src.training.trainer import run_training


def _create_synthetic_dicom(path: Path, patient_id: str = "PAT001", monochrome1: bool = True) -> None:
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    file_meta.MediaStorageSOPInstanceUID = pydicom.uid.generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset(str(path), {}, file_meta=file_meta, preamble=b"\0" * 128)
    ds.PatientID = patient_id
    ds.Modality = "CR"
    ds.Rows = 64
    ds.Columns = 64
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME1" if monochrome1 else "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    arr = np.linspace(0, 4095, 64 * 64, dtype=np.uint16).reshape(64, 64)
    ds.PixelData = arr.tobytes()
    ds.is_little_endian = True
    ds.is_implicit_VR = False
    ds.save_as(str(path))


def test_dicom_loading_and_patient_id(tmp_path: Path) -> None:
    dcm_path = tmp_path / "sample.dcm"
    _create_synthetic_dicom(dcm_path, patient_id="P_999", monochrome1=True)
    rgb, meta = load_medical_image(dcm_path)
    assert rgb.shape == (64, 64, 3)
    assert rgb.dtype == np.uint8
    assert meta["format"] == "DICOM"
    assert extract_patient_id(dcm_path, meta["patient_id"]) == "dcm_P_999"
    assert extract_patient_id(Path("00000517_001.png")) == "nih_00000517"
    assert extract_patient_id(Path("person77_bacteria_375.jpeg")) == "kermany_person77"


def test_preprocessing_and_denoiser_comparison() -> None:
    img = np.random.randint(20, 220, size=(300, 300, 3), dtype=np.uint8)
    prep = ChestXrayPreprocessor(PreprocessingConfig(image_size=224, denoiser="bilateral", enhancement="clahe"))
    stages = prep.process_stages(img)
    assert stages["resized_rgb"].shape == (224, 224, 3)
    assert stages["denoised"].shape == (224, 224)
    assert stages["enhanced"].shape == (224, 224)
    assert stages["final_rgb"].shape == (224, 224, 3)

    metrics = compare_denoisers(img, image_size=224)
    assert len(metrics) == 5
    assert {m["method"] for m in metrics} == {"none", "gaussian", "median", "bilateral", "nlm"}


def test_model_forward_masked_loss_and_gradcam() -> None:
    model = DenseNet121DualAttention(num_classes=4, pretrained=False, attention_type="dual")
    x = torch.randn(3, 3, 224, 224)
    out = model(x)
    assert out["logits"].shape == (3, 4)
    assert out["probs"].shape == (3, 4)
    assert out["severity"].shape == (3,)
    assert out["attn_feature_map"].shape == (3, 1024, 7, 7)

    # All-unmasked vs partial-masked vs all-masked severity loss
    criterion = MultiTaskChestXrayLoss(cls_loss_weight=1.0, sev_loss_weight=1.0, sev_loss_type="smooth_l1")
    targets = torch.tensor([0, 1, 2], dtype=torch.long)
    sev_targets = torch.tensor([1.5, 0.0, 4.2], dtype=torch.float32)

    loss_none, stats_none = criterion(out["logits"], out["severity"], targets, sev_targets, torch.tensor([False, False, False]))
    assert torch.isfinite(loss_none)
    assert stats_none["sev"] == 0.0 and stats_none["sev_valid_count"] == 0

    loss_partial, stats_partial = criterion(out["logits"], out["severity"], targets, sev_targets, torch.tensor([True, False, True]))
    assert torch.isfinite(loss_partial)
    assert stats_partial["sev_valid_count"] == 2
    loss_partial.backward()

    # Grad-CAM on both heads
    explainer = GradCAMExplainer(model)
    base_rgb = np.full((224, 224, 3), 128, dtype=np.uint8)
    cam_cls = explainer.generate(x[:1], base_rgb, target_head="classification")
    cam_sev = explainer.generate(x[:1], base_rgb, target_head="severity")
    assert cam_cls.shape == (224, 224, 3) and cam_cls.dtype == np.uint8
    assert cam_sev.shape == (224, 224, 3) and cam_sev.dtype == np.uint8


def test_regression_metrics_and_threshold_grading() -> None:
    empty_reg = compute_regression_metrics([1.0, 2.0], [1.5, 2.5], [False, False])
    assert empty_reg["has_severity_gt"] is False
    assert empty_reg["mae"] is None and empty_reg["rmse"] is None

    valid_reg = compute_regression_metrics([1.0, 3.0, 5.0], [1.5, 2.5, 5.0], [True, False, True])
    assert valid_reg["has_severity_gt"] is True
    assert valid_reg["valid_count"] == 2
    assert np.isclose(valid_reg["mae"], 0.25)

    assert score_to_severity_grade(3.0, None) is None
    thresholds = {"Mild": [0.0, 2.0], "Moderate": [2.0, 5.0], "Severe": [5.0, 10.0]}
    assert score_to_severity_grade(3.2, thresholds) == "Moderate"


def test_end_to_end_smoke_pipeline(tmp_path: Path) -> None:
    # Build tiny synthetic dataset with PNG + DICOM + 1 cross-class duplicate + 1 multi-class patient
    from PIL import Image

    data_dir = tmp_path / "data"
    out_dir = tmp_path / "outputs"
    for cls in ("Normal", "Pneumonia"):
        (data_dir / cls).mkdir(parents=True)

    for i in range(6):
        arr = np.full((64, 64, 3), 40 + i * 10, dtype=np.uint8)
        Image.fromarray(arr).save(data_dir / "Normal" / f"0000010{i}_000.png")
    for i in range(6):
        arr = np.full((64, 64, 3), 120 + i * 10, dtype=np.uint8)
        Image.fromarray(arr).save(data_dir / "Pneumonia" / f"0000020{i}_000.png")

    # Add a DICOM sample
    _create_synthetic_dicom(data_dir / "Normal" / "extra_01.dcm", patient_id="DCM_101")

    # Add conflicting cross-class duplicate
    dup_arr = np.full((64, 64, 3), 200, dtype=np.uint8)
    Image.fromarray(dup_arr).save(data_dir / "Normal" / "dup_a.png")
    Image.fromarray(dup_arr).save(data_dir / "Pneumonia" / "dup_b.png")

    manifest_df, summary = run_dataset_audit(data_dir=data_dir, outputs_dir=out_dir, seed=42)
    assert summary["cross_class_duplicate_groups"] == 1
    assert summary["cross_class_duplicate_images"] == 2
    assert sum(summary["patient_leakage_overlap"].values()) == 0

    cfg = load_config(PROJECT_ROOT / "configs" / "default.yaml")
    cfg["data"]["data_dir"] = str(data_dir)
    cfg["data"]["outputs_dir"] = str(out_dir)
    cfg["model"]["pretrained"] = False
    cfg["training"]["epochs"] = 1
    cfg["training"]["batch_size"] = 4
    cfg["training"]["num_workers"] = 0
    cfg["training"]["use_amp"] = False
    cfg["hpa"]["n_trials"] = 1
    cfg["hpa"]["epochs_per_trial"] = 1

    hpa_res = run_hpa_study(cfg, manifest_df, out_dir=out_dir / "hpa")
    assert "best_params" in hpa_res
    assert (out_dir / "hpa" / "optuna_trials.csv").exists()

    train_res = run_training(cfg, manifest_df, run_dir=out_dir / "training")
    assert Path(train_res["checkpoint_path"]).exists()

    eval_rep = run_test_evaluation(
        cfg, manifest_df, checkpoint_path=Path(train_res["checkpoint_path"]), out_dir=out_dir / "evaluation"
    )
    assert "accuracy" in eval_rep["metrics"]
    assert (out_dir / "evaluation" / "confusion_matrix.png").exists()
    assert (out_dir / "evaluation" / "evaluation_report.json").exists()
