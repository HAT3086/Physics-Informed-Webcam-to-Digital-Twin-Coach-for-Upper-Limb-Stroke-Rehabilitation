"""Unit tests for Week-4 datasets, causal TCN/Transformer models, metrics, and checkpoints."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from rehab_coach.config import TrainConfig
from rehab_coach.data.features import TrialFeatureBundle
from rehab_coach.models.dataset import (
    CausalWindowDataset,
    FeatureStandardizer,
    compute_class_weights,
    extract_feature_matrix,
    feature_dim,
)
from rehab_coach.models.metrics import (
    binary_roc_auc,
    confusion_matrix,
    evaluate_predictions,
)
from rehab_coach.models.tcn import TemporalConvNet
from rehab_coach.models.trainer import (
    build_model,
    load_checkpoint,
    save_checkpoint,
    train_single_fold,
)
from rehab_coach.models.transformer import TemporalTransformer


def _make_bundle(subject_id: str, cohort: str, n_frames: int, seed: int = 0) -> TrialFeatureBundle:
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 4, size=n_frames, dtype=np.int64)
    # Give each class a tiny separable bias so training signal is well-behaved
    world_xyz = rng.normal(0.0, 0.05, size=(n_frames, 9, 3)).astype(np.float32)
    qpos = rng.normal(0.0, 0.1, size=(n_frames, 13)).astype(np.float32)
    qvel = rng.normal(0.0, 0.1, size=(n_frames, 13)).astype(np.float32)
    qfrc = rng.normal(0.0, 5.0, size=(n_frames, 13)).astype(np.float32)
    qfrc[:, 0] += (labels == 3).astype(np.float32) * 20.0
    return TrialFeatureBundle(
        subject_id=subject_id,
        cohort=cohort,
        task_name="syn_task",
        active_side="right",
        timestamps=np.arange(n_frames, dtype=np.float64) / 30.0,
        labels=labels,
        world_xyz=world_xyz,
        biomech_metrics=np.zeros((n_frames, 9), dtype=np.float32),
        qpos=qpos,
        qvel=qvel,
        qacc=np.zeros((n_frames, 13), dtype=np.float32),
        qfrc_inverse=qfrc,
        region_overloads=np.zeros((n_frames, 5), dtype=np.float32),
        ik_error_m=np.zeros(n_frames, dtype=np.float32),
    )


def test_feature_matrices_and_standardizer() -> None:
    b = _make_bundle("H01", "healthy", 30, seed=1)
    assert extract_feature_matrix(b, "raw_xyz").shape == (30, 27)
    assert extract_feature_matrix(b, "ik_kinematics").shape == (30, 26)
    assert extract_feature_matrix(b, "physics_informed").shape == (30, 39)
    assert feature_dim("raw_xyz") == 27
    assert feature_dim("ik_kinematics") == 26
    assert feature_dim("physics_informed") == 39

    # Constant channel should not divide by zero
    b.qvel[:, 5] = 3.14
    scaler = FeatureStandardizer.fit([b], "ik_kinematics")
    z = scaler.transform(extract_feature_matrix(b, "ik_kinematics"))
    assert np.all(np.isfinite(z))
    assert np.allclose(z.mean(axis=0), 0.0, atol=1e-5)
    assert np.isclose(scaler.std[13 + 5], 1.0, atol=1e-6)


def test_causal_window_dataset_padding_and_isolation() -> None:
    b1 = _make_bundle("H01", "healthy", 12, seed=2)
    b2 = _make_bundle("H02", "healthy", 10, seed=3)
    scaler = FeatureStandardizer.fit([b1, b2], "physics_informed")

    ds = CausalWindowDataset([b1, b2], "physics_informed", scaler, window_size=5, stride=1)
    assert len(ds) == 22

    # Frame 0 edge-pads by repeating frame 0 across all W slots
    x0, y0 = ds[0]
    assert x0.shape == (5, 39)
    assert int(y0.item()) == int(b1.labels[0])
    assert torch.allclose(x0[0], x0[-1], atol=1e-6)

    # First frame of trial 2 must NOT contain any frames from trial 1
    x_t2, y_t2 = ds[12]
    assert int(y_t2.item()) == int(b2.labels[0])
    assert torch.allclose(x_t2[0], x_t2[-1], atol=1e-6)

    # Modifying future frame t+1 must NOT alter window t
    b1_mod = _make_bundle("H01", "healthy", 12, seed=2)
    b1_mod.qfrc_inverse[6:] += 999.0
    ds_mod = CausalWindowDataset([b1_mod, b2], "physics_informed", scaler, window_size=5, stride=1)
    assert torch.allclose(ds[5][0], ds_mod[5][0], atol=1e-6)
    assert not torch.allclose(ds[6][0], ds_mod[6][0], atol=1e-3)

    w = compute_class_weights(np.array([0, 0, 0, 0, 1, 2, 3]), num_classes=4, power=0.5)
    assert w.shape == (4,)
    assert torch.isclose(w.mean(), torch.tensor(1.0), atol=1e-5)
    assert w[1] > w[0]

    # Vectorized batcher matches per-index __getitem__ bit-for-bit
    batcher = ds.to_batcher(torch.device("cpu"))
    xs, ys = zip(*list(batcher.iter_batches(batch_size=7, shuffle=False)))
    x_cat = torch.cat(list(xs), dim=0)
    y_cat = torch.cat(list(ys), dim=0)
    x_ref = torch.stack([ds[i][0] for i in range(len(ds))], dim=0)
    y_ref = torch.stack([ds[i][1] for i in range(len(ds))], dim=0)
    assert torch.equal(x_cat, x_ref)
    assert torch.equal(y_cat, y_ref)


def test_tcn_and_transformer_shapes_gradients_and_tcn_causality() -> None:
    torch.manual_seed(0)
    x = torch.randn(4, 45, 39)

    for m_type in ("tcn", "transformer"):
        model = build_model(m_type, in_dim=39, num_classes=4, hidden_dim=32, dropout=0.1)
        out = model(x)
        assert out.shape == (4, 4)
        assert torch.all(torch.isfinite(out))
        loss = out.sum()
        loss.backward()
        grad_norm = sum(float(p.grad.abs().sum().item()) for p in model.parameters() if p.grad is not None)
        assert grad_norm > 0.0

    # Strict causality check on TemporalConvNet.forward_features
    tcn = TemporalConvNet(in_dim=39, num_classes=4, hidden_dim=32, num_blocks=4, dropout=0.0).eval()
    x_a = torch.randn(2, 45, 39)
    x_b = x_a.clone()
    x_b[:, 21:, :] += 50.0  # perturb future only
    with torch.inference_mode():
        f_a = tcn.forward_features(x_a)
        f_b = tcn.forward_features(x_b)
    assert torch.allclose(f_a[:, :, :21], f_b[:, :, :21], atol=1e-6)
    assert not torch.allclose(f_a[:, :, 21:], f_b[:, :, 21:], atol=1e-4)

    # Ensure TemporalTransformer runs directly in eval mode
    tr = TemporalTransformer(in_dim=26, num_classes=4, d_model=32, nhead=4, num_layers=2).eval()
    with torch.inference_mode():
        assert tr(torch.randn(2, 45, 26)).shape == (2, 4)


def test_metrics_exact_and_missing_class_safe() -> None:
    y_true = np.array([0, 1, 2, 3, 0, 2])
    probs_perfect = np.eye(4)[y_true]
    m_perf = evaluate_predictions(y_true, probs_perfect)
    assert m_perf["macro_f1"] == pytest.approx(1.0)
    assert m_perf["macro_auroc"] == pytest.approx(1.0)
    assert m_perf["any_comp_auroc"] == pytest.approx(1.0)

    # Tied score exact WMW AUC = 0.5
    assert binary_roc_auc(np.array([0, 0, 1, 1]), np.array([0.5, 0.5, 0.5, 0.5])) == pytest.approx(0.5)
    # Missing class returns NaN without crashing
    cm = confusion_matrix(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]), num_classes=4)
    assert cm[0, 0] == 1 and cm[0, 1] == 1 and cm[1, 1] == 2
    m_miss = evaluate_predictions(np.array([0, 0, 1, 1]), np.array([[0.9, 0.1, 0, 0], [0.4, 0.6, 0, 0], [0.2, 0.8, 0, 0], [0.1, 0.9, 0, 0]]))
    assert np.isnan(m_miss["per_class"]["trunk_rotation"]["ovr_auroc"])
    assert np.isfinite(m_miss["macro_auroc"])


def test_train_single_fold_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    train_b = [_make_bundle("H01", "healthy", 30, seed=10), _make_bundle("P01", "stroke", 30, seed=11)]
    val_b = [_make_bundle("H02", "healthy", 25, seed=12)]
    cfg = TrainConfig(window_size=12, train_stride=2, eval_stride=1, batch_size=16, epochs=1, hidden_dim=32)

    res = train_single_fold(
        train_bundles=train_b,
        val_bundles=val_b,
        model_type="tcn",
        feature_set="physics_informed",
        cfg=cfg,
        device=torch.device("cpu"),
    )
    assert res.val_probs.shape == (25, 4)
    assert np.all(np.isfinite(res.val_probs))
    assert np.allclose(res.val_probs.sum(axis=1), 1.0, atol=1e-5)

    ckpt_path = tmp_path / "model.pth"
    save_checkpoint(
        path=ckpt_path,
        model=res.model,
        standardizer=res.standardizer,
        model_type="tcn",
        feature_set="physics_informed",
        window_size=cfg.window_size,
        hidden_dim=cfg.hidden_dim,
        dropout=cfg.dropout,
    )
    loaded_model, loaded_scaler, meta = load_checkpoint(ckpt_path, device="cpu")
    assert meta["feature_set"] == "physics_informed"
    assert np.allclose(loaded_scaler.mean, res.standardizer.mean, atol=1e-6)

    dummy = torch.randn(2, cfg.window_size, 39)
    res.model.eval()
    with torch.inference_mode():
        assert torch.allclose(res.model(dummy), loaded_model(dummy), atol=1e-6)
