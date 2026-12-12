import numpy as np
import pytest

from src.logiq import (LogIQConfig, generate_sample_logs, make_sequences,
                       prepare_features, score_robust_baseline)


def test_seeded_log_generator_and_sequence_contract():
    first = generate_sample_logs(120, seed=7)
    second = generate_sample_logs(120, seed=7)
    assert first.equals(second)
    assert first.anomaly_flag.any()
    sequences, labels, meta, scaler = make_sequences(first, seq_len=12)
    assert sequences.shape == (109, 12, 5)
    assert labels.dtype == bool and labels.any()
    assert len(meta) == len(labels)
    assert scaler.n_features_in_ == 5


def test_baseline_scores_and_config_are_valid():
    frame = score_robust_baseline(generate_sample_logs(160))
    assert frame.baseline_score.between(0, 100).all()
    assert set(frame.baseline_severity) <= {"Low", "Medium", "High", "Critical"}
    with pytest.raises(ValueError):
        LogIQConfig(alpha=.1, beta=.1, gamma=.1, delta=.1)


def test_feature_validation_rejects_missing_fields():
    with pytest.raises(ValueError, match="Missing required"):
        prepare_features(generate_sample_logs(80).drop(columns="status_code"))
