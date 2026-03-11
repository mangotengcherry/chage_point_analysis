"""Isolation Forest + Permutation Importance 탐지기 테스트"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pytest
from src.detectors.isolation_forest import IsolationForestDetector
from src.detectors.base import DetectionResult


class _SmallDataset:
    """테스트용 소형 데이터셋"""
    def __init__(self, ref_data, comp_data, labels=None):
        self.ref_data = ref_data
        self.comp_data = comp_data
        n_features = ref_data.shape[1]
        self.labels = labels if labels is not None else np.zeros(n_features)
        self.feature_names = [f"BIN{i}" for i in range(n_features)]


@pytest.fixture
def clear_shift_dataset():
    """명확한 mean shift가 있는 소형 데이터셋"""
    rng = np.random.RandomState(42)
    n_ref, n_comp, n_features = 100, 20, 20
    n_anomaly = 5

    ref = rng.normal(0, 1, (n_ref, n_features))
    comp = rng.normal(0, 1, (n_comp, n_features))

    # 처음 5개 feature에 큰 mean shift 주입
    labels = np.zeros(n_features)
    for j in range(n_anomaly):
        comp[:, j] += 5.0  # 5-sigma shift
        labels[j] = 1

    return _SmallDataset(ref, comp, labels)


@pytest.fixture
def no_change_dataset():
    """변경이 없는 데이터셋"""
    rng = np.random.RandomState(42)
    ref = rng.normal(0, 1, (100, 20))
    comp = rng.normal(0, 1, (20, 20))
    return _SmallDataset(ref, comp)


class TestIsolationForestDetector:
    def test_result_types(self, clear_shift_dataset):
        """detect_all이 올바른 길이의 DetectionResult 리스트를 반환하는지"""
        detector = IsolationForestDetector(n_estimators=50, n_permutations=2, random_state=42)
        results = detector.detect_all(clear_shift_dataset)
        assert len(results) == clear_shift_dataset.ref_data.shape[1]
        assert all(isinstance(r, DetectionResult) for r in results)

    def test_detect_clear_shift(self, clear_shift_dataset):
        """명확한 mean shift를 탐지하는지"""
        detector = IsolationForestDetector(n_estimators=50, n_permutations=3, random_state=42)
        results = detector.detect_all(clear_shift_dataset)

        detected_indices = {r.feature_index for r in results if r.is_detected}
        anomaly_indices = set(np.where(clear_shift_dataset.labels == 1)[0])

        # 5-sigma shift이므로 일부는 탐지해야 함
        tp = len(detected_indices & anomaly_indices)
        assert tp >= 2, f"5-sigma shift 중 {tp}/5개만 탐지"

    def test_confidence_range(self, clear_shift_dataset):
        """모든 confidence가 [0, 1] 범위인지"""
        detector = IsolationForestDetector(n_estimators=50, n_permutations=2, random_state=42)
        results = detector.detect_all(clear_shift_dataset)
        for r in results:
            assert 0.0 <= r.confidence <= 1.0, f"Feature {r.feature_index}: confidence={r.confidence}"

    def test_feature_index_assignment(self, clear_shift_dataset):
        """feature_index가 올바르게 할당되는지"""
        detector = IsolationForestDetector(n_estimators=50, n_permutations=2, random_state=42)
        results = detector.detect_all(clear_shift_dataset)
        indices = [r.feature_index for r in results]
        assert indices == list(range(clear_shift_dataset.ref_data.shape[1]))

    def test_method_name(self, clear_shift_dataset):
        """method_name이 올바른지"""
        detector = IsolationForestDetector(n_estimators=50, n_permutations=2, random_state=42)
        results = detector.detect_all(clear_shift_dataset)
        assert all(r.method_name == "Isolation Forest" for r in results)

    def test_extra_metadata(self, clear_shift_dataset):
        """extra dict에 필요한 메타데이터가 포함되는지"""
        detector = IsolationForestDetector(n_estimators=50, n_permutations=2, random_state=42)
        results = detector.detect_all(clear_shift_dataset)
        for r in results:
            assert "feature_contribution" in r.extra
            assert "threshold" in r.extra
            assert "baseline_anomaly_score" in r.extra

    def test_detect_feature_stub(self):
        """detect_feature가 기본값을 반환하는지"""
        detector = IsolationForestDetector()
        ref = np.random.randn(100)
        comp = np.random.randn(20)
        result = detector.detect_feature(ref, comp)
        assert not result.is_detected
        assert result.confidence == 0.0

    def test_no_crash_constant_features(self):
        """상수 feature(분산=0)에서 크래시가 없는지"""
        ref = np.zeros((50, 10))
        comp = np.zeros((10, 10))
        dataset = _SmallDataset(ref, comp)
        detector = IsolationForestDetector(n_estimators=20, n_permutations=2, random_state=42)
        results = detector.detect_all(dataset)
        assert len(results) == 10
