"""
Isolation Forest + Feature Contribution 기반 변경점 탐지기 (Wafer 기반)
Ref 그룹으로 정상 분포를 학습한 뒤, Feature별로 Ref 값으로 교체했을 때
이상도가 얼마나 감소하는지로 변경 기여도를 산출한다.
"""
import numpy as np
from sklearn.ensemble import IsolationForest
from .base import BaseDetector, DetectionResult


class IsolationForestDetector(BaseDetector):
    """Isolation Forest + Feature Contribution 기반 탐지기"""

    name = "Isolation Forest"

    def __init__(
        self,
        n_estimators: int = 200,
        contamination: float = 0.05,
        max_features: float = 1.0,
        threshold_multiplier: float = 1.5,
        n_permutations: int = 5,
        random_state: int = 42,
    ):
        self.n_estimators = n_estimators
        self.contamination = contamination
        self.max_features = max_features
        self.threshold_multiplier = threshold_multiplier
        self.n_permutations = n_permutations
        self.random_state = random_state

    def detect_feature(self, ref_values, comp_values) -> DetectionResult:
        """다변량 방법이므로 stub 구현"""
        return DetectionResult(confidence=0.0, is_detected=False)

    def detect_all(self, dataset) -> list:
        """Isolation Forest 학습 + Feature Contribution으로 변경점 탐지"""
        ref_matrix = dataset.ref_data     # (n_ref, n_features)
        comp_matrix = dataset.comp_data   # (n_comp, n_features)
        n_features = ref_matrix.shape[1]
        n_comp = comp_matrix.shape[0]

        # Ref 기준 표준화
        ref_mean = np.mean(ref_matrix, axis=0, keepdims=True)
        ref_std = np.std(ref_matrix, axis=0, keepdims=True)
        ref_std[ref_std < 1e-10] = 1e-10
        ref_scaled = (ref_matrix - ref_mean) / ref_std
        comp_scaled = (comp_matrix - ref_mean) / ref_std

        # Isolation Forest를 Ref 데이터로 학습
        iso_forest = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            max_features=self.max_features,
            random_state=self.random_state,
        )
        iso_forest.fit(ref_scaled)

        # Comp 데이터의 baseline 이상도 스코어
        # score_samples: 높을수록 정상, 낮을수록 이상
        baseline_scores = iso_forest.score_samples(comp_scaled)  # (n_comp,)
        baseline_mean = np.mean(baseline_scores)

        # Feature Contribution: Feature별로 Ref 값으로 교체하여 기여도 측정
        # 변경된 Feature를 정상(Ref) 값으로 되돌리면 이상도가 감소(스코어 상승)
        rng = np.random.RandomState(self.random_state)
        feature_importance = np.zeros(n_features)

        for j in range(n_features):
            replace_means = []
            for _ in range(self.n_permutations):
                comp_replaced = comp_scaled.copy()
                # Feature j를 Ref 분포에서 랜덤 샘플링하여 교체
                ref_samples = ref_scaled[rng.choice(ref_scaled.shape[0], n_comp, replace=True), j]
                comp_replaced[:, j] = ref_samples
                replaced_scores = iso_forest.score_samples(comp_replaced)
                replace_means.append(np.mean(replaced_scores))

            # importance = Ref로 교체 후 스코어 - baseline 스코어
            # 양수: 해당 Feature가 이상도에 기여 (교체 시 정상화)
            feature_importance[j] = np.mean(replace_means) - baseline_mean

        # IQR 기반 임계치
        q75 = np.percentile(feature_importance, 75)
        q25 = np.percentile(feature_importance, 25)
        iqr = q75 - q25
        threshold = q75 + self.threshold_multiplier * iqr

        # 결과 생성
        results = []
        for i in range(n_features):
            score = feature_importance[i]
            is_detected = bool(score > threshold)
            confidence = min(score / (threshold * 2), 1.0) if threshold > 0 else 0.0
            confidence = min(max(confidence, 0.0), 1.0)

            results.append(DetectionResult(
                feature_index=i,
                is_detected=is_detected,
                confidence=float(confidence),
                method_name=self.name,
                extra={
                    "feature_contribution": float(score),
                    "threshold": float(threshold),
                    "baseline_anomaly_score": float(baseline_mean),
                },
            ))

        return results
