"""
SHAP + XGBoost Feature Importance 기반 변경점 탐지기 (Wafer 기반)
Bootstrap Feature Subsampling으로 다수의 XGBoost 모델을 학습하고,
SHAP 값을 집계하여 Feature별 중요도를 산출한다.
단일 모델로는 소수 Feature만 사용하는 문제를 해결.
"""
import numpy as np
import xgboost as xgb
import shap
from .base import BaseDetector, DetectionResult


class SHAPXGBoostDetector(BaseDetector):
    """SHAP + XGBoost Bootstrap Feature Importance 기반 탐지기"""

    name = "SHAP+XGBoost"

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 4,
        learning_rate: float = 0.1,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        threshold_multiplier: float = 1.5,
        n_rounds: int = 50,
        features_per_round: int = 50,
        random_state: int = 42,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.threshold_multiplier = threshold_multiplier
        self.n_rounds = n_rounds
        self.features_per_round = features_per_round
        self.random_state = random_state

    def detect_feature(self, ref_values, comp_values) -> DetectionResult:
        """다변량 방법이므로 stub 구현"""
        return DetectionResult(confidence=0.0, is_detected=False)

    def detect_all(self, dataset) -> list:
        """Bootstrap Feature Subsampling + XGBoost SHAP으로 변경점 탐지"""
        ref_matrix = dataset.ref_data     # (n_ref, n_features)
        comp_matrix = dataset.comp_data   # (n_comp, n_features)
        n_features = ref_matrix.shape[1]

        # Ref 기준 표준화
        ref_mean = np.mean(ref_matrix, axis=0, keepdims=True)
        ref_std = np.std(ref_matrix, axis=0, keepdims=True)
        ref_std[ref_std < 1e-10] = 1e-10
        ref_scaled = (ref_matrix - ref_mean) / ref_std
        comp_scaled = (comp_matrix - ref_mean) / ref_std

        # 분류 데이터셋 구성: Ref=0, Comp=1
        X = np.vstack([ref_scaled, comp_scaled])
        y = np.array([0] * ref_scaled.shape[0] + [1] * comp_scaled.shape[0])

        # 클래스 불균형 처리
        scale_pos_weight = ref_scaled.shape[0] / max(comp_scaled.shape[0], 1)

        # Bootstrap Feature Subsampling: 여러 라운드에 걸쳐 SHAP 값 집계
        rng = np.random.RandomState(self.random_state)
        shap_accumulator = np.zeros(n_features)
        shap_count = np.zeros(n_features)
        feat_per_round = min(self.features_per_round, n_features)

        for r in range(self.n_rounds):
            # 랜덤 Feature 서브셋 선택
            feat_idx = rng.choice(n_features, feat_per_round, replace=False)
            X_sub = X[:, feat_idx]

            model = xgb.XGBClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                subsample=self.subsample,
                colsample_bytree=self.colsample_bytree,
                scale_pos_weight=scale_pos_weight,
                random_state=self.random_state + r,
                eval_metric="logloss",
                verbosity=0,
            )
            model.fit(X_sub, y)

            # SHAP 값 계산
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_sub)
            mean_abs_shap = np.mean(np.abs(shap_values), axis=0)

            # 원래 Feature 인덱스에 누적
            shap_accumulator[feat_idx] += mean_abs_shap
            shap_count[feat_idx] += 1

        # 평균 SHAP 산출
        shap_count[shap_count == 0] = 1
        mean_shap = shap_accumulator / shap_count

        # IQR 기반 임계치
        q75 = np.percentile(mean_shap, 75)
        q25 = np.percentile(mean_shap, 25)
        iqr = q75 - q25
        threshold = q75 + self.threshold_multiplier * iqr

        # 결과 생성
        results = []
        for i in range(n_features):
            score = mean_shap[i]
            is_detected = bool(score > threshold)
            confidence = min(score / (threshold * 2), 1.0) if threshold > 0 else 0.0
            confidence = min(max(confidence, 0.0), 1.0)

            results.append(DetectionResult(
                feature_index=i,
                is_detected=is_detected,
                confidence=float(confidence),
                method_name=self.name,
                extra={
                    "shap_importance": float(score),
                    "threshold": float(threshold),
                },
            ))

        return results
