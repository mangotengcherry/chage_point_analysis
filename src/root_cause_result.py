"""
Root Cause Analysis Pipeline 결과 데이터 클래스
4단계 파이프라인 각 단계의 결과를 저장하는 구조체 정의
"""
from dataclasses import dataclass, field
import numpy as np
import pandas as pd


@dataclass
class Stage1Result:
    """Stage 1: BIN Screening 결과"""
    changed_bin_indices: np.ndarray      # 변경된 BIN 인덱스 배열
    changed_bin_names: list
    n_changed: int
    voting_matrix: np.ndarray            # (n_features, 3) - 각 검정별 투표 결과
    p_values: dict = field(default_factory=dict)  # {"ttest": array, "ks": array, "mannwhitney": array}
    execution_time: float = 0.0


@dataclass
class ANOVATestRecord:
    """단일 ANOVA/Kruskal-Wallis 검정 결과"""
    bin_idx: int
    bin_name: str
    step_name: str
    factor_name: str
    test_type: str           # "anova" or "kruskal_wallis"
    p_value_raw: float
    p_value_fdr: float = 1.0
    is_significant: bool = False
    eta_squared: float = 0.0
    is_practically_significant: bool = False
    n_groups: int = 0


@dataclass
class Stage2Result:
    """Stage 2: Hierarchical ANOVA/KW + FDR 결과"""
    all_tests: list
    significant_tests: list
    n_total_tests: int
    n_significant_after_fdr: int = 0
    n_significant_after_effect_size: int = 0
    significant_combinations: pd.DataFrame = None
    execution_time: float = 0.0


@dataclass
class SHAPContribution:
    """단일 SHAP 기여도 항목"""
    bin_idx: int
    bin_name: str
    feature_name: str        # 인코딩된 feature 이름
    step_name: str
    factor_name: str
    shap_importance: float


@dataclass
class Stage3Result:
    """Stage 3: XGBoost/SHAP Root Cause 랭킹 결과"""
    contributions: list
    top_contributors_per_bin: dict = field(default_factory=dict)
    model_performance: dict = field(default_factory=dict)
    execution_time: float = 0.0


@dataclass
class EquipmentClassification:
    """단일 설비 분류 결과"""
    bin_idx: int
    bin_name: str
    step_name: str
    factor_name: str
    equipment_value: str
    classification: str       # "Good", "Bad", "Good (Best)"
    p_value: float
    mean_bin_value: float
    best_equipment: str
    best_mean_value: float


@dataclass
class Stage4Result:
    """Stage 4: Post-hoc 설비 분류 결과"""
    classifications: list
    classification_table: pd.DataFrame = None
    n_bad_equipment: int = 0
    n_good_equipment: int = 0
    execution_time: float = 0.0


@dataclass
class RootCauseResult:
    """4단계 Root Cause Analysis 전체 결과"""
    stage1: Stage1Result
    stage2: Stage2Result
    stage3: Stage3Result
    stage4: Stage4Result
    total_execution_time: float = 0.0

    def summary(self) -> str:
        """전체 결과 요약 텍스트"""
        lines = [
            "=" * 70,
            "  Root Cause Analysis Pipeline 결과 요약",
            "=" * 70,
            f"\n[Stage 1] BIN Screening (2+ StatTests 투표)",
            f"  변경 BIN 검출: {self.stage1.n_changed}개",
            f"  실행 시간: {self.stage1.execution_time:.3f}s",
            f"\n[Stage 2] ANOVA/Kruskal-Wallis + FDR 보정",
            f"  총 검정 횟수: {self.stage2.n_total_tests:,}",
            f"  FDR 보정 후 유의: {self.stage2.n_significant_after_fdr}",
            f"  효과크기 필터 후: {self.stage2.n_significant_after_effect_size}",
            f"  실행 시간: {self.stage2.execution_time:.3f}s",
            f"\n[Stage 3] XGBoost/SHAP Root Cause 랭킹",
            f"  분석 BIN 수: {len(self.stage3.top_contributors_per_bin)}",
            f"  실행 시간: {self.stage3.execution_time:.3f}s",
            f"\n[Stage 4] Post-hoc 설비 분류",
            f"  Bad 설비: {self.stage4.n_bad_equipment}",
            f"  Good 설비: {self.stage4.n_good_equipment}",
            f"  실행 시간: {self.stage4.execution_time:.3f}s",
            f"\n총 파이프라인 실행 시간: {self.total_execution_time:.3f}s",
        ]
        return "\n".join(lines)
