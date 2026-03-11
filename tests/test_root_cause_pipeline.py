"""Root Cause Analysis Pipeline 단위/통합 테스트"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pytest
from src.process_data_generation import ProcessDataGenerator, RootCauseDataset
from src.root_cause_pipeline import RootCauseAnalysisPipeline
from src.root_cause_result import (
    Stage1Result, Stage2Result, Stage3Result, Stage4Result, RootCauseResult,
)


@pytest.fixture
def small_dataset():
    """소형 합성 데이터셋 (빠른 테스트용)"""
    gen = ProcessDataGenerator(
        n_ref=200,
        n_comp=50,
        n_features=30,
        n_steps=5,
        n_equipment_per_step=3,
        n_factors=2,
        n_bad_combinations=3,
        effect_sizes=(2.0, 3.0),
        random_state=42,
    )
    return gen.generate()


@pytest.fixture
def pipeline():
    """기본 파이프라인 인스턴스"""
    return RootCauseAnalysisPipeline(
        alpha=0.05,
        voting_threshold=2,
        eta_squared_min=0.01,
        xgb_n_estimators=30,
        xgb_max_depth=3,
        shap_top_n_bins=10,
        random_state=42,
        verbose=False,
    )


class TestProcessDataGenerator:
    def test_generate_shapes(self):
        gen = ProcessDataGenerator(
            n_ref=100, n_comp=30, n_features=20,
            n_steps=3, n_factors=1, random_state=42,
        )
        ds = gen.generate()
        assert ds.ref_data.shape == (100, 20)
        assert ds.comp_data.shape == (30, 20)
        assert len(ds.feature_names) == 20
        assert ds.bin_labels.shape == (20,)

    def test_ground_truth_exists(self):
        gen = ProcessDataGenerator(
            n_ref=100, n_comp=30, n_features=20,
            n_steps=3, n_bad_combinations=2, random_state=42,
        )
        ds = gen.generate()
        assert len(ds.ground_truth.bad_combinations) > 0
        assert ds.ground_truth.affected_bin_indices.sum() > 0

    def test_process_metadata(self):
        gen = ProcessDataGenerator(
            n_ref=50, n_comp=20, n_features=10,
            n_steps=3, n_factors=2, n_equipment_per_step=3,
            random_state=42,
        )
        ds = gen.generate()
        pm = ds.process_metadata
        assert len(pm.step_names) == 3
        assert len(pm.factor_names) == 2
        assert len(pm.process_info) == (50 + 20) * 3 * 2

    def test_data_range(self):
        gen = ProcessDataGenerator(n_ref=100, n_comp=30, random_state=42)
        ds = gen.generate()
        assert ds.ref_data.min() >= 0
        assert ds.ref_data.max() <= 100
        assert ds.comp_data.min() >= 0
        assert ds.comp_data.max() <= 100


class TestStage1:
    def test_stage1_returns_correct_type(self, small_dataset, pipeline):
        result = pipeline._run_stage1(
            small_dataset.ref_data,
            small_dataset.comp_data,
            small_dataset.feature_names,
        )
        assert isinstance(result, Stage1Result)
        assert result.voting_matrix.shape == (30, 3)

    def test_stage1_detects_changed_bins(self, small_dataset, pipeline):
        result = pipeline._run_stage1(
            small_dataset.ref_data,
            small_dataset.comp_data,
            small_dataset.feature_names,
        )
        # ground truth에서 affected인 BIN 중 일부가 검출되어야 함
        gt_affected = set(np.where(small_dataset.bin_labels == 1)[0])
        detected = set(result.changed_bin_indices)
        if gt_affected:
            tp = len(gt_affected & detected)
            assert tp > 0, f"Ground truth BINs {gt_affected}이 하나도 검출되지 않음"

    def test_stage1_no_change(self, pipeline):
        """변경 없는 데이터에서 검출 최소화"""
        rng = np.random.RandomState(42)
        ref = rng.normal(0, 1, (200, 20))
        comp = rng.normal(0, 1, (50, 20))
        names = [f"BIN{i}" for i in range(20)]
        result = pipeline._run_stage1(ref, comp, names)
        # 완전히 0일 수는 없지만 매우 적어야 함
        assert result.n_changed <= 5, f"변경 없는 데이터에서 {result.n_changed}개 검출"


class TestStage2:
    def test_stage2_reduces_tests(self, small_dataset, pipeline):
        """검정 횟수가 brute-force 대비 감소하는지"""
        stage1 = pipeline._run_stage1(
            small_dataset.ref_data,
            small_dataset.comp_data,
            small_dataset.feature_names,
        )
        stage2 = pipeline._run_stage2(
            small_dataset.comp_data,
            small_dataset.feature_names,
            stage1,
            small_dataset.process_metadata,
        )
        brute_force = 30 * 5 * 2  # n_features * n_steps * n_factors
        assert stage2.n_total_tests <= brute_force
        if stage1.n_changed < 30:
            assert stage2.n_total_tests < brute_force

    def test_stage2_fdr_correction(self, small_dataset, pipeline):
        stage1 = pipeline._run_stage1(
            small_dataset.ref_data,
            small_dataset.comp_data,
            small_dataset.feature_names,
        )
        stage2 = pipeline._run_stage2(
            small_dataset.comp_data,
            small_dataset.feature_names,
            stage1,
            small_dataset.process_metadata,
        )
        # FDR 보정 후 유의 수 <= raw 유의 수
        n_raw_sig = sum(1 for t in stage2.all_tests if t.p_value_raw < 0.05)
        assert stage2.n_significant_after_fdr <= n_raw_sig

    def test_stage2_empty_stage1(self, small_dataset, pipeline):
        """Stage 1에서 검출 없으면 Stage 2 스킵"""
        empty_stage1 = Stage1Result(
            changed_bin_indices=np.array([], dtype=int),
            changed_bin_names=[],
            n_changed=0,
            voting_matrix=np.zeros((30, 3)),
        )
        stage2 = pipeline._run_stage2(
            small_dataset.comp_data,
            small_dataset.feature_names,
            empty_stage1,
            small_dataset.process_metadata,
        )
        assert stage2.n_total_tests == 0


class TestStage3:
    def test_stage3_returns_contributions(self, small_dataset, pipeline):
        stage1 = pipeline._run_stage1(
            small_dataset.ref_data,
            small_dataset.comp_data,
            small_dataset.feature_names,
        )
        stage2 = pipeline._run_stage2(
            small_dataset.comp_data,
            small_dataset.feature_names,
            stage1,
            small_dataset.process_metadata,
        )
        stage3 = pipeline._run_stage3(
            small_dataset.comp_data,
            small_dataset.feature_names,
            stage2,
            small_dataset.process_metadata,
        )
        assert isinstance(stage3, Stage3Result)
        # 유의한 조합이 있으면 기여도가 산출되어야 함
        if stage2.significant_tests:
            assert len(stage3.contributions) > 0

    def test_stage3_empty_stage2(self, small_dataset, pipeline):
        empty_stage2 = Stage2Result(
            all_tests=[], significant_tests=[],
            n_total_tests=0,
        )
        stage3 = pipeline._run_stage3(
            small_dataset.comp_data,
            small_dataset.feature_names,
            empty_stage2,
            small_dataset.process_metadata,
        )
        assert len(stage3.contributions) == 0


class TestStage4:
    def test_stage4_classifies_equipment(self, small_dataset, pipeline):
        stage1 = pipeline._run_stage1(
            small_dataset.ref_data,
            small_dataset.comp_data,
            small_dataset.feature_names,
        )
        stage2 = pipeline._run_stage2(
            small_dataset.comp_data,
            small_dataset.feature_names,
            stage1,
            small_dataset.process_metadata,
        )
        stage4 = pipeline._run_stage4(
            small_dataset.comp_data,
            small_dataset.feature_names,
            stage2,
            small_dataset.process_metadata,
        )
        assert isinstance(stage4, Stage4Result)
        if stage2.significant_tests:
            assert len(stage4.classifications) > 0
            # 분류는 Good, Bad, Good (Best) 중 하나여야 함
            for c in stage4.classifications:
                assert c.classification in ("Good", "Bad", "Good (Best)")

    def test_stage4_has_best_equipment(self, small_dataset, pipeline):
        stage1 = pipeline._run_stage1(
            small_dataset.ref_data,
            small_dataset.comp_data,
            small_dataset.feature_names,
        )
        stage2 = pipeline._run_stage2(
            small_dataset.comp_data,
            small_dataset.feature_names,
            stage1,
            small_dataset.process_metadata,
        )
        stage4 = pipeline._run_stage4(
            small_dataset.comp_data,
            small_dataset.feature_names,
            stage2,
            small_dataset.process_metadata,
        )
        if stage4.classifications:
            best_count = sum(
                1 for c in stage4.classifications
                if c.classification == "Good (Best)"
            )
            assert best_count > 0, "Best 설비가 하나도 없음"

    def test_stage4_empty_stage2(self, small_dataset, pipeline):
        empty_stage2 = Stage2Result(
            all_tests=[], significant_tests=[],
            n_total_tests=0,
        )
        stage4 = pipeline._run_stage4(
            small_dataset.comp_data,
            small_dataset.feature_names,
            empty_stage2,
            small_dataset.process_metadata,
        )
        assert len(stage4.classifications) == 0


class TestFullPipeline:
    def test_end_to_end(self, small_dataset, pipeline):
        """전체 파이프라인이 에러 없이 실행되는지"""
        result = pipeline.run(
            small_dataset.ref_data,
            small_dataset.comp_data,
            small_dataset.feature_names,
            small_dataset.process_metadata,
        )
        assert isinstance(result, RootCauseResult)
        assert result.total_execution_time > 0

    def test_summary_output(self, small_dataset, pipeline):
        """summary() 메서드가 문자열을 반환하는지"""
        result = pipeline.run(
            small_dataset.ref_data,
            small_dataset.comp_data,
            small_dataset.feature_names,
            small_dataset.process_metadata,
        )
        summary = result.summary()
        assert isinstance(summary, str)
        assert "Stage 1" in summary
        assert "Stage 2" in summary

    def test_ground_truth_overlap(self, small_dataset, pipeline):
        """Ground truth와 검출 결과 간 overlap 확인"""
        result = pipeline.run(
            small_dataset.ref_data,
            small_dataset.comp_data,
            small_dataset.feature_names,
            small_dataset.process_metadata,
        )
        gt_bins = {bc["bin_idx"] for bc in small_dataset.ground_truth.bad_combinations}
        detected_bins = set(result.stage1.changed_bin_indices)

        if gt_bins:
            tp = len(gt_bins & detected_bins)
            recall = tp / len(gt_bins) if gt_bins else 0
            # 효과 크기가 큰 조합이 있으므로 50% 이상 검출 기대
            assert recall >= 0.3, f"Ground truth 대비 recall={recall:.2f}이 너무 낮음"

    def test_test_count_reduction(self, small_dataset, pipeline):
        """검정 횟수 감소 효과 확인"""
        result = pipeline.run(
            small_dataset.ref_data,
            small_dataset.comp_data,
            small_dataset.feature_names,
            small_dataset.process_metadata,
        )
        brute_force = 30 * 5 * 2  # all BINs × steps × factors
        actual = result.stage2.n_total_tests
        if result.stage1.n_changed < 30:
            reduction = brute_force / max(actual, 1)
            assert reduction > 1.0, "검정 횟수가 감소하지 않음"
