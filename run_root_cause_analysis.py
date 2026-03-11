"""
Root Cause Analysis Pipeline 데모 스크립트
합성 공정 데이터로 4단계 파이프라인을 실행하고 결과를 출력.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from src.process_data_generation import ProcessDataGenerator
from src.root_cause_pipeline import RootCauseAnalysisPipeline


def main():
    print("=" * 70)
    print("  Root Cause Analysis Pipeline 데모")
    print("  합성 EDS BIN 데이터 + 공정 메타데이터")
    print("=" * 70)

    # ──────────────────────────────────────────────
    # [1] 합성 데이터 생성
    # ──────────────────────────────────────────────
    print("\n[1] 합성 데이터 생성 중...")
    generator = ProcessDataGenerator(
        n_ref=1000,
        n_comp=100,
        n_features=470,
        n_steps=20,
        n_equipment_per_step=5,
        n_factors=2,
        n_bad_combinations=8,
        effect_sizes=(1.0, 2.0, 3.0),
        random_state=42,
    )
    dataset = generator.generate()

    print(f"    Ref wafers: {dataset.ref_data.shape[0]}")
    print(f"    Comp wafers: {dataset.comp_data.shape[0]}")
    print(f"    BIN features: {dataset.ref_data.shape[1]}")
    print(f"    공정 Steps: {len(dataset.process_metadata.step_names)}")
    print(f"    Factor 수: {len(dataset.process_metadata.factor_names)}")
    print(f"    주입된 Bad 조합: {len(dataset.ground_truth.bad_combinations)}개")

    # Ground truth 출력
    print("\n    [Ground Truth]")
    for bc in dataset.ground_truth.bad_combinations:
        print(f"      {bc['bin_name']} | {bc['step']} | {bc['factor']} | "
              f"Bad={bc['bad_value']} | effect={bc['effect_size']} | "
              f"affected={bc['n_affected_wafers']} wafers")

    # Brute-force 검정 횟수
    n_brute = dataset.ref_data.shape[1] * len(dataset.process_metadata.step_names) * len(dataset.process_metadata.factor_names)
    print(f"\n    Brute-force 검정 횟수: {n_brute:,}")

    # ──────────────────────────────────────────────
    # [2] 파이프라인 실행
    # ──────────────────────────────────────────────
    print("\n[2] Root Cause Analysis Pipeline 실행")
    print("-" * 50)

    pipeline = RootCauseAnalysisPipeline(
        alpha=0.05,
        voting_threshold=2,
        fdr_method="fdr_bh",
        skewness_threshold=1.0,
        eta_squared_min=0.01,
        xgb_n_estimators=100,
        xgb_max_depth=4,
        xgb_learning_rate=0.1,
        shap_top_n_bins=20,
        posthoc_alpha=0.05,
        random_state=42,
        verbose=True,
    )

    result = pipeline.run(
        dataset.ref_data,
        dataset.comp_data,
        dataset.feature_names,
        dataset.process_metadata,
    )

    # ──────────────────────────────────────────────
    # [3] 결과 요약
    # ──────────────────────────────────────────────
    print("\n" + result.summary())

    # ──────────────────────────────────────────────
    # [4] 상세 분석
    # ──────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  상세 분석")
    print("=" * 70)

    # 검정 횟수 감소 효과
    actual_tests = result.stage2.n_total_tests
    reduction = n_brute / max(actual_tests, 1)
    print(f"\n  [검정 횟수 감소]")
    print(f"    Brute-force: {n_brute:,}")
    print(f"    실제 수행: {actual_tests:,}")
    print(f"    감소 비율: {reduction:.0f}x")

    # Ground truth 대비 Stage 1 정확도
    gt_bins = {bc["bin_idx"] for bc in dataset.ground_truth.bad_combinations}
    s1_bins = set(result.stage1.changed_bin_indices)
    s1_tp = len(gt_bins & s1_bins)
    s1_fp = len(s1_bins - gt_bins)
    s1_fn = len(gt_bins - s1_bins)
    print(f"\n  [Stage 1 정확도 (BIN Screening)]")
    print(f"    TP: {s1_tp}, FP: {s1_fp}, FN: {s1_fn}")
    if gt_bins:
        print(f"    Recall: {s1_tp/len(gt_bins):.3f}")
    if s1_bins:
        print(f"    Precision: {s1_tp/len(s1_bins):.3f}")

    # Stage 2 유의 조합 vs Ground truth
    if result.stage2.significant_tests:
        print(f"\n  [Stage 2 유의한 (BIN, Step, Factor) 조합]")
        gt_combos = {
            (bc["bin_idx"], bc["step"], bc["factor"])
            for bc in dataset.ground_truth.bad_combinations
        }
        s2_combos = {
            (t.bin_idx, t.step_name, t.factor_name)
            for t in result.stage2.significant_tests
        }
        s2_tp = len(gt_combos & s2_combos)
        s2_fp = len(s2_combos - gt_combos)
        s2_fn = len(gt_combos - s2_combos)
        print(f"    GT 조합: {len(gt_combos)}")
        print(f"    검출 조합: {len(s2_combos)}")
        print(f"    TP: {s2_tp}, FP: {s2_fp}, FN: {s2_fn}")

        for t in result.stage2.significant_tests[:10]:
            is_gt = (t.bin_idx, t.step_name, t.factor_name) in gt_combos
            marker = "GT" if is_gt else "  "
            print(f"    [{marker}] {t.bin_name} | {t.step_name} | {t.factor_name} | "
                  f"p_fdr={t.p_value_fdr:.4f} | eta2={t.eta_squared:.4f} | {t.test_type}")

    # Stage 3 SHAP 랭킹
    if result.stage3.top_contributors_per_bin:
        print(f"\n  [Stage 3 XGBoost/SHAP Root Cause 랭킹 (상위 BIN)]")
        for bin_name, contribs in list(result.stage3.top_contributors_per_bin.items())[:5]:
            perf = result.stage3.model_performance.get(bin_name, {})
            r2 = perf.get("r2", 0)
            print(f"\n    {bin_name} (R2={r2:.3f})")
            for c in contribs[:3]:
                print(f"      {c.step_name} | {c.factor_name} | SHAP={c.shap_importance:.4f}")

    # Stage 4 설비 분류
    if result.stage4.classifications:
        print(f"\n  [Stage 4 설비 분류]")
        bad_eqs = [c for c in result.stage4.classifications if c.classification == "Bad"]
        print(f"    Bad 설비 총 {len(bad_eqs)}건:")
        for c in bad_eqs[:15]:
            # Ground truth 매칭 확인
            gt_match = any(
                bc["bin_idx"] == c.bin_idx and bc["step"] == c.step_name
                and bc["factor"] == c.factor_name and bc["bad_value"] == c.equipment_value
                for bc in dataset.ground_truth.bad_combinations
            )
            marker = "GT" if gt_match else "  "
            print(f"    [{marker}] {c.bin_name} | {c.step_name} | {c.factor_name} | "
                  f"Bad={c.equipment_value} (mean={c.mean_bin_value:.3f}) | "
                  f"Best={c.best_equipment} (mean={c.best_mean_value:.3f}) | "
                  f"p={c.p_value:.4f}")

    # 최종 Ground Truth 매칭률
    print(f"\n  [최종 Ground Truth 매칭 요약]")
    gt_bad_set = {
        (bc["bin_idx"], bc["step"], bc["factor"], bc["bad_value"])
        for bc in dataset.ground_truth.bad_combinations
    }
    detected_bad_set = {
        (c.bin_idx, c.step_name, c.factor_name, c.equipment_value)
        for c in result.stage4.classifications
        if c.classification == "Bad"
    }
    final_tp = len(gt_bad_set & detected_bad_set)
    final_fp = len(detected_bad_set - gt_bad_set)
    final_fn = len(gt_bad_set - detected_bad_set)
    print(f"    Ground Truth Bad 조합: {len(gt_bad_set)}")
    print(f"    검출된 Bad 설비: {len(detected_bad_set)}")
    print(f"    TP: {final_tp}, FP: {final_fp}, FN: {final_fn}")
    if gt_bad_set:
        print(f"    Recall: {final_tp/len(gt_bad_set):.3f}")
    if detected_bad_set:
        print(f"    Precision: {final_tp/len(detected_bad_set):.3f}")

    print(f"\n[완료] 총 실행 시간: {result.total_execution_time:.3f}s")


if __name__ == "__main__":
    main()
