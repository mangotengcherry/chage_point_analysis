"""
Root Cause Analysis Pipeline (4단계)
Stage 1: BIN Screening (2+ StatTests 투표)
Stage 2: FDR-corrected ANOVA/Kruskal-Wallis + 효과크기 필터
Stage 3: XGBoost/SHAP Root Cause 랭킹
Stage 4: Post-hoc 설비 분류 (Good/Bad)
"""
import time
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from .root_cause_result import (
    Stage1Result, ANOVATestRecord, Stage2Result,
    SHAPContribution, Stage3Result,
    EquipmentClassification, Stage4Result,
    RootCauseResult,
)
from .process_data_generation import ProcessMetadata


class RootCauseAnalysisPipeline:
    """4단계 Root Cause Analysis 파이프라인"""

    def __init__(
        self,
        # Stage 1 params
        alpha: float = 0.05,
        voting_threshold: int = 2,
        # Stage 2 params
        fdr_method: str = "fdr_bh",
        skewness_threshold: float = 1.0,
        eta_squared_min: float = 0.01,
        # Stage 3 params
        xgb_n_estimators: int = 100,
        xgb_max_depth: int = 4,
        xgb_learning_rate: float = 0.1,
        shap_top_n_bins: int = 20,
        # Stage 4 params
        posthoc_alpha: float = 0.05,
        # General
        random_state: int = 42,
        verbose: bool = True,
    ):
        self.alpha = alpha
        self.voting_threshold = voting_threshold
        self.fdr_method = fdr_method
        self.skewness_threshold = skewness_threshold
        self.eta_squared_min = eta_squared_min
        self.xgb_n_estimators = xgb_n_estimators
        self.xgb_max_depth = xgb_max_depth
        self.xgb_learning_rate = xgb_learning_rate
        self.shap_top_n_bins = shap_top_n_bins
        self.posthoc_alpha = posthoc_alpha
        self.random_state = random_state
        self.verbose = verbose

    def run(
        self,
        ref_data: np.ndarray,
        comp_data: np.ndarray,
        feature_names: list,
        process_metadata: ProcessMetadata,
    ) -> RootCauseResult:
        """전체 4단계 파이프라인 실행"""
        total_start = time.time()

        # Stage 1: BIN Screening
        stage1 = self._run_stage1(ref_data, comp_data, feature_names)

        # Stage 2: Hierarchical ANOVA/KW + FDR
        stage2 = self._run_stage2(
            comp_data, feature_names, stage1, process_metadata
        )

        # Stage 3: XGBoost/SHAP
        stage3 = self._run_stage3(
            comp_data, feature_names, stage2, process_metadata
        )

        # Stage 4: Post-hoc 설비 분류
        stage4 = self._run_stage4(
            comp_data, feature_names, stage2, process_metadata
        )

        total_time = time.time() - total_start

        return RootCauseResult(
            stage1=stage1,
            stage2=stage2,
            stage3=stage3,
            stage4=stage4,
            total_execution_time=total_time,
        )

    # ──────────────────────────────────────────────
    # Stage 1: BIN Screening (2+ StatTests 투표)
    # ──────────────────────────────────────────────
    def _run_stage1(
        self,
        ref_data: np.ndarray,
        comp_data: np.ndarray,
        feature_names: list,
    ) -> Stage1Result:
        """Feature별 3종 통계검정 투표로 변경 BIN 선별"""
        t_start = time.time()
        n_features = ref_data.shape[1]

        # 3종 검정: T-test, KS, Mann-Whitney
        p_ttest = np.ones(n_features)
        p_ks = np.ones(n_features)
        p_mw = np.ones(n_features)

        for j in range(n_features):
            ref_col = ref_data[:, j]
            comp_col = comp_data[:, j]

            # 분산 체크
            if np.std(ref_col) == 0 and np.std(comp_col) == 0:
                continue

            try:
                _, p_ttest[j] = stats.ttest_ind(ref_col, comp_col, equal_var=False)
            except Exception:
                pass

            try:
                _, p_ks[j] = stats.ks_2samp(ref_col, comp_col)
            except Exception:
                pass

            try:
                _, p_mw[j] = stats.mannwhitneyu(
                    ref_col, comp_col, alternative="two-sided"
                )
            except Exception:
                pass

        # 투표 매트릭스: (n_features, 3) - 각 검정별 유의 여부
        voting_matrix = np.column_stack([
            (p_ttest < self.alpha).astype(int),
            (p_ks < self.alpha).astype(int),
            (p_mw < self.alpha).astype(int),
        ])
        votes = voting_matrix.sum(axis=1)
        changed_mask = votes >= self.voting_threshold

        changed_indices = np.where(changed_mask)[0]
        changed_names = [feature_names[i] for i in changed_indices]

        elapsed = time.time() - t_start
        if self.verbose:
            print(f"  [Stage 1] {n_features} BINs -> {len(changed_indices)}개 변경 검출 ({elapsed:.3f}s)")

        return Stage1Result(
            changed_bin_indices=changed_indices,
            changed_bin_names=changed_names,
            n_changed=len(changed_indices),
            voting_matrix=voting_matrix,
            p_values={"ttest": p_ttest, "ks": p_ks, "mannwhitney": p_mw},
            execution_time=elapsed,
        )

    # ──────────────────────────────────────────────
    # Stage 2: ANOVA/Kruskal-Wallis + FDR 보정
    # ──────────────────────────────────────────────
    def _run_stage2(
        self,
        comp_data: np.ndarray,
        feature_names: list,
        stage1: Stage1Result,
        metadata: ProcessMetadata,
    ) -> Stage2Result:
        """changed BINs에 대해 Step×Factor별 ANOVA/KW + FDR 보정"""
        t_start = time.time()

        if stage1.n_changed == 0:
            elapsed = time.time() - t_start
            if self.verbose:
                print(f"  [Stage 2] 변경 BIN 없음, 스킵 ({elapsed:.3f}s)")
            return Stage2Result(
                all_tests=[], significant_tests=[],
                n_total_tests=0, execution_time=elapsed,
            )

        # comp wafer ID 목록 (process_info에서 고유 wafer_id 추출)
        pi = metadata.process_info
        all_wafer_ids = pi["wafer_id"].unique()

        # comp wafer는 process_info의 마지막 n_comp개
        n_comp = comp_data.shape[0]
        n_total_wafers = len(all_wafer_ids)
        n_ref = n_total_wafers - n_comp
        comp_wafer_ids = [f"W_{n_ref + i:05d}" for i in range(n_comp)]
        comp_wafer_set = set(comp_wafer_ids)

        # comp wafer의 process info를 사전 인덱싱 {(wafer_id, step, factor): value}
        comp_pi = pi[pi["wafer_id"].isin(comp_wafer_set)]
        process_index = {}
        for _, row in comp_pi.iterrows():
            key = (row["wafer_id"], row["step_name"], row["factor_name"])
            process_index[key] = row["factor_value"]

        # wafer_id -> comp_data 인덱스 매핑
        wafer_to_idx = {wid: i for i, wid in enumerate(comp_wafer_ids)}

        all_tests = []

        for bin_idx in stage1.changed_bin_indices:
            bin_name = feature_names[bin_idx]
            bin_values = comp_data[:, bin_idx]

            for step in metadata.step_names:
                for factor in metadata.factor_names:
                    # 장비별 그룹 구성
                    groups = {}
                    for wid in comp_wafer_ids:
                        key = (wid, step, factor)
                        eq_val = process_index.get(key)
                        if eq_val is None:
                            continue
                        w_idx = wafer_to_idx[wid]
                        if eq_val not in groups:
                            groups[eq_val] = []
                        groups[eq_val].append(bin_values[w_idx])

                    # 그룹이 2개 미만이면 스킵
                    valid_groups = {k: np.array(v) for k, v in groups.items()
                                    if len(v) >= 2}
                    if len(valid_groups) < 2:
                        continue

                    group_arrays = list(valid_groups.values())

                    # skewness 체크 → ANOVA or Kruskal-Wallis
                    all_vals = np.concatenate(group_arrays)
                    skew = abs(stats.skew(all_vals)) if len(all_vals) > 2 else 0

                    try:
                        if skew > self.skewness_threshold:
                            stat, p_raw = stats.kruskal(*group_arrays)
                            test_type = "kruskal_wallis"
                        else:
                            stat, p_raw = stats.f_oneway(*group_arrays)
                            test_type = "anova"
                    except Exception:
                        continue

                    if np.isnan(p_raw):
                        continue

                    # Eta-squared 계산
                    eta_sq = self._compute_eta_squared(group_arrays)

                    all_tests.append(ANOVATestRecord(
                        bin_idx=int(bin_idx),
                        bin_name=bin_name,
                        step_name=step,
                        factor_name=factor,
                        test_type=test_type,
                        p_value_raw=float(p_raw),
                        eta_squared=float(eta_sq),
                        n_groups=len(valid_groups),
                    ))

        # FDR 보정 (전체 검정에 대해 일괄 적용)
        n_tests = len(all_tests)
        if n_tests > 0:
            raw_pvals = np.array([t.p_value_raw for t in all_tests])
            rejected, pvals_corrected, _, _ = multipletests(
                raw_pvals, alpha=self.alpha, method=self.fdr_method
            )

            for i, test in enumerate(all_tests):
                test.p_value_fdr = float(pvals_corrected[i])
                test.is_significant = bool(rejected[i])
                test.is_practically_significant = (
                    bool(rejected[i]) and test.eta_squared >= self.eta_squared_min
                )

        # 유의한 검정 필터링
        significant_tests = [t for t in all_tests if t.is_practically_significant]

        # significant_combinations DataFrame
        if significant_tests:
            sig_df = pd.DataFrame([{
                "bin_idx": t.bin_idx,
                "bin_name": t.bin_name,
                "step_name": t.step_name,
                "factor_name": t.factor_name,
                "test_type": t.test_type,
                "p_value_raw": t.p_value_raw,
                "p_value_fdr": t.p_value_fdr,
                "eta_squared": t.eta_squared,
                "n_groups": t.n_groups,
            } for t in significant_tests])
        else:
            sig_df = pd.DataFrame()

        n_sig_fdr = sum(1 for t in all_tests if t.is_significant)
        n_sig_effect = len(significant_tests)

        elapsed = time.time() - t_start
        if self.verbose:
            print(f"  [Stage 2] {n_tests:,} 검정 -> FDR 유의 {n_sig_fdr} -> 효과크기 필터 후 {n_sig_effect} ({elapsed:.3f}s)")

        return Stage2Result(
            all_tests=all_tests,
            significant_tests=significant_tests,
            n_total_tests=n_tests,
            n_significant_after_fdr=n_sig_fdr,
            n_significant_after_effect_size=n_sig_effect,
            significant_combinations=sig_df,
            execution_time=elapsed,
        )

    def _compute_eta_squared(self, group_arrays: list) -> float:
        """Eta-squared (효과 크기) 계산: SS_between / SS_total"""
        all_vals = np.concatenate(group_arrays)
        grand_mean = np.mean(all_vals)
        ss_total = np.sum((all_vals - grand_mean) ** 2)
        if ss_total == 0:
            return 0.0
        ss_between = sum(
            len(g) * (np.mean(g) - grand_mean) ** 2 for g in group_arrays
        )
        return float(ss_between / ss_total)

    # ──────────────────────────────────────────────
    # Stage 3: XGBoost/SHAP Root Cause 랭킹
    # ──────────────────────────────────────────────
    def _run_stage3(
        self,
        comp_data: np.ndarray,
        feature_names: list,
        stage2: Stage2Result,
        metadata: ProcessMetadata,
    ) -> Stage3Result:
        """유의한 BIN별 XGBoost + SHAP으로 Root Cause 랭킹"""
        t_start = time.time()

        if not stage2.significant_tests:
            elapsed = time.time() - t_start
            if self.verbose:
                print(f"  [Stage 3] 유의한 조합 없음, 스킵 ({elapsed:.3f}s)")
            return Stage3Result(
                contributions=[], execution_time=elapsed,
            )

        try:
            import xgboost as xgb
            import shap
        except ImportError:
            elapsed = time.time() - t_start
            if self.verbose:
                print(f"  [Stage 3] xgboost/shap 미설치, 스킵 ({elapsed:.3f}s)")
            return Stage3Result(
                contributions=[], execution_time=elapsed,
            )

        # 유의한 BIN 목록 (중복 제거, 상위 N개)
        sig_bins = list({t.bin_idx for t in stage2.significant_tests})
        sig_bins.sort()
        if len(sig_bins) > self.shap_top_n_bins:
            sig_bins = sig_bins[:self.shap_top_n_bins]

        # comp wafer 정보 구성
        n_comp = comp_data.shape[0]
        pi = metadata.process_info
        all_wafer_ids = pi["wafer_id"].unique()
        n_ref = len(all_wafer_ids) - n_comp
        comp_wafer_ids = [f"W_{n_ref + i:05d}" for i in range(n_comp)]

        # 공정 인자 테이블 (comp wafer × step × factor → value)
        comp_pi = pi[pi["wafer_id"].isin(set(comp_wafer_ids))]

        all_contributions = []
        top_contributors_per_bin = {}
        model_performance = {}

        for bin_idx in sig_bins:
            bin_name = feature_names[bin_idx]
            y = comp_data[:, bin_idx]

            # 해당 BIN에서 유의한 step/factor 조합
            sig_combos = [
                (t.step_name, t.factor_name)
                for t in stage2.significant_tests
                if t.bin_idx == bin_idx
            ]
            if not sig_combos:
                continue

            # Feature matrix 구성: 유의한 step/factor 조합만 사용
            feature_cols = []
            feature_col_names = []

            for step, factor in sig_combos:
                col_name = f"{step}__{factor}"
                col_vals = []
                for wid in comp_wafer_ids:
                    key_row = comp_pi[
                        (comp_pi["wafer_id"] == wid) &
                        (comp_pi["step_name"] == step) &
                        (comp_pi["factor_name"] == factor)
                    ]
                    if len(key_row) > 0:
                        col_vals.append(key_row.iloc[0]["factor_value"])
                    else:
                        col_vals.append("UNKNOWN")

                feature_cols.append(col_vals)
                feature_col_names.append(col_name)

            if not feature_cols:
                continue

            # Label Encoding
            X_df = pd.DataFrame(
                dict(zip(feature_col_names, feature_cols)),
                index=range(n_comp),
            )
            label_maps = {}
            for col in X_df.columns:
                uniq = sorted(X_df[col].unique())
                mapping = {v: i for i, v in enumerate(uniq)}
                X_df[col] = X_df[col].map(mapping)
                label_maps[col] = mapping

            X = X_df.values.astype(float)

            if X.shape[1] == 0:
                continue

            # XGBoost Regressor (BIN값 예측)
            model = xgb.XGBRegressor(
                n_estimators=self.xgb_n_estimators,
                max_depth=self.xgb_max_depth,
                learning_rate=self.xgb_learning_rate,
                subsample=0.8,
                colsample_bytree=min(1.0, 3.0 / max(X.shape[1], 1)),
                random_state=self.random_state,
                verbosity=0,
            )

            try:
                model.fit(X, y)
                y_pred = model.predict(X)
                r2 = 1 - np.sum((y - y_pred) ** 2) / max(np.sum((y - np.mean(y)) ** 2), 1e-10)
            except Exception:
                continue

            model_performance[bin_name] = {"r2": float(r2), "n_features": X.shape[1]}

            # SHAP 기여도
            try:
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X)
                mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
            except Exception:
                continue

            # 기여도 레코드 생성
            bin_contributions = []
            for k, col_name in enumerate(feature_col_names):
                parts = col_name.split("__", 1)
                step_name = parts[0]
                factor_name = parts[1] if len(parts) > 1 else ""

                contrib = SHAPContribution(
                    bin_idx=int(bin_idx),
                    bin_name=bin_name,
                    feature_name=col_name,
                    step_name=step_name,
                    factor_name=factor_name,
                    shap_importance=float(mean_abs_shap[k]),
                )
                bin_contributions.append(contrib)
                all_contributions.append(contrib)

            # 상위 기여자 정렬
            bin_contributions.sort(key=lambda c: c.shap_importance, reverse=True)
            top_contributors_per_bin[bin_name] = bin_contributions[:5]

        elapsed = time.time() - t_start
        if self.verbose:
            print(f"  [Stage 3] {len(sig_bins)} BINs 분석 -> {len(all_contributions)}개 기여도 산출 ({elapsed:.3f}s)")

        return Stage3Result(
            contributions=all_contributions,
            top_contributors_per_bin=top_contributors_per_bin,
            model_performance=model_performance,
            execution_time=elapsed,
        )

    # ──────────────────────────────────────────────
    # Stage 4: Post-hoc 설비 분류 (Good/Bad)
    # ──────────────────────────────────────────────
    def _run_stage4(
        self,
        comp_data: np.ndarray,
        feature_names: list,
        stage2: Stage2Result,
        metadata: ProcessMetadata,
    ) -> Stage4Result:
        """유의한 조합별 Best 설비 기준 pairwise 검정 → Good/Bad 분류"""
        t_start = time.time()

        if not stage2.significant_tests:
            elapsed = time.time() - t_start
            if self.verbose:
                print(f"  [Stage 4] 유의한 조합 없음, 스킵 ({elapsed:.3f}s)")
            return Stage4Result(
                classifications=[], execution_time=elapsed,
            )

        # comp wafer 정보
        n_comp = comp_data.shape[0]
        pi = metadata.process_info
        all_wafer_ids = pi["wafer_id"].unique()
        n_ref = len(all_wafer_ids) - n_comp
        comp_wafer_ids = [f"W_{n_ref + i:05d}" for i in range(n_comp)]
        comp_wafer_set = set(comp_wafer_ids)

        # 사전 인덱싱
        comp_pi = pi[pi["wafer_id"].isin(comp_wafer_set)]
        process_index = {}
        for _, row in comp_pi.iterrows():
            key = (row["wafer_id"], row["step_name"], row["factor_name"])
            process_index[key] = row["factor_value"]
        wafer_to_idx = {wid: i for i, wid in enumerate(comp_wafer_ids)}

        all_classifications = []

        # 유의한 (bin, step, factor) 조합별로 처리
        combo_groups = {}
        for t in stage2.significant_tests:
            key = (t.bin_idx, t.step_name, t.factor_name)
            combo_groups[key] = t

        for (bin_idx, step, factor), test_record in combo_groups.items():
            bin_name = feature_names[bin_idx]
            bin_values = comp_data[:, bin_idx]

            # 장비별 그룹 재구성
            groups = {}
            for wid in comp_wafer_ids:
                key = (wid, step, factor)
                eq_val = process_index.get(key)
                if eq_val is None:
                    continue
                w_idx = wafer_to_idx[wid]
                if eq_val not in groups:
                    groups[eq_val] = []
                groups[eq_val].append(bin_values[w_idx])

            valid_groups = {k: np.array(v) for k, v in groups.items()
                           if len(v) >= 2}
            if len(valid_groups) < 2:
                continue

            # Best 설비: BIN 평균값이 가장 낮은 설비 (불량률 최저)
            group_means = {k: np.mean(v) for k, v in valid_groups.items()}
            best_eq = min(group_means, key=group_means.get)
            best_vals = valid_groups[best_eq]
            best_mean = group_means[best_eq]

            # 각 설비 vs Best 설비 pairwise Mann-Whitney
            pairwise_results = []
            for eq_name, eq_vals in valid_groups.items():
                if eq_name == best_eq:
                    continue
                try:
                    _, p_val = stats.mannwhitneyu(
                        eq_vals, best_vals, alternative="two-sided"
                    )
                except Exception:
                    p_val = 1.0

                pairwise_results.append({
                    "equipment": eq_name,
                    "p_value": p_val,
                    "mean_val": float(np.mean(eq_vals)),
                })

            # 그룹 내 FDR 보정
            if pairwise_results:
                pairwise_pvals = np.array([r["p_value"] for r in pairwise_results])
                if len(pairwise_pvals) > 1:
                    rejected, corrected, _, _ = multipletests(
                        pairwise_pvals, alpha=self.posthoc_alpha, method=self.fdr_method
                    )
                else:
                    rejected = pairwise_pvals < self.posthoc_alpha
                    corrected = pairwise_pvals

                for i, r in enumerate(pairwise_results):
                    is_sig = bool(rejected[i]) if hasattr(rejected, '__len__') else bool(rejected)
                    # 방향성 확인: mean이 Best보다 높아야 Bad
                    is_bad = is_sig and r["mean_val"] > best_mean

                    classification = "Bad" if is_bad else "Good"
                    all_classifications.append(EquipmentClassification(
                        bin_idx=int(bin_idx),
                        bin_name=bin_name,
                        step_name=step,
                        factor_name=factor,
                        equipment_value=r["equipment"],
                        classification=classification,
                        p_value=float(corrected[i]) if hasattr(corrected, '__len__') else float(corrected),
                        mean_bin_value=r["mean_val"],
                        best_equipment=best_eq,
                        best_mean_value=float(best_mean),
                    ))

            # Best 설비도 기록
            all_classifications.append(EquipmentClassification(
                bin_idx=int(bin_idx),
                bin_name=bin_name,
                step_name=step,
                factor_name=factor,
                equipment_value=best_eq,
                classification="Good (Best)",
                p_value=0.0,
                mean_bin_value=float(best_mean),
                best_equipment=best_eq,
                best_mean_value=float(best_mean),
            ))

        # Classification table
        if all_classifications:
            cls_df = pd.DataFrame([{
                "bin_name": c.bin_name,
                "step_name": c.step_name,
                "factor_name": c.factor_name,
                "equipment": c.equipment_value,
                "classification": c.classification,
                "p_value": c.p_value,
                "mean_bin_value": c.mean_bin_value,
                "best_equipment": c.best_equipment,
                "best_mean_value": c.best_mean_value,
            } for c in all_classifications])
        else:
            cls_df = pd.DataFrame()

        n_bad = sum(1 for c in all_classifications if c.classification == "Bad")
        n_good = sum(1 for c in all_classifications if "Good" in c.classification)

        elapsed = time.time() - t_start
        if self.verbose:
            print(f"  [Stage 4] {len(combo_groups)} 조합 -> Bad {n_bad}, Good {n_good} ({elapsed:.3f}s)")

        return Stage4Result(
            classifications=all_classifications,
            classification_table=cls_df,
            n_bad_equipment=n_bad,
            n_good_equipment=n_good,
            execution_time=elapsed,
        )
