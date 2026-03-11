"""
공정 메타데이터 포함 합성 EDS BIN 데이터 생성기
Root Cause Analysis Pipeline 검증을 위한 합성 데이터 생성.
각 wafer의 공정 step별 장비 배정 정보와 Bad 장비 효과를 주입.
"""
from dataclasses import dataclass, field
import numpy as np
import pandas as pd


@dataclass
class ProcessMetadata:
    """공정 step별 메타데이터"""
    process_info: pd.DataFrame      # wafer_id, step_name, factor_name, factor_value
    step_names: list
    factor_names: list
    equipment_per_step: dict        # {step_name: {factor_name: [eq_list]}}


@dataclass
class RootCauseGroundTruth:
    """Ground truth: 어떤 (BIN, Step, Equipment)이 bad인지"""
    bad_combinations: list          # [{"bin_idx", "bin_name", "step", "factor", "bad_value", "effect_size"}, ...]
    affected_bin_indices: np.ndarray  # (n_features,) 0/1


@dataclass
class RootCauseDataset:
    """Root Cause Analysis용 전체 데이터셋"""
    ref_data: np.ndarray               # (n_ref, n_features)
    comp_data: np.ndarray              # (n_comp, n_features)
    feature_names: list
    bin_labels: np.ndarray             # (n_features,) 0=normal, 1=changed
    process_metadata: ProcessMetadata
    ground_truth: RootCauseGroundTruth


class ProcessDataGenerator:
    """공정 메타데이터 포함 합성 데이터 생성기"""

    def __init__(
        self,
        n_ref: int = 1000,
        n_comp: int = 100,
        n_features: int = 470,
        n_steps: int = 20,
        n_equipment_per_step: int = 5,
        n_factors: int = 2,
        n_bad_combinations: int = 8,
        effect_sizes: tuple = (1.0, 2.0, 3.0),
        random_state: int = 42,
    ):
        self.n_ref = n_ref
        self.n_comp = n_comp
        self.n_features = n_features
        self.n_steps = n_steps
        self.n_equipment_per_step = n_equipment_per_step
        self.n_factors = n_factors
        self.n_bad_combinations = n_bad_combinations
        self.effect_sizes = effect_sizes
        self.rng = np.random.RandomState(random_state)

        # 이름 생성
        self.feature_names = [f"BIN{131 + i}" for i in range(n_features)]
        self.step_names = [f"STEP_{i+1:03d}" for i in range(n_steps)]
        self.factor_names = [f"factor_{i}" for i in range(n_factors)]
        # factor_0 = equipment_id, factor_1 = recipe_id 등

    def generate(self) -> RootCauseDataset:
        """합성 데이터셋 생성"""
        # 1. BIN baseline 데이터 생성 (zero-inflated)
        ref_data = self._generate_bin_data(self.n_ref)
        comp_data = self._generate_bin_data(self.n_comp)

        # 2. 공정 메타데이터 생성
        process_metadata = self._generate_process_metadata()

        # 3. Bad 장비 효과 주입
        comp_data, ground_truth = self._inject_bad_effects(
            comp_data, process_metadata
        )

        # 4. bin_labels: bad combination이 주입된 BIN 표시
        bin_labels = ground_truth.affected_bin_indices

        return RootCauseDataset(
            ref_data=ref_data,
            comp_data=comp_data,
            feature_names=self.feature_names,
            bin_labels=bin_labels,
            process_metadata=process_metadata,
            ground_truth=ground_truth,
        )

    def _generate_bin_data(self, n_wafers: int) -> np.ndarray:
        """Zero-inflated BIN 데이터 생성 (0~100% 범위)"""
        data = np.zeros((n_wafers, self.n_features))

        for j in range(self.n_features):
            # Baseline 타입 결정
            r = self.rng.random()
            if r < 0.6:
                # zero_heavy: 대부분 0, 가끔 작은 값
                zero_prob = self.rng.uniform(0.7, 0.95)
                mask = self.rng.random(n_wafers) > zero_prob
                n_nonzero = mask.sum()
                if n_nonzero > 0:
                    data[mask, j] = np.abs(self.rng.exponential(0.5, n_nonzero))
            elif r < 0.9:
                # low_rate: 평균 0.5~2%
                mean_val = self.rng.uniform(0.5, 2.0)
                data[:, j] = np.abs(self.rng.normal(mean_val, mean_val * 0.3, n_wafers))
            else:
                # moderate_rate: 평균 2~10%
                mean_val = self.rng.uniform(2.0, 10.0)
                data[:, j] = np.abs(self.rng.normal(mean_val, mean_val * 0.2, n_wafers))

        # 0~100% 범위로 클리핑
        return np.clip(data, 0, 100)

    def _generate_process_metadata(self) -> ProcessMetadata:
        """공정 step별 장비 배정 메타데이터 생성"""
        equipment_per_step = {}
        for step in self.step_names:
            equipment_per_step[step] = {}
            for factor in self.factor_names:
                eq_names = [f"{step}_{factor}_{chr(65 + i)}"
                            for i in range(self.n_equipment_per_step)]
                equipment_per_step[step][factor] = eq_names

        # 각 wafer별 장비 배정
        rows = []
        total_wafers = self.n_ref + self.n_comp
        for wafer_idx in range(total_wafers):
            wafer_id = f"W_{wafer_idx:05d}"
            for step in self.step_names:
                for factor in self.factor_names:
                    eq_list = equipment_per_step[step][factor]
                    # 불균형 배정: 첫 장비 40%, 나머지 공평
                    n_eq = len(eq_list)
                    probs = np.ones(n_eq) * (0.6 / (n_eq - 1)) if n_eq > 1 else np.ones(1)
                    if n_eq > 1:
                        probs[0] = 0.4
                    eq_val = self.rng.choice(eq_list, p=probs)
                    rows.append((wafer_id, step, factor, eq_val))

        process_info = pd.DataFrame(
            rows, columns=["wafer_id", "step_name", "factor_name", "factor_value"]
        )

        return ProcessMetadata(
            process_info=process_info,
            step_names=self.step_names,
            factor_names=self.factor_names,
            equipment_per_step=equipment_per_step,
        )

    def _inject_bad_effects(
        self, comp_data: np.ndarray, metadata: ProcessMetadata
    ) -> tuple:
        """Bad 장비 효과를 comp 데이터에 주입"""
        bad_combinations = []
        affected = np.zeros(self.n_features)

        # comp wafer ID 목록
        comp_wafer_ids = [f"W_{self.n_ref + i:05d}" for i in range(self.n_comp)]

        # process_info를 dict로 인덱싱 (빠른 조회)
        pi = metadata.process_info
        comp_pi = pi[pi["wafer_id"].isin(comp_wafer_ids)]
        process_index = {}
        for _, row in comp_pi.iterrows():
            key = (row["wafer_id"], row["step_name"], row["factor_name"])
            process_index[key] = row["factor_value"]

        used_combos = set()
        attempts = 0
        while len(bad_combinations) < self.n_bad_combinations and attempts < 100:
            attempts += 1
            bin_idx = self.rng.randint(0, self.n_features)
            step = self.rng.choice(self.step_names)
            factor = self.rng.choice(self.factor_names)

            combo_key = (bin_idx, step, factor)
            if combo_key in used_combos:
                continue
            used_combos.add(combo_key)

            # 해당 step/factor의 장비 목록에서 bad 장비 선택 (첫 번째 제외, 소수 장비)
            eq_list = metadata.equipment_per_step[step][factor]
            # bad 장비는 비주류 장비 중에서 선택 (인덱스 1 이후)
            if len(eq_list) > 1:
                bad_eq = self.rng.choice(eq_list[1:])
            else:
                bad_eq = eq_list[0]

            # bad 장비를 사용한 comp wafer 찾기
            bad_wafer_mask = np.zeros(self.n_comp, dtype=bool)
            for i, wid in enumerate(comp_wafer_ids):
                key = (wid, step, factor)
                if process_index.get(key) == bad_eq:
                    bad_wafer_mask[i] = True

            n_affected = bad_wafer_mask.sum()
            if n_affected < 2:
                continue  # 영향받는 wafer가 너무 적으면 스킵

            # 효과 주입
            effect_size = self.rng.choice(self.effect_sizes)
            baseline_std = max(np.std(comp_data[:, bin_idx]), 0.1)
            comp_data[bad_wafer_mask, bin_idx] += effect_size * baseline_std

            bad_combinations.append({
                "bin_idx": bin_idx,
                "bin_name": self.feature_names[bin_idx],
                "step": step,
                "factor": factor,
                "bad_value": bad_eq,
                "effect_size": effect_size,
                "n_affected_wafers": int(n_affected),
            })
            affected[bin_idx] = 1

        # 0~100% 클리핑
        comp_data = np.clip(comp_data, 0, 100)

        ground_truth = RootCauseGroundTruth(
            bad_combinations=bad_combinations,
            affected_bin_indices=affected,
        )

        return comp_data, ground_truth
