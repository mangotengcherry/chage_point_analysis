"""
Root Cause Analysis Pipeline - Streamlit Web App
실제 반도체 공정 데이터(CSV/Excel)를 업로드하여 4단계 파이프라인 실행 및 결과 시각화.
"""
import sys
import os
import io
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

from src.root_cause_pipeline import RootCauseAnalysisPipeline
from src.root_cause_result import (
    RootCauseResult, Stage1Result, Stage2Result, Stage3Result, Stage4Result,
)
from src.process_data_generation import ProcessMetadata

# ──────────────────────────────────────────────
# 한글 폰트 설정
# ──────────────────────────────────────────────
try:
    plt.rcParams["font.family"] = "Malgun Gothic"
except Exception:
    pass
plt.rcParams["axes.unicode_minus"] = False

# 색상 팔레트
C_BLUE = "#1f77b4"
C_RED = "#d62728"
C_GREEN = "#2ca02c"
C_ORANGE = "#ff7f0e"
C_PURPLE = "#9467bd"
C_GRAY = "#cccccc"
C_DARK = "#333333"
C_TEAL = "#17becf"


# ──────────────────────────────────────────────
# WaferIdAdapter: 실제 wafer ID <-> 파이프라인 내부 ID 매핑
# ──────────────────────────────────────────────
class WaferIdAdapter:
    """실제 wafer ID를 파이프라인 내부 ID(W_XXXXX)로 매핑/복원"""

    def __init__(self, real_ref_ids: list, real_comp_ids: list):
        self.n_ref = len(real_ref_ids)
        self.n_comp = len(real_comp_ids)

        # ref: W_00000, W_00001, ...
        self.ref_real_to_internal = {
            real_id: f"W_{i:05d}"
            for i, real_id in enumerate(real_ref_ids)
        }
        # comp: W_{n_ref}, W_{n_ref+1}, ...
        self.comp_real_to_internal = {
            real_id: f"W_{self.n_ref + i:05d}"
            for i, real_id in enumerate(real_comp_ids)
        }
        # 전체 매핑
        self.real_to_internal = {**self.ref_real_to_internal, **self.comp_real_to_internal}
        self.internal_to_real = {v: k for k, v in self.real_to_internal.items()}

    def adapt_process_info(self, proc_df: pd.DataFrame) -> pd.DataFrame:
        """process_info의 wafer_id를 내부 ID로 변환 + ref dummy 행 추가"""
        adapted = proc_df.copy()
        adapted["wafer_id"] = adapted["wafer_id"].map(self.real_to_internal)
        # 매핑되지 않은 행 제거
        adapted = adapted.dropna(subset=["wafer_id"])

        # ref wafer에 대한 dummy process_info 추가
        # (파이프라인이 전체 wafer 수를 세기 위해 필요)
        steps = adapted["step_name"].unique()
        factors = adapted["factor_name"].unique()
        dummy_rows = []
        for ref_internal_id in self.ref_real_to_internal.values():
            for step in steps:
                for factor in factors:
                    dummy_rows.append({
                        "wafer_id": ref_internal_id,
                        "step_name": step,
                        "factor_name": factor,
                        "factor_value": "DUMMY_REF",
                    })
        if dummy_rows:
            dummy_df = pd.DataFrame(dummy_rows)
            adapted = pd.concat([dummy_df, adapted], ignore_index=True)

        return adapted

    def restore_wafer_id(self, internal_id: str) -> str:
        """내부 ID를 실제 ID로 복원"""
        return self.internal_to_real.get(internal_id, internal_id)


# ──────────────────────────────────────────────
# 파일 읽기 (인코딩 fallback)
# ──────────────────────────────────────────────
def read_uploaded_file(uploaded_file) -> pd.DataFrame:
    """CSV/Excel 업로드 파일을 DataFrame으로 읽기 (한국어 인코딩 대응)"""
    name = uploaded_file.name.lower()

    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded_file)

    # CSV: 여러 인코딩 시도
    for encoding in ["utf-8-sig", "utf-8", "cp949", "euc-kr"]:
        try:
            uploaded_file.seek(0)
            return pd.read_csv(uploaded_file, encoding=encoding)
        except (UnicodeDecodeError, Exception):
            continue

    st.error("파일 인코딩을 인식할 수 없습니다. UTF-8 또는 CP949로 저장 후 다시 시도해주세요.")
    return None


# ──────────────────────────────────────────────
# 데이터 검증
# ──────────────────────────────────────────────
def validate_bin_data(df: pd.DataFrame) -> tuple:
    """BIN 데이터 검증. (is_valid, message, errors)"""
    errors = []
    # 필수 컬럼
    required = {"wafer_id", "group"}
    missing = required - set(df.columns)
    if missing:
        errors.append(f"필수 컬럼 누락: {missing}")
        return False, "필수 컬럼이 없습니다.", errors

    # group 값 확인
    group_vals = df["group"].astype(str).str.strip().str.lower().unique()
    valid_groups = {"ref", "comp"}
    invalid = set(group_vals) - valid_groups
    if invalid:
        errors.append(f"group 컬럼에 유효하지 않은 값: {invalid} (ref/comp만 허용)")

    # BIN 컬럼 확인 (wafer_id, group 외 나머지)
    bin_cols = [c for c in df.columns if c not in ("wafer_id", "group")]
    if len(bin_cols) < 2:
        errors.append(f"BIN 컬럼이 2개 이상 필요합니다. (현재: {len(bin_cols)}개)")

    # 숫자형 확인
    for col in bin_cols:
        if not pd.api.types.is_numeric_dtype(df[col]):
            try:
                pd.to_numeric(df[col])
            except (ValueError, TypeError):
                errors.append(f"컬럼 '{col}'에 숫자가 아닌 값이 있습니다.")
                break

    # 중복 wafer_id
    dup = df["wafer_id"].duplicated().sum()
    if dup > 0:
        errors.append(f"중복된 wafer_id가 {dup}개 있습니다.")

    # ref/comp 수
    df_lower = df.copy()
    df_lower["group"] = df_lower["group"].astype(str).str.strip().str.lower()
    n_ref = (df_lower["group"] == "ref").sum()
    n_comp = (df_lower["group"] == "comp").sum()
    if n_ref == 0:
        errors.append("ref 그룹 wafer가 없습니다.")
    if n_comp == 0:
        errors.append("comp 그룹 wafer가 없습니다.")

    if errors:
        return False, "BIN 데이터 검증 실패", errors
    return True, f"ref={n_ref}, comp={n_comp}, BIN features={len(bin_cols)}", []


def validate_process_data(df: pd.DataFrame) -> tuple:
    """공정 정보 데이터 검증"""
    errors = []
    required = {"wafer_id", "step_name", "factor_name", "factor_value"}
    missing = required - set(df.columns)
    if missing:
        errors.append(f"필수 컬럼 누락: {missing}")
        return False, "필수 컬럼이 없습니다.", errors

    # 빈 값
    for col in required:
        n_null = df[col].isnull().sum()
        if n_null > 0:
            errors.append(f"'{col}' 컬럼에 {n_null}개의 빈 값이 있습니다.")

    n_steps = df["step_name"].nunique()
    n_factors = df["factor_name"].nunique()
    n_wafers = df["wafer_id"].nunique()

    if errors:
        return False, "공정 정보 검증 실패", errors
    return True, f"wafers={n_wafers}, steps={n_steps}, factors={n_factors}", []


def cross_validate(bin_df: pd.DataFrame, proc_df: pd.DataFrame) -> list:
    """두 파일 간 wafer_id 교차 검증"""
    warnings = []
    bin_lower = bin_df.copy()
    bin_lower["group"] = bin_lower["group"].astype(str).str.strip().str.lower()
    comp_wafers_bin = set(bin_lower[bin_lower["group"] == "comp"]["wafer_id"].astype(str))
    proc_wafers = set(proc_df["wafer_id"].astype(str))

    missing_in_proc = comp_wafers_bin - proc_wafers
    if missing_in_proc:
        n = len(missing_in_proc)
        examples = list(missing_in_proc)[:3]
        warnings.append(f"BIN 데이터의 comp wafer 중 {n}개가 공정 정보에 없습니다: {examples}...")

    extra_in_proc = proc_wafers - comp_wafers_bin
    ref_wafers_bin = set(bin_lower[bin_lower["group"] == "ref"]["wafer_id"].astype(str))
    truly_extra = extra_in_proc - ref_wafers_bin
    if truly_extra:
        n = len(truly_extra)
        warnings.append(f"공정 정보에만 존재하는 wafer가 {n}개 있습니다 (무시됩니다).")

    return warnings


# ──────────────────────────────────────────────
# 템플릿 CSV 생성
# ──────────────────────────────────────────────
def generate_bin_template() -> bytes:
    """BIN 데이터 템플릿 CSV"""
    data = {
        "wafer_id": ["LOT01_W01", "LOT01_W02", "LOT01_W03", "LOT02_W01", "LOT02_W02"],
        "group": ["ref", "ref", "ref", "comp", "comp"],
        "BIN131": [0.5, 0.3, 0.8, 3.1, 0.4],
        "BIN132": [1.2, 0.9, 1.5, 0.8, 1.1],
        "BIN133": [0.0, 0.1, 0.0, 2.5, 0.0],
    }
    df = pd.DataFrame(data)
    return df.to_csv(index=False).encode("utf-8-sig")


def generate_process_template() -> bytes:
    """공정 정보 템플릿 CSV"""
    data = {
        "wafer_id": ["LOT02_W01"] * 4 + ["LOT02_W02"] * 4,
        "step_name": ["PHOTO_01", "PHOTO_01", "ETCH_01", "ETCH_01"] * 2,
        "factor_name": ["CHAMBER", "RECIPE", "CHAMBER", "RECIPE"] * 2,
        "factor_value": ["PM1", "RCP_A", "ET2", "RCP_X", "PM2", "RCP_A", "ET1", "RCP_Y"],
    }
    df = pd.DataFrame(data)
    return df.to_csv(index=False).encode("utf-8-sig")


# ──────────────────────────────────────────────
# 시각화 함수 (Streamlit용, GT 없음)
# ──────────────────────────────────────────────
def plot_pipeline_funnel(result: RootCauseResult, n_features: int, n_steps: int, n_factors: int):
    """파이프라인 퍼널 차트"""
    brute_force = n_features * n_steps * n_factors

    stages = [
        f"Brute-Force\n({n_features} BINs x {n_steps} Steps x {n_factors} Factors)",
        f"Stage 1 Output\n(Changed BINs x Steps x Factors)",
        f"Stage 2 Output\n(FDR + Effect Size Filter)",
        f"Stage 4 Output\n(Bad Equipment)",
    ]
    values = [
        brute_force,
        result.stage2.n_total_tests,
        result.stage2.n_significant_after_effect_size,
        result.stage4.n_bad_equipment,
    ]
    colors = ["#e0e0e0", C_BLUE, C_ORANGE, C_RED]

    fig, ax = plt.subplots(figsize=(12, 6))
    y_positions = list(range(len(stages) - 1, -1, -1))
    max_val = max(values) if max(values) > 0 else 1
    normalized = [v / max_val for v in values]

    for y, val, norm, color in zip(y_positions, values, normalized, colors):
        width = max(norm, 0.02)
        ax.barh(y, width, height=0.6, color=color, edgecolor="white",
                linewidth=2, alpha=0.85)
        label = f"{val:,}" if val >= 100 else str(val)
        ax.text(width + 0.02, y, label, va="center",
                fontsize=13, fontweight="bold", color=C_DARK)

    ax.set_yticks(y_positions)
    ax.set_yticklabels(stages, fontsize=11)
    ax.set_xlim(0, 1.35)
    ax.set_xticks([])

    for i in range(len(values) - 1):
        if values[i] > 0 and values[i + 1] > 0:
            ratio = values[i] / values[i + 1]
            y_from = y_positions[i]
            y_to = y_positions[i + 1]
            ax.annotate(
                f"{ratio:.0f}x" if ratio >= 2 else f"{ratio:.1f}x",
                xy=(0.5, (y_from + y_to) / 2),
                fontsize=10, ha="center", color=C_RED, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                          edgecolor=C_RED, alpha=0.9),
            )

    ax.set_title("Root Cause Pipeline: Test Count Reduction", fontsize=14, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    fig.tight_layout()
    return fig


def plot_stage1_voting(result: RootCauseResult, feature_names: list):
    """Stage 1 투표 히트맵"""
    vm = result.stage1.voting_matrix
    changed_mask = vm.sum(axis=1) >= 2

    # 변경된 BIN 우선 + 일부 정상 BIN 표시
    changed_indices = np.where(changed_mask)[0]
    normal_indices = np.where(~changed_mask)[0][:5]
    show_indices = np.concatenate([changed_indices[:25], normal_indices])
    show_indices = np.sort(show_indices)[:30]

    fig, ax = plt.subplots(figsize=(8, max(6, len(show_indices) * 0.35)))
    show_vm = vm[show_indices]

    im = ax.imshow(show_vm, cmap="RdYlGn", aspect="auto", vmin=0, vmax=1)

    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["T-test", "KS Test", "Mann-Whitney"], fontsize=10)
    ax.set_yticks(range(len(show_indices)))
    ylabels = [feature_names[i] for i in show_indices]
    ax.set_yticklabels(ylabels, fontsize=8)

    for i in range(show_vm.shape[0]):
        for j in range(show_vm.shape[1]):
            val = int(show_vm[i, j])
            color = "white" if val == 1 else C_DARK
            ax.text(j, i, "Sig" if val else "-", ha="center", va="center",
                    fontsize=8, color=color, fontweight="bold" if val else "normal")

    votes = show_vm.sum(axis=1).astype(int)
    for i, v in enumerate(votes):
        marker = "O" if v >= 2 else "X"
        color = C_GREEN if v >= 2 else C_GRAY
        ax.text(3.3, i, f"  {v}/3 -> {marker}", ha="left", va="center",
                fontsize=9, fontweight="bold", color=color)

    ax.set_title("Stage 1: BIN Screening (2+/3 Vote)", fontsize=12, fontweight="bold")
    legend_elements = [
        mpatches.Patch(facecolor="#2ca02c", label="Significant"),
        mpatches.Patch(facecolor="#d4e6b5", label="Not Significant"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=9)
    fig.tight_layout()
    return fig


def plot_stage2_volcano(result: RootCauseResult):
    """Stage 2 Volcano Plot"""
    if not result.stage2.all_tests:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # Panel A: Volcano plot
    ax = axes[0]
    for t in result.stage2.all_tests:
        neg_log_p = -np.log10(max(t.p_value_fdr, 1e-300))
        eta = t.eta_squared
        if t.is_practically_significant:
            color, marker, size, zorder = C_RED, "s", 60, 10
        else:
            color, marker, size, zorder = C_GRAY, "o", 15, 1
        ax.scatter(eta, neg_log_p, c=color, marker=marker, s=size,
                   alpha=0.7, zorder=zorder, edgecolors="white", linewidth=0.5)

    ax.axhline(-np.log10(0.05), color=C_BLUE, linestyle="--", alpha=0.5, label="FDR p=0.05")
    ax.axvline(0.01, color=C_ORANGE, linestyle="--", alpha=0.5, label="eta-sq=0.01")

    legend_elements = [
        Line2D([0], [0], marker="s", color="w", markerfacecolor=C_RED,
               markersize=10, label="Significant (FDR + Effect Size)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_GRAY,
               markersize=6, label="Not Significant"),
        Line2D([0], [0], color=C_BLUE, linestyle="--", label="FDR p=0.05"),
        Line2D([0], [0], color=C_ORANGE, linestyle="--", label="eta-sq=0.01"),
    ]
    ax.legend(handles=legend_elements, fontsize=8, loc="upper left")
    ax.set_xlabel("Eta-squared (Effect Size)", fontsize=11)
    ax.set_ylabel("-log10(FDR p-value)", fontsize=11)
    ax.set_title("(A) Volcano Plot: FDR p-value vs Effect Size", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.2)

    # Panel B: Raw vs FDR p-value
    ax2 = axes[1]
    for t in result.stage2.all_tests:
        raw = -np.log10(max(t.p_value_raw, 1e-300))
        fdr = -np.log10(max(t.p_value_fdr, 1e-300))
        if t.is_practically_significant:
            color, size, alpha_val = C_RED, 40, 0.8
        else:
            color, size, alpha_val = C_GRAY, 8, 0.3
        ax2.scatter(raw, fdr, c=color, s=size, alpha=alpha_val,
                    edgecolors="white", linewidth=0.3)

    lim = max(ax2.get_xlim()[1], ax2.get_ylim()[1])
    ax2.plot([0, lim], [0, lim], "k--", alpha=0.3, label="No correction")
    ax2.axhline(-np.log10(0.05), color=C_BLUE, linestyle=":", alpha=0.5)
    ax2.axvline(-np.log10(0.05), color=C_BLUE, linestyle=":", alpha=0.5)
    ax2.set_xlabel("-log10(Raw p-value)", fontsize=11)
    ax2.set_ylabel("-log10(FDR-corrected p-value)", fontsize=11)
    ax2.set_title("(B) FDR Correction Effect", fontsize=12, fontweight="bold")
    ax2.grid(True, alpha=0.2)

    n_raw_sig = sum(1 for t in result.stage2.all_tests if t.p_value_raw < 0.05)
    n_fdr_sig = sum(1 for t in result.stage2.all_tests if t.is_significant)
    ax2.text(0.95, 0.05,
             f"Raw p<0.05: {n_raw_sig}\nFDR p<0.05: {n_fdr_sig}\nReduced: {n_raw_sig - n_fdr_sig}",
             transform=ax2.transAxes, fontsize=10, ha="right", va="bottom",
             bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8))

    fig.tight_layout()
    return fig


def plot_stage3_shap(result: RootCauseResult):
    """Stage 3 SHAP 랭킹"""
    if not result.stage3.top_contributors_per_bin:
        return None

    bins = list(result.stage3.top_contributors_per_bin.keys())
    n_bins = min(len(bins), 6)

    fig, axes = plt.subplots(1, n_bins, figsize=(4 * n_bins, 5), sharey=False)
    if n_bins == 1:
        axes = [axes]

    for i, bin_name in enumerate(bins[:n_bins]):
        ax = axes[i]
        contribs = result.stage3.top_contributors_per_bin[bin_name]

        labels = [f"{c.step_name}\n{c.factor_name}" for c in contribs]
        values = [c.shap_importance for c in contribs]
        colors_list = [C_BLUE] * len(contribs)

        y_pos = range(len(labels) - 1, -1, -1)
        bars = ax.barh(list(y_pos), values, color=colors_list, edgecolor="white",
                       height=0.6, alpha=0.85)

        ax.set_yticks(list(y_pos))
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("SHAP Importance", fontsize=9)

        perf = result.stage3.model_performance.get(bin_name, {})
        r2 = perf.get("r2", 0)
        ax.set_title(f"{bin_name}\n(R2={r2:.3f})", fontsize=11, fontweight="bold")

        for bar, val in zip(bars, values):
            ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2,
                    f"{val:.4f}", va="center", fontsize=8)

        ax.grid(True, alpha=0.2, axis="x")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("Stage 3: XGBoost/SHAP Root Cause Ranking",
                 fontsize=14, fontweight="bold", y=1.04)
    fig.tight_layout()
    return fig


def plot_stage4_equipment(result: RootCauseResult):
    """Stage 4 설비 분류 차트"""
    if not result.stage4.classifications:
        return None

    combo_map = {}
    for c in result.stage4.classifications:
        key = (c.bin_name, c.step_name, c.factor_name)
        if key not in combo_map:
            combo_map[key] = []
        combo_map[key].append(c)

    n_combos = min(len(combo_map), 6)
    n_rows = (n_combos + 2) // 3
    n_cols = min(n_combos, 3)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 5 * n_rows))
    if n_combos == 1:
        axes = np.array([axes])
    axes_flat = axes.flatten() if hasattr(axes, 'flatten') else [axes]

    for idx, ((bin_name, step, factor), classifications) in enumerate(
        list(combo_map.items())[:n_combos]
    ):
        ax = axes_flat[idx]
        eq_names = []
        eq_means = []
        eq_colors = []

        for c in sorted(classifications, key=lambda x: x.mean_bin_value):
            eq_names.append(str(c.equipment_value).split("_")[-1] if "_" in str(c.equipment_value) else str(c.equipment_value))
            eq_means.append(c.mean_bin_value)
            if c.classification == "Bad":
                eq_colors.append(C_RED)
            elif c.classification == "Good (Best)":
                eq_colors.append(C_GREEN)
            else:
                eq_colors.append(C_BLUE)

        ax.bar(range(len(eq_names)), eq_means, color=eq_colors,
               edgecolor="white", linewidth=1.5, alpha=0.85)
        ax.set_xticks(range(len(eq_names)))
        ax.set_xticklabels(eq_names, fontsize=9, rotation=45 if len(eq_names) > 5 else 0)
        ax.set_ylabel("Mean BIN Value", fontsize=9)
        ax.set_title(f"{bin_name}\n{step} / {factor}", fontsize=10, fontweight="bold")
        ax.grid(True, alpha=0.2, axis="y")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    for idx in range(n_combos, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    legend_elements = [
        mpatches.Patch(facecolor=C_RED, label="Bad"),
        mpatches.Patch(facecolor=C_GREEN, label="Good (Best)"),
        mpatches.Patch(facecolor=C_BLUE, label="Good"),
    ]
    fig.legend(handles=legend_elements, loc="upper center", ncol=3,
               fontsize=11, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Stage 4: Equipment Classification (Good/Bad)",
                 fontsize=14, fontweight="bold", y=1.06)
    fig.tight_layout()
    return fig


# ──────────────────────────────────────────────
# 파이프라인 실행
# ──────────────────────────────────────────────
def run_pipeline(
    bin_df: pd.DataFrame,
    proc_df: pd.DataFrame,
    params: dict,
) -> tuple:
    """데이터 전처리 + 파이프라인 실행. (result, adapter, feature_names, metadata) 반환"""

    # 1. BIN 데이터 분리
    bin_df_work = bin_df.copy()
    bin_df_work["group"] = bin_df_work["group"].astype(str).str.strip().str.lower()
    feature_cols = [c for c in bin_df_work.columns if c not in ("wafer_id", "group")]

    ref_df = bin_df_work[bin_df_work["group"] == "ref"].reset_index(drop=True)
    comp_df = bin_df_work[bin_df_work["group"] == "comp"].reset_index(drop=True)

    real_ref_ids = ref_df["wafer_id"].astype(str).tolist()
    real_comp_ids = comp_df["wafer_id"].astype(str).tolist()

    ref_data = ref_df[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0).values
    comp_data = comp_df[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0).values
    feature_names = list(feature_cols)

    # 2. WaferIdAdapter
    adapter = WaferIdAdapter(real_ref_ids, real_comp_ids)

    # 3. 공정 정보 전처리
    proc_work = proc_df.copy()
    proc_work["wafer_id"] = proc_work["wafer_id"].astype(str)
    proc_work["step_name"] = proc_work["step_name"].astype(str)
    proc_work["factor_name"] = proc_work["factor_name"].astype(str)
    proc_work["factor_value"] = proc_work["factor_value"].astype(str)

    adapted_pi = adapter.adapt_process_info(proc_work)

    step_names = sorted(proc_work["step_name"].unique().tolist())
    factor_names = sorted(proc_work["factor_name"].unique().tolist())

    # equipment_per_step 구성
    equipment_per_step = {}
    for step in step_names:
        equipment_per_step[step] = {}
        for factor in factor_names:
            mask = (proc_work["step_name"] == step) & (proc_work["factor_name"] == factor)
            eq_list = proc_work.loc[mask, "factor_value"].unique().tolist()
            equipment_per_step[step][factor] = eq_list if eq_list else ["UNKNOWN"]

    metadata = ProcessMetadata(
        process_info=adapted_pi,
        step_names=step_names,
        factor_names=factor_names,
        equipment_per_step=equipment_per_step,
    )

    # 4. 파이프라인 실행
    pipeline = RootCauseAnalysisPipeline(
        alpha=params["alpha"],
        voting_threshold=params["voting_threshold"],
        fdr_method=params["fdr_method"],
        skewness_threshold=params["skewness_threshold"],
        eta_squared_min=params["eta_squared_min"],
        xgb_n_estimators=params["xgb_n_estimators"],
        xgb_max_depth=params["xgb_max_depth"],
        xgb_learning_rate=params["xgb_learning_rate"],
        shap_top_n_bins=params["shap_top_n_bins"],
        posthoc_alpha=params["posthoc_alpha"],
        random_state=42,
        verbose=False,
    )

    result = pipeline.run(ref_data, comp_data, feature_names, metadata)
    return result, adapter, feature_names, metadata


def run_pipeline_with_progress(
    bin_df: pd.DataFrame,
    proc_df: pd.DataFrame,
    params: dict,
) -> tuple:
    """Stage별 progress bar로 파이프라인 실행"""

    # 전처리
    bin_df_work = bin_df.copy()
    bin_df_work["group"] = bin_df_work["group"].astype(str).str.strip().str.lower()
    feature_cols = [c for c in bin_df_work.columns if c not in ("wafer_id", "group")]

    ref_df = bin_df_work[bin_df_work["group"] == "ref"].reset_index(drop=True)
    comp_df = bin_df_work[bin_df_work["group"] == "comp"].reset_index(drop=True)

    real_ref_ids = ref_df["wafer_id"].astype(str).tolist()
    real_comp_ids = comp_df["wafer_id"].astype(str).tolist()

    ref_data = ref_df[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0).values
    comp_data = comp_df[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0).values
    feature_names = list(feature_cols)

    adapter = WaferIdAdapter(real_ref_ids, real_comp_ids)

    proc_work = proc_df.copy()
    proc_work["wafer_id"] = proc_work["wafer_id"].astype(str)
    proc_work["step_name"] = proc_work["step_name"].astype(str)
    proc_work["factor_name"] = proc_work["factor_name"].astype(str)
    proc_work["factor_value"] = proc_work["factor_value"].astype(str)

    adapted_pi = adapter.adapt_process_info(proc_work)
    step_names = sorted(proc_work["step_name"].unique().tolist())
    factor_names = sorted(proc_work["factor_name"].unique().tolist())

    equipment_per_step = {}
    for step in step_names:
        equipment_per_step[step] = {}
        for factor in factor_names:
            mask = (proc_work["step_name"] == step) & (proc_work["factor_name"] == factor)
            eq_list = proc_work.loc[mask, "factor_value"].unique().tolist()
            equipment_per_step[step][factor] = eq_list if eq_list else ["UNKNOWN"]

    metadata = ProcessMetadata(
        process_info=adapted_pi,
        step_names=step_names,
        factor_names=factor_names,
        equipment_per_step=equipment_per_step,
    )

    pipeline = RootCauseAnalysisPipeline(
        alpha=params["alpha"],
        voting_threshold=params["voting_threshold"],
        fdr_method=params["fdr_method"],
        skewness_threshold=params["skewness_threshold"],
        eta_squared_min=params["eta_squared_min"],
        xgb_n_estimators=params["xgb_n_estimators"],
        xgb_max_depth=params["xgb_max_depth"],
        xgb_learning_rate=params["xgb_learning_rate"],
        shap_top_n_bins=params["shap_top_n_bins"],
        posthoc_alpha=params["posthoc_alpha"],
        random_state=42,
        verbose=False,
    )

    # Stage별 실행 + progress
    progress = st.progress(0)
    status = st.empty()
    total_start = time.time()

    status.info("Stage 1: BIN Screening (3-test voting)...")
    stage1 = pipeline._run_stage1(ref_data, comp_data, feature_names)
    progress.progress(25)

    status.info(f"Stage 2: FDR-corrected ANOVA/KW... (Changed BINs: {stage1.n_changed})")
    stage2 = pipeline._run_stage2(comp_data, feature_names, stage1, metadata)
    progress.progress(50)

    status.info(f"Stage 3: XGBoost/SHAP analysis... (Significant combinations: {len(stage2.significant_tests)})")
    stage3 = pipeline._run_stage3(comp_data, feature_names, stage2, metadata)
    progress.progress(75)

    status.info("Stage 4: Post-hoc equipment classification...")
    stage4 = pipeline._run_stage4(comp_data, feature_names, stage2, metadata)
    progress.progress(100)

    total_time = time.time() - total_start
    status.success(f"Pipeline completed in {total_time:.2f}s")

    result = RootCauseResult(
        stage1=stage1,
        stage2=stage2,
        stage3=stage3,
        stage4=stage4,
        total_execution_time=total_time,
    )

    return result, adapter, feature_names, metadata


# ──────────────────────────────────────────────
# DataFrame -> CSV 바이트 변환
# ──────────────────────────────────────────────
def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")


# ──────────────────────────────────────────────
# Streamlit App
# ──────────────────────────────────────────────
def main():
    st.set_page_config(
        page_title="Root Cause Analysis Pipeline",
        page_icon="🔬",
        layout="wide",
    )

    st.title("Root Cause Analysis Pipeline")
    st.markdown("BIN 데이터와 공정 정보를 업로드하여 4단계 Root Cause 분석을 실행합니다.")

    # ─── 사이드바 ───
    with st.sidebar:
        st.header("Data Upload")

        # 템플릿 다운로드
        with st.expander("Template CSV Downloads"):
            st.download_button(
                "BIN Data Template",
                data=generate_bin_template(),
                file_name="template_bin_data.csv",
                mime="text/csv",
            )
            st.download_button(
                "Process Info Template",
                data=generate_process_template(),
                file_name="template_process_info.csv",
                mime="text/csv",
            )

        # 파일 업로드
        bin_file = st.file_uploader(
            "1. BIN Data (wafer_id, group, BIN...)",
            type=["csv", "xlsx", "xls"],
            key="bin_file",
        )
        proc_file = st.file_uploader(
            "2. Process Info (wafer_id, step_name, factor_name, factor_value)",
            type=["csv", "xlsx", "xls"],
            key="proc_file",
        )

        st.divider()
        st.header("Pipeline Parameters")

        with st.expander("Stage 1: BIN Screening"):
            alpha = st.slider("Significance level (alpha)", 0.01, 0.10, 0.05, 0.01)
            voting_threshold = st.selectbox("Voting threshold", [1, 2, 3], index=1)

        with st.expander("Stage 2: ANOVA/KW + FDR"):
            fdr_method = st.selectbox("FDR method", ["fdr_bh", "fdr_by"], index=0)
            skewness_threshold = st.slider("Skewness threshold", 0.5, 3.0, 1.0, 0.1)
            eta_squared_min = st.slider("Min eta-squared", 0.001, 0.100, 0.010, 0.001, format="%.3f")

        with st.expander("Stage 3: XGBoost/SHAP"):
            xgb_n_estimators = st.slider("n_estimators", 50, 500, 100, 50)
            xgb_max_depth = st.slider("max_depth", 2, 8, 4, 1)
            xgb_learning_rate = st.slider("learning_rate", 0.01, 0.30, 0.10, 0.01)
            shap_top_n_bins = st.slider("SHAP top N BINs", 5, 50, 20, 5)

        with st.expander("Stage 4: Post-hoc"):
            posthoc_alpha = st.slider("Post-hoc alpha", 0.01, 0.10, 0.05, 0.01)

        st.divider()
        run_button = st.button("Run Pipeline", type="primary", use_container_width=True)

    # ─── 메인 영역 ───
    # 데이터 로딩
    bin_df = None
    proc_df = None

    if bin_file is not None:
        bin_df = read_uploaded_file(bin_file)
    if proc_file is not None:
        proc_df = read_uploaded_file(proc_file)

    # 탭 구성
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Data Preview",
        "Stage 1: BIN Screening",
        "Stage 2: FDR ANOVA",
        "Stage 3: SHAP Analysis",
        "Stage 4: Equipment Classification",
    ])

    # ─── Tab 1: 데이터 미리보기 ───
    with tab1:
        if bin_df is not None:
            st.subheader("BIN Data")
            valid, msg, errors = validate_bin_data(bin_df)
            if valid:
                st.success(f"Validated: {msg}")
            else:
                st.error(msg)
                for e in errors:
                    st.warning(e)

            col1, col2 = st.columns(2)
            with col1:
                st.metric("Total Wafers", len(bin_df))
                bin_lower = bin_df.copy()
                bin_lower["group"] = bin_lower["group"].astype(str).str.strip().str.lower()
                st.metric("Ref Wafers", (bin_lower["group"] == "ref").sum())
                st.metric("Comp Wafers", (bin_lower["group"] == "comp").sum())
            with col2:
                bin_cols = [c for c in bin_df.columns if c not in ("wafer_id", "group")]
                st.metric("BIN Features", len(bin_cols))

            st.dataframe(bin_df.head(20), use_container_width=True)
        else:
            st.info("BIN 데이터 파일을 업로드해주세요.")

        if proc_df is not None:
            st.subheader("Process Info")
            valid, msg, errors = validate_process_data(proc_df)
            if valid:
                st.success(f"Validated: {msg}")
            else:
                st.error(msg)
                for e in errors:
                    st.warning(e)

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Unique Wafers", proc_df["wafer_id"].nunique())
            with col2:
                st.metric("Steps", proc_df["step_name"].nunique())
            with col3:
                st.metric("Factors", proc_df["factor_name"].nunique())

            st.dataframe(proc_df.head(20), use_container_width=True)
        else:
            st.info("공정 정보 파일을 업로드해주세요.")

        # 교차 검증
        if bin_df is not None and proc_df is not None:
            warnings = cross_validate(bin_df, proc_df)
            if warnings:
                st.subheader("Cross-Validation Warnings")
                for w in warnings:
                    st.warning(w)

    # ─── 파이프라인 실행 ───
    if run_button:
        if bin_df is None or proc_df is None:
            st.error("BIN 데이터와 공정 정보 파일을 모두 업로드해주세요.")
        else:
            # 검증
            bin_valid, _, bin_errors = validate_bin_data(bin_df)
            proc_valid, _, proc_errors = validate_process_data(proc_df)

            if not bin_valid or not proc_valid:
                st.error("데이터 검증 실패. 오류를 수정 후 다시 시도해주세요.")
                for e in bin_errors + proc_errors:
                    st.warning(e)
            else:
                params = {
                    "alpha": alpha,
                    "voting_threshold": voting_threshold,
                    "fdr_method": fdr_method,
                    "skewness_threshold": skewness_threshold,
                    "eta_squared_min": eta_squared_min,
                    "xgb_n_estimators": xgb_n_estimators,
                    "xgb_max_depth": xgb_max_depth,
                    "xgb_learning_rate": xgb_learning_rate,
                    "shap_top_n_bins": shap_top_n_bins,
                    "posthoc_alpha": posthoc_alpha,
                }

                try:
                    result, adapter, feature_names, metadata = run_pipeline_with_progress(
                        bin_df, proc_df, params
                    )
                    st.session_state["result"] = result
                    st.session_state["adapter"] = adapter
                    st.session_state["feature_names"] = feature_names
                    st.session_state["metadata"] = metadata
                except Exception as e:
                    st.error(f"파이프라인 실행 오류: {e}")
                    import traceback
                    st.code(traceback.format_exc())

    # ─── 결과 표시 ───
    result = st.session_state.get("result")
    adapter = st.session_state.get("adapter")
    feature_names = st.session_state.get("feature_names")
    metadata = st.session_state.get("metadata")

    if result is not None:
        # Summary
        with tab1:
            st.divider()
            st.subheader("Pipeline Result Summary")
            st.text(result.summary())

        # ─── Tab 2: Stage 1 ───
        with tab2:
            st.subheader(f"Stage 1: BIN Screening - {result.stage1.n_changed} Changed BINs Detected")
            st.metric("Changed BINs", result.stage1.n_changed, help="2+/3 statistical tests significant")
            st.metric("Execution Time", f"{result.stage1.execution_time:.3f}s")

            if result.stage1.n_changed > 0:
                st.write("**Changed BIN list:**")
                changed_df = pd.DataFrame({
                    "BIN Index": result.stage1.changed_bin_indices,
                    "BIN Name": result.stage1.changed_bin_names,
                    "Votes": result.stage1.voting_matrix[result.stage1.changed_bin_indices].sum(axis=1).astype(int),
                })
                st.dataframe(changed_df, use_container_width=True)

                st.write("**Voting Heatmap:**")
                fig = plot_stage1_voting(result, feature_names)
                st.pyplot(fig)
                plt.close(fig)
            else:
                st.warning("No changed BINs detected. Pipeline stops here.")

        # ─── Tab 3: Stage 2 ───
        with tab3:
            st.subheader("Stage 2: FDR-corrected ANOVA/Kruskal-Wallis")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Tests", f"{result.stage2.n_total_tests:,}")
            with col2:
                st.metric("FDR Significant", result.stage2.n_significant_after_fdr)
            with col3:
                st.metric("After Effect Size Filter", result.stage2.n_significant_after_effect_size)

            if n_features_val := len(feature_names) if feature_names else 0:
                n_steps = len(metadata.step_names) if metadata else 0
                n_factors = len(metadata.factor_names) if metadata else 0
                brute_force = n_features_val * n_steps * n_factors
                if brute_force > 0 and result.stage2.n_total_tests > 0:
                    reduction = brute_force / result.stage2.n_total_tests
                    st.info(f"Brute-force: {brute_force:,} tests -> Actual: {result.stage2.n_total_tests:,} tests ({reduction:.0f}x reduction)")

            if result.stage2.significant_tests:
                st.write("**Significant Combinations:**")
                sig_data = []
                for t in result.stage2.significant_tests:
                    sig_data.append({
                        "BIN": t.bin_name,
                        "Step": t.step_name,
                        "Factor": t.factor_name,
                        "Test Type": t.test_type,
                        "p (raw)": f"{t.p_value_raw:.6f}",
                        "p (FDR)": f"{t.p_value_fdr:.6f}",
                        "eta-squared": f"{t.eta_squared:.4f}",
                        "Groups": t.n_groups,
                    })
                sig_df = pd.DataFrame(sig_data)
                st.dataframe(sig_df, use_container_width=True)

                st.download_button(
                    "Download Significant Combinations CSV",
                    data=df_to_csv_bytes(sig_df),
                    file_name="stage2_significant_combinations.csv",
                    mime="text/csv",
                )

                st.write("**Volcano Plot:**")
                fig = plot_stage2_volcano(result)
                if fig:
                    st.pyplot(fig)
                    plt.close(fig)
            else:
                st.warning("No significant (BIN, Step, Factor) combinations found.")

        # ─── Tab 4: Stage 3 ───
        with tab4:
            st.subheader("Stage 3: XGBoost/SHAP Root Cause Ranking")
            st.metric("Analyzed BINs", len(result.stage3.top_contributors_per_bin))
            st.metric("Execution Time", f"{result.stage3.execution_time:.3f}s")

            if result.stage3.top_contributors_per_bin:
                # 모델 성능 테이블
                perf_data = []
                for bin_name, perf in result.stage3.model_performance.items():
                    perf_data.append({
                        "BIN": bin_name,
                        "R-squared": f"{perf.get('r2', 0):.4f}",
                        "N Features": perf.get("n_features", 0),
                    })
                if perf_data:
                    st.write("**Model Performance:**")
                    st.dataframe(pd.DataFrame(perf_data), use_container_width=True)

                # SHAP 기여도 테이블
                shap_data = []
                for bin_name, contribs in result.stage3.top_contributors_per_bin.items():
                    for c in contribs:
                        shap_data.append({
                            "BIN": c.bin_name,
                            "Step": c.step_name,
                            "Factor": c.factor_name,
                            "SHAP Importance": f"{c.shap_importance:.6f}",
                        })
                if shap_data:
                    st.write("**SHAP Contributions (Top per BIN):**")
                    shap_df = pd.DataFrame(shap_data)
                    st.dataframe(shap_df, use_container_width=True)
                    st.download_button(
                        "Download SHAP Contributions CSV",
                        data=df_to_csv_bytes(shap_df),
                        file_name="stage3_shap_contributions.csv",
                        mime="text/csv",
                    )

                st.write("**SHAP Ranking Chart:**")
                fig = plot_stage3_shap(result)
                if fig:
                    st.pyplot(fig)
                    plt.close(fig)
            else:
                st.warning("No SHAP analysis results (no significant combinations from Stage 2).")

        # ─── Tab 5: Stage 4 ───
        with tab5:
            st.subheader("Stage 4: Post-hoc Equipment Classification")
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Bad Equipment", result.stage4.n_bad_equipment, delta_color="inverse")
            with col2:
                st.metric("Good Equipment", result.stage4.n_good_equipment)

            if result.stage4.classifications:
                # 분류 테이블
                cls_data = []
                for c in result.stage4.classifications:
                    cls_data.append({
                        "BIN": c.bin_name,
                        "Step": c.step_name,
                        "Factor": c.factor_name,
                        "Equipment": c.equipment_value,
                        "Classification": c.classification,
                        "p-value": f"{c.p_value:.6f}",
                        "Mean BIN Value": f"{c.mean_bin_value:.4f}",
                        "Best Equipment": c.best_equipment,
                        "Best Mean": f"{c.best_mean_value:.4f}",
                    })
                cls_df = pd.DataFrame(cls_data)

                # Bad 설비 하이라이트
                st.write("**Equipment Classification Table:**")

                def highlight_bad(row):
                    if row["Classification"] == "Bad":
                        return ["background-color: #ffcccc"] * len(row)
                    elif row["Classification"] == "Good (Best)":
                        return ["background-color: #ccffcc"] * len(row)
                    return [""] * len(row)

                st.dataframe(cls_df.style.apply(highlight_bad, axis=1), use_container_width=True)

                st.download_button(
                    "Download Equipment Classification CSV",
                    data=df_to_csv_bytes(cls_df),
                    file_name="stage4_equipment_classification.csv",
                    mime="text/csv",
                )

                # 차트
                st.write("**Equipment Classification Chart:**")
                fig = plot_stage4_equipment(result)
                if fig:
                    st.pyplot(fig)
                    plt.close(fig)

                # 퍼널 차트
                if feature_names and metadata:
                    st.divider()
                    st.write("**Pipeline Summary: Test Count Reduction**")
                    fig = plot_pipeline_funnel(
                        result,
                        n_features=len(feature_names),
                        n_steps=len(metadata.step_names),
                        n_factors=len(metadata.factor_names),
                    )
                    st.pyplot(fig)
                    plt.close(fig)
            else:
                st.warning("No equipment classification results.")


if __name__ == "__main__":
    main()
