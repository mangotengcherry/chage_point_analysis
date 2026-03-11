"""
Root Cause Analysis Pipeline 시각화 생성 스크립트
README.md에 삽입할 분석 과정/결과 차트를 생성한다.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

from src.process_data_generation import ProcessDataGenerator
from src.root_cause_pipeline import RootCauseAnalysisPipeline


OUTPUT_DIR = Path("docs/root_cause_results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DPI = 150

# 색상 팔레트
C_BLUE = "#1f77b4"
C_RED = "#d62728"
C_GREEN = "#2ca02c"
C_ORANGE = "#ff7f0e"
C_PURPLE = "#9467bd"
C_GRAY = "#cccccc"
C_DARK = "#333333"
C_TEAL = "#17becf"


def generate_dataset():
    """합성 데이터 + 파이프라인 실행"""
    print("[1/7] 합성 데이터 생성 중...")
    gen = ProcessDataGenerator(
        n_ref=1000, n_comp=100, n_features=470,
        n_steps=20, n_equipment_per_step=5, n_factors=2,
        n_bad_combinations=8, effect_sizes=(1.0, 2.0, 3.0),
        random_state=42,
    )
    dataset = gen.generate()

    print("[2/7] 파이프라인 실행 중...")
    pipeline = RootCauseAnalysisPipeline(
        alpha=0.05, voting_threshold=2, fdr_method="fdr_bh",
        skewness_threshold=1.0, eta_squared_min=0.01,
        xgb_n_estimators=100, xgb_max_depth=4,
        shap_top_n_bins=20, posthoc_alpha=0.05,
        random_state=42, verbose=True,
    )
    result = pipeline.run(
        dataset.ref_data, dataset.comp_data,
        dataset.feature_names, dataset.process_metadata,
    )
    return dataset, result


def fig1_pipeline_funnel(dataset, result):
    """Fig 1: 4단계 파이프라인 퍼널 차트 - 검정 횟수 감소 과정"""
    print("[3/7] 파이프라인 퍼널 차트 생성...")

    n_features = dataset.ref_data.shape[1]
    n_steps = len(dataset.process_metadata.step_names)
    n_factors = len(dataset.process_metadata.factor_names)
    brute_force = n_features * n_steps * n_factors

    stages = [
        f"Brute-Force\n(All BINs x Steps x Factors)",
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

    # 가로 막대 (퍼널)
    bar_width = 0.6
    y_positions = list(range(len(stages) - 1, -1, -1))

    # 로그 스케일 대신 비율 표시
    max_val = max(values)
    normalized = [v / max_val for v in values]

    for i, (y, val, norm, color, label) in enumerate(
        zip(y_positions, values, normalized, colors, stages)
    ):
        width = max(norm, 0.02)  # 최소 너비
        bar = ax.barh(y, width, height=bar_width, color=color,
                      edgecolor="white", linewidth=2, alpha=0.85)
        # 값 레이블
        if val >= 100:
            ax.text(width + 0.02, y, f"{val:,}", va="center",
                    fontsize=13, fontweight="bold", color=C_DARK)
        else:
            ax.text(width + 0.02, y, f"{val}", va="center",
                    fontsize=13, fontweight="bold", color=C_DARK)

    ax.set_yticks(y_positions)
    ax.set_yticklabels(stages, fontsize=11)
    ax.set_xlim(0, 1.35)
    ax.set_xticks([])

    # 감소율 화살표
    for i in range(len(values) - 1):
        if values[i] > 0 and values[i + 1] > 0:
            ratio = values[i] / values[i + 1]
            y_from = y_positions[i]
            y_to = y_positions[i + 1]
            ax.annotate(
                f"{ratio:.0f}x 감소" if ratio >= 2 else f"{ratio:.1f}x",
                xy=(0.5, (y_from + y_to) / 2),
                fontsize=10, ha="center", color=C_RED,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                          edgecolor=C_RED, alpha=0.9),
            )

    ax.set_title("Root Cause Pipeline: 검정 횟수 감소 과정", fontsize=14, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(False)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "pipeline_funnel.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def fig2_stage1_voting(dataset, result):
    """Fig 2: Stage 1 BIN Screening 투표 결과 히트맵"""
    print("[4/7] Stage 1 투표 히트맵 생성...")

    vm = result.stage1.voting_matrix  # (n_features, 3)
    gt_mask = dataset.bin_labels.astype(bool)
    changed_mask = vm.sum(axis=1) >= 2

    # 상위 40개 feature만 표시 (변경된 BIN 우선)
    # GT affected BINs + 일부 detected + 일부 normal
    gt_indices = np.where(gt_mask)[0]
    detected_indices = np.where(changed_mask & ~gt_mask)[0][:5]
    normal_indices = np.where(~changed_mask & ~gt_mask)[0][:5]
    show_indices = np.concatenate([gt_indices, detected_indices, normal_indices])
    show_indices = np.sort(show_indices)[:30]

    fig, ax = plt.subplots(figsize=(8, 10))

    show_vm = vm[show_indices]
    feature_labels = [dataset.feature_names[i] for i in show_indices]

    # 히트맵
    im = ax.imshow(show_vm, cmap="RdYlGn", aspect="auto", vmin=0, vmax=1)

    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["T-test", "KS Test", "Mann-Whitney"], fontsize=10)
    ax.set_yticks(range(len(show_indices)))

    # y축 레이블에 GT 마커 추가
    ylabels = []
    for i, idx in enumerate(show_indices):
        name = dataset.feature_names[idx]
        if gt_mask[idx]:
            ylabels.append(f"{name} *")
        else:
            ylabels.append(name)
    ax.set_yticklabels(ylabels, fontsize=8)

    # GT 행 강조
    for i, idx in enumerate(show_indices):
        if gt_mask[idx]:
            ax.add_patch(plt.Rectangle((-0.5, i - 0.5), 3, 1,
                                        fill=False, edgecolor=C_RED,
                                        linewidth=1.5, linestyle="--"))

    # 셀에 투표 결과 텍스트
    for i in range(show_vm.shape[0]):
        for j in range(show_vm.shape[1]):
            val = int(show_vm[i, j])
            color = "white" if val == 1 else C_DARK
            ax.text(j, i, "Sig" if val else "-", ha="center", va="center",
                    fontsize=8, color=color, fontweight="bold" if val else "normal")

    # 투표 합산 열 추가
    votes = show_vm.sum(axis=1).astype(int)
    for i, v in enumerate(votes):
        marker = "O" if v >= 2 else "X"
        color = C_GREEN if v >= 2 else C_GRAY
        ax.text(3.3, i, f"  {v}/3 → {marker}", ha="left", va="center",
                fontsize=9, fontweight="bold", color=color)

    ax.set_title("Stage 1: BIN Screening (2+/3 투표)\n(* = Ground Truth Bad BIN, 빨간 테두리)",
                 fontsize=12, fontweight="bold")

    legend_elements = [
        mpatches.Patch(facecolor="#2ca02c", label="유의 (Significant)"),
        mpatches.Patch(facecolor="#d4e6b5", label="비유의 (Not Significant)"),
        Line2D([0], [0], color=C_RED, linestyle="--", linewidth=1.5, label="Ground Truth Bad BIN"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=9)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "stage1_voting_heatmap.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def fig3_stage2_volcano(dataset, result):
    """Fig 3: Stage 2 Volcano Plot (p-value vs effect size)"""
    print("[5/7] Stage 2 Volcano Plot 생성...")

    if not result.stage2.all_tests:
        print("  Stage 2 결과 없음, 스킵")
        return

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # --- Panel A: Volcano plot (FDR p-value vs eta-squared) ---
    ax = axes[0]
    gt_combos = {
        (bc["bin_idx"], bc["step"], bc["factor"])
        for bc in dataset.ground_truth.bad_combinations
    }

    for t in result.stage2.all_tests:
        is_gt = (t.bin_idx, t.step_name, t.factor_name) in gt_combos
        neg_log_p = -np.log10(max(t.p_value_fdr, 1e-300))
        eta = t.eta_squared

        if t.is_practically_significant and is_gt:
            color, marker, size, zorder = C_RED, "s", 80, 10
        elif t.is_practically_significant and not is_gt:
            color, marker, size, zorder = C_ORANGE, "D", 60, 8
        elif is_gt:
            color, marker, size, zorder = C_PURPLE, "^", 60, 6
        else:
            color, marker, size, zorder = C_GRAY, "o", 15, 1

        ax.scatter(eta, neg_log_p, c=color, marker=marker, s=size,
                   alpha=0.7, zorder=zorder, edgecolors="white", linewidth=0.5)

    # 임계선
    ax.axhline(-np.log10(0.05), color=C_BLUE, linestyle="--", alpha=0.5, label="FDR p=0.05")
    ax.axvline(0.01, color=C_ORANGE, linestyle="--", alpha=0.5, label="eta-squared=0.01")

    legend_elements = [
        Line2D([0], [0], marker="s", color="w", markerfacecolor=C_RED,
               markersize=10, label="검출 + GT (TP)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=C_ORANGE,
               markersize=8, label="검출 + non-GT (FP)"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor=C_PURPLE,
               markersize=8, label="미검출 GT (FN)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_GRAY,
               markersize=6, label="비유의"),
        Line2D([0], [0], color=C_BLUE, linestyle="--", label="FDR p=0.05"),
        Line2D([0], [0], color=C_ORANGE, linestyle="--", label="eta-sq=0.01"),
    ]
    ax.legend(handles=legend_elements, fontsize=8, loc="upper left")
    ax.set_xlabel("Eta-squared (Effect Size)", fontsize=11)
    ax.set_ylabel("-log10(FDR p-value)", fontsize=11)
    ax.set_title("(A) Stage 2: Volcano Plot\nFDR 보정 p-value vs 효과크기", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.2)

    # --- Panel B: FDR 보정 전후 p-value 비교 ---
    ax2 = axes[1]
    raw_ps = [t.p_value_raw for t in result.stage2.all_tests]
    fdr_ps = [t.p_value_fdr for t in result.stage2.all_tests]
    is_sig = [t.is_practically_significant for t in result.stage2.all_tests]
    is_gt_list = [
        (t.bin_idx, t.step_name, t.factor_name) in gt_combos
        for t in result.stage2.all_tests
    ]

    for raw, fdr, sig, gt in zip(raw_ps, fdr_ps, is_sig, is_gt_list):
        if sig and gt:
            color, size, alpha = C_RED, 50, 0.9
        elif sig:
            color, size, alpha = C_ORANGE, 40, 0.8
        elif gt:
            color, size, alpha = C_PURPLE, 40, 0.8
        else:
            color, size, alpha = C_GRAY, 8, 0.3
        ax2.scatter(-np.log10(max(raw, 1e-300)), -np.log10(max(fdr, 1e-300)),
                    c=color, s=size, alpha=alpha, edgecolors="white", linewidth=0.3)

    # 대각선 (보정 없음)
    lim = max(ax2.get_xlim()[1], ax2.get_ylim()[1])
    ax2.plot([0, lim], [0, lim], "k--", alpha=0.3, label="No correction")
    ax2.axhline(-np.log10(0.05), color=C_BLUE, linestyle=":", alpha=0.5)
    ax2.axvline(-np.log10(0.05), color=C_BLUE, linestyle=":", alpha=0.5)

    ax2.set_xlabel("-log10(Raw p-value)", fontsize=11)
    ax2.set_ylabel("-log10(FDR-corrected p-value)", fontsize=11)
    ax2.set_title("(B) FDR Benjamini-Hochberg 보정 효과\n(대각선 위 = 보정으로 p 증가)", fontsize=12, fontweight="bold")
    ax2.grid(True, alpha=0.2)

    n_raw_sig = sum(1 for p in raw_ps if p < 0.05)
    n_fdr_sig = sum(1 for t in result.stage2.all_tests if t.is_significant)
    ax2.text(0.95, 0.05,
             f"Raw p<0.05: {n_raw_sig}\nFDR p<0.05: {n_fdr_sig}\n감소: {n_raw_sig - n_fdr_sig}",
             transform=ax2.transAxes, fontsize=10, ha="right", va="bottom",
             bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8))

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "stage2_volcano_fdr.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def fig4_stage3_shap(dataset, result):
    """Fig 4: Stage 3 SHAP Root Cause 랭킹"""
    print("[6/7] Stage 3 SHAP 랭킹 차트 생성...")

    if not result.stage3.top_contributors_per_bin:
        print("  Stage 3 결과 없음, 스킵")
        return

    gt_combos = {
        (bc["bin_idx"], bc["step"], bc["factor"])
        for bc in dataset.ground_truth.bad_combinations
    }

    bins = list(result.stage3.top_contributors_per_bin.keys())
    n_bins = min(len(bins), 6)

    fig, axes = plt.subplots(1, n_bins, figsize=(4 * n_bins, 5), sharey=False)
    if n_bins == 1:
        axes = [axes]

    for i, bin_name in enumerate(bins[:n_bins]):
        ax = axes[i]
        contribs = result.stage3.top_contributors_per_bin[bin_name]

        labels = []
        values = []
        colors = []
        for c in contribs:
            short_label = f"{c.step_name}\n{c.factor_name}"
            labels.append(short_label)
            values.append(c.shap_importance)
            is_gt = (c.bin_idx, c.step_name, c.factor_name) in gt_combos
            colors.append(C_RED if is_gt else C_BLUE)

        y_pos = range(len(labels) - 1, -1, -1)
        bars = ax.barh(list(y_pos), values, color=colors, edgecolor="white",
                       height=0.6, alpha=0.85)

        ax.set_yticks(list(y_pos))
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("SHAP Importance", fontsize=9)

        perf = result.stage3.model_performance.get(bin_name, {})
        r2 = perf.get("r2", 0)
        ax.set_title(f"{bin_name}\n(R2={r2:.3f})", fontsize=11, fontweight="bold")

        # 값 레이블
        for bar, val in zip(bars, values):
            ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2,
                    f"{val:.4f}", va="center", fontsize=8)

        ax.grid(True, alpha=0.2, axis="x")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    legend_elements = [
        mpatches.Patch(facecolor=C_RED, label="Ground Truth (Bad 조합)"),
        mpatches.Patch(facecolor=C_BLUE, label="Other"),
    ]
    fig.legend(handles=legend_elements, loc="upper center", ncol=2,
               fontsize=10, bbox_to_anchor=(0.5, 1.02))

    fig.suptitle("Stage 3: XGBoost/SHAP Root Cause 기여도 랭킹",
                 fontsize=14, fontweight="bold", y=1.08)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "stage3_shap_ranking.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def fig5_stage4_equipment(dataset, result):
    """Fig 5: Stage 4 설비 분류 결과 + Boxplot"""
    print("[7/7] Stage 4 설비 분류 차트 생성...")

    if not result.stage4.classifications:
        print("  Stage 4 결과 없음, 스킵")
        return

    gt_bad_set = {
        (bc["bin_idx"], bc["step"], bc["factor"], bc["bad_value"])
        for bc in dataset.ground_truth.bad_combinations
    }

    # 조합별 그룹핑
    combo_map = {}
    for c in result.stage4.classifications:
        key = (c.bin_name, c.step_name, c.factor_name)
        if key not in combo_map:
            combo_map[key] = []
        combo_map[key].append(c)

    n_combos = min(len(combo_map), 6)
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes_flat = axes.flatten()

    for idx, ((bin_name, step, factor), classifications) in enumerate(
        list(combo_map.items())[:n_combos]
    ):
        ax = axes_flat[idx]

        # 설비별 분류 정보
        eq_names = []
        eq_means = []
        eq_colors = []
        eq_markers = []

        for c in sorted(classifications, key=lambda x: x.mean_bin_value):
            eq_names.append(c.equipment_value.split("_")[-1])
            eq_means.append(c.mean_bin_value)
            if c.classification == "Bad":
                eq_colors.append(C_RED)
            elif c.classification == "Good (Best)":
                eq_colors.append(C_GREEN)
            else:
                eq_colors.append(C_BLUE)

            # GT 확인
            is_gt = (c.bin_idx, c.step_name, c.factor_name, c.equipment_value) in gt_bad_set
            eq_markers.append("*" if is_gt else "o")

        bars = ax.bar(range(len(eq_names)), eq_means, color=eq_colors,
                      edgecolor="white", linewidth=1.5, alpha=0.85)

        # GT 마커
        for j, (name, mean, marker) in enumerate(zip(eq_names, eq_means, eq_markers)):
            if marker == "*":
                ax.plot(j, mean + max(eq_means) * 0.05, "*", color="gold",
                        markersize=15, markeredgecolor=C_DARK, markeredgewidth=0.5,
                        zorder=10)

        ax.set_xticks(range(len(eq_names)))
        ax.set_xticklabels(eq_names, fontsize=9)
        ax.set_ylabel("Mean BIN Value (%)", fontsize=9)
        ax.set_title(f"{bin_name}\n{step} / {factor}", fontsize=10, fontweight="bold")
        ax.grid(True, alpha=0.2, axis="y")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # 빈 서브플롯 숨기기
    for idx in range(n_combos, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    legend_elements = [
        mpatches.Patch(facecolor=C_RED, label="Bad"),
        mpatches.Patch(facecolor=C_GREEN, label="Good (Best)"),
        mpatches.Patch(facecolor=C_BLUE, label="Good"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor="gold",
               markeredgecolor=C_DARK, markersize=15, label="Ground Truth Bad"),
    ]
    fig.legend(handles=legend_elements, loc="upper center", ncol=4,
               fontsize=11, bbox_to_anchor=(0.5, 1.02))

    fig.suptitle("Stage 4: Post-hoc 설비 분류 (Good/Bad)",
                 fontsize=14, fontweight="bold", y=1.06)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "stage4_equipment_classification.png",
                dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def fig6_ground_truth_summary(dataset, result):
    """Fig 6: Ground Truth 매칭 요약 (전체 파이프라인 정확도)"""
    gt_combos = {
        (bc["bin_idx"], bc["step"], bc["factor"])
        for bc in dataset.ground_truth.bad_combinations
    }
    gt_bad_set = {
        (bc["bin_idx"], bc["step"], bc["factor"], bc["bad_value"])
        for bc in dataset.ground_truth.bad_combinations
    }

    # 각 Stage별 정확도
    # Stage 1: BIN-level
    gt_bins = {bc["bin_idx"] for bc in dataset.ground_truth.bad_combinations}
    s1_bins = set(result.stage1.changed_bin_indices)
    s1_tp = len(gt_bins & s1_bins)
    s1_fn = len(gt_bins - s1_bins)

    # Stage 2: Combination-level
    s2_combos = {
        (t.bin_idx, t.step_name, t.factor_name)
        for t in result.stage2.significant_tests
    }
    s2_tp = len(gt_combos & s2_combos)
    s2_fp = len(s2_combos - gt_combos)
    s2_fn = len(gt_combos - s2_combos)

    # Stage 4: Equipment-level
    detected_bad = {
        (c.bin_idx, c.step_name, c.factor_name, c.equipment_value)
        for c in result.stage4.classifications if c.classification == "Bad"
    }
    s4_tp = len(gt_bad_set & detected_bad)
    s4_fp = len(detected_bad - gt_bad_set)
    s4_fn = len(gt_bad_set - detected_bad)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Stage 1
    ax = axes[0]
    categories = ["TP\n(검출)", "FN\n(미탐)"]
    vals = [s1_tp, s1_fn]
    colors = [C_GREEN, C_ORANGE]
    bars = ax.bar(categories, vals, color=colors, edgecolor="white", width=0.5)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                str(val), ha="center", fontsize=14, fontweight="bold")
    recall = s1_tp / max(len(gt_bins), 1)
    ax.set_title(f"Stage 1: BIN Screening\nRecall={recall:.3f} ({s1_tp}/{len(gt_bins)})",
                 fontsize=11, fontweight="bold")
    ax.set_ylabel("Count")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Stage 2
    ax = axes[1]
    categories = ["TP", "FP", "FN"]
    vals = [s2_tp, s2_fp, s2_fn]
    colors = [C_GREEN, C_RED, C_ORANGE]
    bars = ax.bar(categories, vals, color=colors, edgecolor="white", width=0.5)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                str(val), ha="center", fontsize=14, fontweight="bold")
    s2_prec = s2_tp / max(s2_tp + s2_fp, 1)
    s2_rec = s2_tp / max(len(gt_combos), 1)
    ax.set_title(f"Stage 2: ANOVA/KW + FDR\nP={s2_prec:.3f}, R={s2_rec:.3f}",
                 fontsize=11, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Stage 4
    ax = axes[2]
    categories = ["TP", "FP", "FN"]
    vals = [s4_tp, s4_fp, s4_fn]
    colors = [C_GREEN, C_RED, C_ORANGE]
    bars = ax.bar(categories, vals, color=colors, edgecolor="white", width=0.5)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                str(val), ha="center", fontsize=14, fontweight="bold")
    s4_prec = s4_tp / max(s4_tp + s4_fp, 1)
    s4_rec = s4_tp / max(len(gt_bad_set), 1)
    ax.set_title(f"Stage 4: Equipment 분류\nP={s4_prec:.3f}, R={s4_rec:.3f}",
                 fontsize=11, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle("Ground Truth 대비 각 Stage 정확도", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "ground_truth_accuracy.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def fig7_pipeline_overview(dataset, result):
    """Fig 7: 파이프라인 전체 아키텍처 다이어그램"""
    n_features = dataset.ref_data.shape[1]
    n_steps = len(dataset.process_metadata.step_names)
    n_factors = len(dataset.process_metadata.factor_names)

    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")

    # 박스 스타일
    box_style = dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor=C_DARK, linewidth=1.5)

    # Stage boxes
    stages = [
        (2, 7.5, f"Stage 1: BIN Screening\n3종 통계검정 투표 (2+/3)\n{n_features} BINs → {result.stage1.n_changed}개 변경 검출", "#E3F2FD"),
        (2, 5.5, f"Stage 2: Hierarchical ANOVA/KW\nFDR BH 보정 + eta-squared ≥ 0.01\n{result.stage2.n_total_tests:,} 검정 → {result.stage2.n_significant_after_effect_size}개 유의 조합", "#FFF3E0"),
        (2, 3.5, f"Stage 3: XGBoost + SHAP\nBIN별 공정 인자 기여도 랭킹\n{len(result.stage3.top_contributors_per_bin)} BINs 분석", "#F3E5F5"),
        (2, 1.5, f"Stage 4: Post-hoc 설비 분류\nBest 설비 기준 pairwise 검정\nBad {result.stage4.n_bad_equipment}건, Good {result.stage4.n_good_equipment}건", "#FFEBEE"),
    ]

    for x, y, text, color in stages:
        bbox = dict(boxstyle="round,pad=0.6", facecolor=color, edgecolor=C_DARK, linewidth=1.5)
        ax.text(x, y, text, fontsize=10, ha="left", va="center", bbox=bbox,
                fontfamily="Malgun Gothic")

    # 오른쪽 설명 블록
    details = [
        (10, 7.5, "T-test + KS + Mann-Whitney\np < 0.05 기준, 2개 이상 유의 시 검출\n→ 검정 횟수 대폭 감소 효과", C_BLUE),
        (10, 5.5, f"Changed BINs × {n_steps} Steps × {n_factors} Factors\nskewness > 1.0 → Kruskal-Wallis\n아니면 One-way ANOVA", C_ORANGE),
        (10, 3.5, "Label Encoding → XGBoost Regressor\nSHAP TreeExplainer → 기여도\n어떤 Step/Factor가 원인인지 순위화", C_PURPLE),
        (10, 1.5, "Best 설비(최저 불량률) vs 나머지\nMann-Whitney + FDR 보정\nmean > Best면 Bad로 분류", C_RED),
    ]

    for x, y, text, color in details:
        bbox = dict(boxstyle="round,pad=0.4", facecolor="white",
                    edgecolor=color, linewidth=1, alpha=0.9)
        ax.text(x, y, text, fontsize=9, ha="left", va="center", bbox=bbox,
                color=C_DARK, fontfamily="Malgun Gothic")

    # 화살표
    for i in range(3):
        y_from = stages[i][1] - 0.5
        y_to = stages[i + 1][1] + 0.5
        ax.annotate("", xy=(3.5, y_to), xytext=(3.5, y_from),
                    arrowprops=dict(arrowstyle="->", color=C_DARK, lw=2))

    # 점선 연결
    for i in range(4):
        sx = 7.5
        sy = stages[i][1]
        ex = 9.8
        ax.plot([sx, ex], [sy, sy], "--", color=C_GRAY, linewidth=1)

    ax.set_title("Root Cause Analysis Pipeline Architecture",
                 fontsize=16, fontweight="bold", pad=20)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "pipeline_architecture.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def main():
    dataset, result = generate_dataset()

    fig1_pipeline_funnel(dataset, result)
    fig2_stage1_voting(dataset, result)
    fig3_stage2_volcano(dataset, result)
    fig4_stage3_shap(dataset, result)
    fig5_stage4_equipment(dataset, result)
    fig6_ground_truth_summary(dataset, result)
    fig7_pipeline_overview(dataset, result)

    # 결과 데이터도 CSV로 저장
    if result.stage2.significant_combinations is not None and len(result.stage2.significant_combinations) > 0:
        result.stage2.significant_combinations.to_csv(
            OUTPUT_DIR / "stage2_significant_combinations.csv", index=False
        )
    if result.stage4.classification_table is not None and len(result.stage4.classification_table) > 0:
        result.stage4.classification_table.to_csv(
            OUTPUT_DIR / "stage4_equipment_classification.csv", index=False
        )

    print(f"\n[완료] 모든 시각화가 {OUTPUT_DIR}/ 에 저장되었습니다.")


if __name__ == "__main__":
    main()
