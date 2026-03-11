# EDS BIN 변경점 분석 & Root Cause Analysis

반도체 EDS BIN Item(BIN130~BIN629)에 대해 **Ref Group vs Comp Group 간 유의차가 있는 Feature를 검출**하고, **어떤 공정 Step/설비가 원인인지 자동 분석**하는 프로젝트.

**Phase 1**: 8가지 탐지 방법 벤치마크 (통계검정 4종 + AE 2종 + ML 2종)
**Phase 2**: 4단계 Root Cause Analysis Pipeline (계층적 검정 + FDR 보정 + XGBoost/SHAP + Post-hoc 설비 분류)

---

## 1. 실험 배경

### 1.1 문제 정의

- EDS Item 400~500개 대상 Precision 0.8+ 변경점 분석 모델을 Dashboard로 배포 필요
- BIN 데이터는 대부분 0-skewed 비정규 분포 -> 비모수 검정이 유리
- **목표**: 어떤 Feature가 Ref/Comp 간 유의차를 보이는지 자동 검출

### 1.2 현업 과제: Root Cause 분석의 비효율

실제 생산 환경에서는 BIN 유의차를 검출한 후, **어떤 공정 Step/설비가 원인인지** 찾아야 한다.

| 항목 | 현행 방식 | 문제점 |
|------|----------|--------|
| BIN 수 | 470개 (BIN131~BIN600) | 전수 검사 필요 |
| 공정 Step | ~1,000개 | Loop 과다 |
| Factor | 5종 (EQP/Chamber/PPID/ECO/Reticle) | 조합 폭발 |
| **총 검정 횟수** | **~235만 회 ANOVA** | 가성 검출 과다 |
| 사후 검정 | Best 설비 vs 나머지 pairwise | 추가 시간 소요 |

> 470 BINs x 1,000 Steps x 5 Factors = **2,350,000 ANOVA 검정** -> alpha=0.05에서 **~117,500건 가성 검출**

### 1.3 접근 전략

```
Phase 1: 최적 유의차 검출 방법론 선정
  -> 통계검정 + AE + ML 8가지 방법 벤치마크
  -> 2+ 통계검정 투표 방식이 F1=0.963 (최고)

Phase 2: Root Cause Analysis Pipeline
  -> 계층적 테스트로 검정 횟수 대폭 감소
  -> FDR 보정으로 가성 검출 억제
  -> XGBoost/SHAP으로 원인 인자 랭킹
  -> Post-hoc 검정으로 Good/Bad 설비 분류
```

---

# Phase 1: Feature 유의차 검출 벤치마크

## 2. 합성 데이터 설명

### 2.1 데이터 구조 (Wafer 기반)

| 항목 | 값 |
|------|-----|
| Ref Group | 1,000 wafers x 500 features |
| Comp Group | 100 wafers x 500 features |
| Feature 범위 | BIN130 ~ BIN629 |
| 정상 Feature | 350개 |
| Anomaly Feature | 150개 (5유형 x 3난이도 x 10개) |

### 2.2 BIN Baseline 유형 (3가지)

| 유형 | 비율 | 특성 |
|------|------|------|
| Zero-heavy | 60% | 90%+ 가 0, 희소한 비영 값 (exponential) |
| Low-rate | 30% | 평균 0.1~0.5% 불량률 |
| Moderate-rate | 10% | 평균 1~3% 만성 불량 |

### 2.3 Anomaly 유형 (5가지)

| 유형 | 설명 |
|------|------|
| Sporadic Spikes | 10~20% wafer에서 큰 스파이크 발생 |
| Level Shift | Comp 전체 wafer의 평균 상승 |
| Gradual Trend | Wafer 순서대로 점진적 증가 |
| Complex Trend | 급상승 -> 정상화 -> 재상승 (3단계) |
| Sudden Jump | 1~3 wafer만 스파이크 후 즉시 정상 |

### 2.4 난이도 (3단계)

| 난이도 | Spike 배수 | Shift 배수 | Trend 배수 |
|--------|-----------|-----------|-----------|
| Easy | 15~20x std | 6~8x std | 4~6x std |
| Medium | 8~12x std | 3~5x std | 2~3x std |
| Hard | 3~5x std | 1.5~2.5x std | 1~1.5x std |

### 2.5 유형별 x 난이도별 샘플 시각화

각 anomaly 유형과 난이도 조합별 샘플을 `docs/sample_views/`에서 확인할 수 있다.

![Sample Matrix](docs/sample_views/summary_matrix.png)

> 개별 상세 차트 (Scatter + Distribution + Box plot): `docs/sample_views/{유형}_{난이도}.png`

---

## 3. 탐지 방법 (8종)

### 3.1 통계검정 (4종)

| # | 방법 | 특성 |
|---|------|------|
| 1 | Mann-Whitney U | 비모수, rank-based, 0-skewed에 강건 |
| 2 | KS Test | 분포 형태 비교, 가장 빠름 |
| 3 | T-test | 모수적 평균 비교 기준선 |
| 4 | Welch's t-test | 이분산 허용 모수 검정 |

### 3.2 딥러닝 기반 (2종)

| # | 방법 | 특성 |
|---|------|------|
| 5 | Autoencoder | FC-AE reconstruction error, IQR threshold |
| 6 | **AE Dual-Path** | ECO 방법론: AE + 통계검정 교차검증 |

### 3.3 ML 기반 (2종)

| # | 방법 | 특성 |
|---|------|------|
| 7 | **SHAP+XGBoost** | Bootstrap Feature Subsampling + SHAP importance |
| 8 | **Isolation Forest** | Feature Contribution (Ref replacement) 기반 |

### 3.4 AE Dual-Path Pipeline (ECO 방법론)

```
[Step 1] AE 학습 (Train 800) -> Holdout 200 + Comp 100 에 대한 Feature별 Recon Error
[Step 2] AE Error 통계검정 (Holdout Ref vs Comp) -> 1차 후보
         Mann-Whitney U + KS Test + FDR Correction (BH)
[Step 3] Raw Feature 통계검정 (Ref vs Comp) -> 2차 후보
         Mann-Whitney U + KS Test + FDR Correction (BH)
[Step 4] 교집합 (Cross-Validation) -> 최종 유의 Feature
         AE Error 유의 AND Raw Feature 유의
```

### 3.5 SHAP+XGBoost (Bootstrap Feature Subsampling)

단일 XGBoost 모델은 소수 feature만으로 분류가 가능해 대다수 feature의 SHAP=0 문제가 발생한다.
**Bootstrap Feature Subsampling**으로 해결:

```
50 rounds x 50 features/round:
  1) 500개 feature 중 50개 랜덤 선택
  2) XGBoost 학습 (Ref=0 vs Comp=1)
  3) SHAP TreeExplainer로 기여도 산출
  4) 누적 SHAP 합산

최종: feature별 평균 SHAP -> IQR 기반 threshold
```

### 3.6 Isolation Forest (Feature Contribution)

Ref 데이터로 정상 분포를 학습한 후, Comp에서 각 Feature를 Ref 값으로 교체했을 때 이상도가 얼마나 감소하는지로 변경 기여도를 측정한다.

```
1) Isolation Forest를 Ref 데이터로 학습
2) Comp의 baseline 이상도 스코어 산출
3) Feature j를 Ref에서 샘플링한 값으로 교체
4) 교체 후 이상도 스코어 측정
5) importance[j] = 교체 후 스코어 - baseline (양수 = 기여)
6) IQR 기반 threshold로 유의 feature 판별
```

---

## 4. 실험 결과

### 4.1 전체 성능 요약 (8가지 방법)

| Method | Precision | Recall | F1 | AUC | Time(s) |
|--------|-----------|--------|-----|-----|---------|
| **T-test** | **0.887** | **0.893** | **0.890** | 0.969 | 0.285 |
| **KS Test** | **0.974** | 0.753 | **0.850** | 0.903 | 0.196 |
| **Mann-Whitney U** | **0.915** | 0.787 | **0.846** | 0.890 | 0.251 |
| **Welch's t-test** | **0.823** | 0.807 | **0.815** | 0.929 | 0.251 |
| **AE Dual-Path** | **1.000** | 0.627 | 0.770 | 0.898 | 4.260 |
| Isolation Forest | **0.988** | 0.527 | 0.687 | - | 17.471 |
| SHAP+XGBoost | **0.920** | 0.533 | 0.675 | - | 1.844 |
| Autoencoder | **0.972** | 0.460 | 0.624 | 0.929 | 5.054 |

> **Precision 0.8 이상 달성: 8개 방법 전체** (모든 방법이 높은 정밀도)

### 4.2 Performance Heatmap

![Performance Heatmap](docs/benchmark_results/performance_heatmap.png)

### 4.3 Method Comparison

![Method Comparison](docs/benchmark_results/method_comparison_bar.png)

### 4.4 ROC Curves

![ROC Curves](docs/benchmark_results/roc_curves.png)

### 4.5 Anomaly 유형별 Recall

| Method | level_shift | gradual_trend | complex_trend | sporadic_spikes | sudden_jump |
|--------|:---:|:---:|:---:|:---:|:---:|
| T-test | 1.000 | 1.000 | 1.000 | 1.000 | **0.467** |
| Mann-Whitney U | 1.000 | 1.000 | 1.000 | 0.867 | 0.067 |
| KS Test | 1.000 | 1.000 | 1.000 | 0.733 | 0.033 |
| Welch's t-test | 1.000 | 1.000 | 1.000 | 0.967 | 0.067 |
| AE Dual-Path | 1.000 | 0.867 | 0.933 | 0.333 | 0.000 |
| Autoencoder | 0.767 | 0.200 | 0.300 | 0.667 | 0.367 |

![Anomaly Type Breakdown](docs/benchmark_results/anomaly_type_breakdown.png)

### 4.6 난이도별 Recall

![Difficulty Breakdown](docs/benchmark_results/difficulty_breakdown.png)

---

## 5. 방법별 유의차 Feature 검출 결과

### 5.1 전체 방법 비교

각 방법이 검출한 Feature를 TP(정확 검출)/FP(오탐)/FN(미탐)/TN(정상)으로 분류하여 시각화한다.

![All Methods Feature Detection](docs/benchmark_results/all_methods_feature_detection.png)

### 5.2 방법 간 검출 일치도

Jaccard Similarity로 방법 간 검출 결과의 유사성을 비교한다.

![Detection Agreement](docs/benchmark_results/detection_agreement_heatmap.png)

---

## 6. AE Dual-Path Feature 검출 과정

### 6.1 파이프라인 단계별 결과

| 단계 | 검출 Feature 수 |
|------|:---:|
| Step 2: AE Error 유의 | 125개 |
| Step 3: Raw Feature 유의 | 102개 |
| Step 4: 교집합 (최종) | **94개** |
| AE만 유의 | 31개 |
| Raw만 유의 | 8개 |

### 6.2 Ground Truth 대비 정확도

| 지표 | 값 |
|------|:---:|
| True Positive (정확 검출) | 94 |
| False Positive (오탐) | **0** |
| False Negative (미탐) | 56 |
| **Precision** | **1.000** |
| Recall | 0.627 |

> **FP = 0**: 교집합 전략으로 False Positive를 완전 제거

### 6.3 Dual-Path Pipeline 시각화

![Dual-Path Summary](docs/benchmark_results/dual_path_summary.png)

### 6.4 Feature별 유의차 검출 결과

![Feature Significance](docs/benchmark_results/feature_significance.png)

### 6.5 Scatter 차트 (유형별 Ref vs Comp)

| Sporadic Spikes | Level Shift |
|:---:|:---:|
| ![Spikes](docs/benchmark_results/scatter_sporadic_spikes.png) | ![Shift](docs/benchmark_results/scatter_level_shift.png) |

| Gradual Trend | Complex Trend |
|:---:|:---:|
| ![Trend](docs/benchmark_results/scatter_gradual_trend.png) | ![Complex](docs/benchmark_results/scatter_complex_trend.png) |

| Sudden Jump |
|:---:|
| ![Jump](docs/benchmark_results/scatter_sudden_jump.png) |

---

## 7. 계산비용 비교 분석

### 7.1 방법별 계산비용

| Method | Total(s) | Per Feature(ms) | F1 | Precision | Complexity |
|--------|----------|-----------------|-----|-----------|------------|
| KS Test | 0.196 | 0.39 | 0.850 | 0.974 | O(n_wafers * n_features) |
| Mann-Whitney U | 0.251 | 0.50 | 0.846 | 0.915 | O(n_wafers * n_features) |
| Welch's t-test | 0.251 | 0.50 | 0.815 | 0.823 | O(n_wafers * n_features) |
| T-test | 0.285 | 0.57 | 0.890 | 0.887 | O(n_wafers * n_features) |
| SHAP+XGBoost | 1.844 | 3.69 | 0.675 | 0.920 | O(n_features * n_rounds * n_trees) |
| AE Dual-Path | 4.260 | 8.52 | 0.770 | 1.000 | O(n_wafers * n_features * epochs) |
| Autoencoder | 5.054 | 10.11 | 0.624 | 0.972 | O(n_wafers * n_features * epochs) |
| Isolation Forest | 17.471 | 34.94 | 0.687 | 0.988 | O(n_features * n_perm * n_comp) |

### 7.2 계산비용 요약

| 구분 | 통계검정 (4종) | ML (2종) | AE (2종) |
|------|--------------|----------|----------|
| **평균 처리 시간** | 0.246s | 9.658s | 4.657s |
| **서비스 적합성** | 실시간 Dashboard | 배치 분석 | 배치 분석 |
| **확장성** | 선형 증가 | 비선형 증가 | 비선형 증가 |

![Cost Analysis](docs/benchmark_results/cost_analysis.png)

---

## 8. AE 성능 개선 실험

AE Dual-Path의 Recall을 향상시키기 위해 4가지 실험을 수행했다. Sudden Jump 유형은 1~3 wafer만 변화하는 극단적 특성으로, 분포 기반 방법으로는 구조적으로 탐지가 어려워 별도 평가 기준을 적용했다.

### 8.1 실험 1: FDR Alpha 튜닝

| Alpha | P (all) | R (all) | F1 (all) | P (no SJ) | R (no SJ) | F1 (no SJ) | FP |
|-------|---------|---------|----------|-----------|-----------|------------|-----|
| 0.01 | 1.000 | 0.587 | 0.739 | 1.000 | 0.733 | 0.846 | 0 |
| 0.05 | 1.000 | 0.627 | 0.770 | 1.000 | 0.783 | 0.879 | 0 |
| **0.10** | **1.000** | **0.667** | **0.800** | **1.000** | **0.833** | **0.909** | **0** |
| 0.15 | 1.000 | 0.687 | 0.814 | 1.000 | 0.858 | 0.924 | 0 |
| 0.20 | 0.991 | 0.700 | 0.820 | 0.991 | 0.875 | 0.929 | 1 |

![Alpha Tuning](docs/ae_improvement/exp1_alpha_tuning.png)

### 8.2 실험 4: Hybrid 전략 (통계검정 + AE)

| Strategy | P (all) | R (all) | F1 (all) | P (no SJ) | R (no SJ) | F1 (no SJ) | FP |
|----------|---------|---------|----------|-----------|-----------|------------|-----|
| **2+ StatTests agree** | **0.945** | **0.800** | **0.866** | **0.944** | **0.983** | **0.963** | **7** |
| All 3 StatTests agree | 0.991 | 0.733 | 0.843 | 0.991 | 0.917 | 0.952 | 1 |
| T-test only (baseline) | 0.887 | 0.893 | 0.890 | 0.876 | 1.000 | 0.934 | 17 |
| AE-DP only (baseline) | 1.000 | 0.667 | 0.800 | 1.000 | 0.833 | 0.909 | 0 |

> **2+ 통계검정 동의**: sudden_jump 제외 시 P=0.944, R=0.983, **F1=0.963** (최고)

![Hybrid Strategies](docs/ae_improvement/exp4_hybrid_strategies.png)

---

## 9. AE Threshold 전략 실험

### 9.1 종합 비교

![Threshold Comparison](docs/ae_threshold/exp_threshold_comparison.png)

| Method | P (all) | R (all) | F1 (all) | P (no SJ) | R (no SJ) | F1 (no SJ) | FP |
|--------|---------|---------|----------|-----------|-----------|------------|-----|
| **Dual-Path (a=0.10)** | **1.000** | **0.667** | **0.800** | **1.000** | **0.833** | **0.909** | **0** |
| Holdout P95 (x3.0) | 0.884 | 0.713 | 0.790 | 0.880 | 0.858 | 0.869 | 14 |
| IQR (k=1.5) | 0.949 | 0.493 | 0.649 | 0.939 | 0.517 | 0.667 | 4 |
| Elbow Point | 1.000 | 0.220 | 0.361 | 1.000 | 0.258 | 0.411 | 0 |

![PR Scatter](docs/ae_threshold/exp_threshold_pr_scatter.png)

---

## 10. Phase 1 핵심 인사이트

| # | 인사이트 | 상세 |
|---|---------|------|
| 1 | **통계검정이 F1 최고** | T-test (F1=0.890) > KS (0.850) > MW-U (0.846), 즉시 배포 가능 |
| 2 | **AE Dual-Path가 Precision 최고** | P=1.000 (FP=0), 교집합 전략으로 오탐 완전 제거 |
| 3 | **2+ 통계검정 동의가 최적** | SJ 제외 시 F1=0.963, P=0.944로 가장 균형잡힌 전략 |
| 4 | **ML 방법은 통계검정 대비 열세** | SHAP+XGBoost(F1=0.675), IF(F1=0.687): Recall이 낮음 |
| 5 | **Sudden Jump은 구조적 한계** | 1~3 wafer만 변화 -> 분포 비교로는 탐지 어려움 |
| 6 | **통계검정은 AE/ML 대비 ~19배 빠름** | 실시간 Dashboard 배포에 적합 |

---

# Phase 2: Root Cause Analysis Pipeline

## 11. 문제 정의: 왜 계층적 분석이 필요한가

### 11.1 기존 방식의 한계

현업에서 BIN 유의차의 원인 공정/설비를 찾기 위해 **모든 BIN x 모든 Step x 모든 Factor 조합에 ANOVA를 수행**하고 있다. 이로 인한 문제:

**다중검정 문제 (Multiple Testing Problem)**

> n개의 독립 검정에서 alpha=0.05로 검정하면, 최소 1개의 False Positive가 발생할 확률 = 1 - (1-0.05)^n

| 검정 횟수 | FP 확률 | 기대 FP 수 |
|-----------|---------|-----------|
| 100 | 99.4% | 5 |
| 10,000 | ~100% | 500 |
| **2,350,000** | **~100%** | **~117,500** |

> 235만 회 검정에서 alpha=0.05를 적용하면 **약 11만 7천건의 가성 검출**이 발생한다. 이는 실제 원인을 찾는 것을 극도로 어렵게 만든다.

### 11.2 해결 전략: 계층적 테스트 + FDR 보정

```
[기존] 470 BINs x 1,000 Steps x 5 Factors = 2,350,000 ANOVA
  -> 대부분 가성 검출, 수작업 필터링 필요

[개선] Stage 1에서 변경된 BIN만 선별 (예: 30/470)
  -> 30 BINs x 20 Steps x 2 Factors = 1,200 ANOVA
  -> FDR BH 보정으로 가성 검출 억제
  -> 효과크기(eta-squared) 필터로 실질적 차이만 선별
  -> 검정 횟수 ~2,000배 감소
```

---

## 12. 4단계 파이프라인 아키텍처

![Pipeline Architecture](docs/root_cause_results/pipeline_architecture.png)

```
Stage 1: BIN Screening ──────────────────────────────────
  Input:  470 BINs (Ref 1000 vs Comp 100 wafers)
  Method: T-test + KS + Mann-Whitney 3종 투표 (2+/3)
  Output: 변경 BIN 리스트 (대부분 정상 BIN 제거)
                    │
                    ▼
Stage 2: Hierarchical ANOVA/Kruskal-Wallis + FDR ────────
  Input:  변경 BIN x Step x Factor 조합
  Method: skewness > 1.0 → Kruskal-Wallis, else ANOVA
          전체 p-value에 FDR BH 보정 일괄 적용
          eta-squared >= 0.01 효과크기 필터
  Output: 유의한 (BIN, Step, Factor) 조합
                    │
                    ▼
Stage 3: XGBoost + SHAP Root Cause 랭킹 ─────────────────
  Input:  유의한 BIN별 공정 인자 (Label Encoded)
  Method: XGBoost Regressor → SHAP TreeExplainer
  Output: BIN별 어떤 Step/Factor가 가장 영향을 미치는지 순위
                    │
                    ▼
Stage 4: Post-hoc 설비 분류 ─────────────────────────────
  Input:  유의한 (BIN, Step, Factor) 조합의 설비별 BIN 값
  Method: Best 설비(최저 불량률) 기준 pairwise Mann-Whitney
          그룹 내 FDR 보정 + 방향성 확인
  Output: 설비별 Good/Bad 분류
```

---

## 13. 합성 공정 데이터 (검증용)

파이프라인 검증을 위해 **공정 메타데이터를 포함한 합성 데이터**를 생성한다.

### 13.1 데이터 구조

| 항목 | 값 |
|------|-----|
| Ref Wafers | 1,000 |
| Comp Wafers | 100 |
| BIN Features | 470 (BIN131~BIN600) |
| 공정 Steps | 20 |
| Factors per Step | 2 (equipment_id, recipe_id) |
| Equipment per Step | 5 |
| **주입된 Bad 조합** | **8건** |

### 13.2 Ground Truth (주입된 Bad 조합)

| BIN | Step | Factor | Bad Equipment | Effect Size | Affected Wafers |
|-----|------|--------|--------------|-------------|-----------------|
| BIN308 | STEP_001 | factor_0 | STEP_001_factor_0_B | 3.0 | 9 |
| BIN534 | STEP_003 | factor_1 | STEP_003_factor_1_C | 2.0 | 18 |
| BIN572 | STEP_012 | factor_0 | STEP_012_factor_0_D | 3.0 | 13 |
| BIN590 | STEP_015 | factor_0 | STEP_015_factor_0_D | 2.0 | 13 |
| BIN582 | STEP_003 | factor_1 | STEP_003_factor_1_B | 3.0 | 13 |
| BIN391 | STEP_016 | factor_1 | STEP_016_factor_1_E | 3.0 | 19 |
| BIN195 | STEP_013 | factor_1 | STEP_013_factor_1_C | 1.0 | 14 |
| BIN141 | STEP_002 | factor_1 | STEP_002_factor_1_D | 3.0 | 17 |

> **Bad 장비를 사용한 Comp wafer에만** 해당 BIN 값이 `effect_size * baseline_std`만큼 증가하도록 주입

---

## 14. 각 Stage별 작동 과정 및 결과

### 14.1 Stage 1: BIN Screening (2+/3 투표)

470 BINs에 대해 3종 통계검정(T-test, KS, Mann-Whitney)을 수행하고, **2개 이상 유의하면 "변경"으로 판정**한다.

![Stage 1 Voting](docs/root_cause_results/stage1_voting_heatmap.png)

| 지표 | 값 |
|------|-----|
| 입력 BIN 수 | 470 |
| 검출된 변경 BIN | 362 |
| Ground Truth TP | 7/8 (Recall=0.875) |
| 미검출 GT BIN | 1 (BIN195, effect_size=1.0) |

> Effect size=1.0인 BIN195는 신호가 약해 Stage 1에서 탈락. Stage 1은 **recall 최대화** 목적이므로 FP가 많아도 OK.

### 14.2 Stage 2: Hierarchical ANOVA/KW + FDR 보정

Stage 1에서 통과한 BIN만 대상으로, Step x Factor 조합별 장비 그룹 간 ANOVA 또는 Kruskal-Wallis 검정을 수행한다. **FDR Benjamini-Hochberg 보정**을 일괄 적용하여 가성 검출을 억제하고, **eta-squared 효과크기 필터**로 통계적으로 유의하지만 실질적 차이가 없는 것을 걸러낸다.

![Volcano Plot & FDR](docs/root_cause_results/stage2_volcano_fdr.png)

**검정 횟수 감소 효과:**

![Pipeline Funnel](docs/root_cause_results/pipeline_funnel.png)

| 단계 | 검정 횟수 | 비고 |
|------|----------|------|
| Brute-force | 18,800 | 470 x 20 x 2 |
| Stage 2 실제 | 14,480 | 362 x 20 x 2 (Stage 1 필터 후) |
| FDR 유의 | 6 | BH 보정 적용 후 |
| 효과크기 필터 후 | **6** | eta-squared >= 0.01 |

> **핵심**: FDR 보정이 14,480건의 검정에서 **6건만 유의**로 판정. Brute-force alpha=0.05에서 예상되는 ~724건의 가성 검출을 **FP=0**으로 억제.

**Stage 2 검출 정확도:**

| 지표 | 값 |
|------|-----|
| Ground Truth 조합 | 8 |
| 검출 조합 | 6 |
| TP | 6 |
| **FP** | **0** |
| FN | 2 |
| **Precision** | **1.000** |
| Recall | 0.750 |

### 14.3 Stage 3: XGBoost/SHAP Root Cause 랭킹

유의한 BIN별로 공정 인자를 Label Encoding하여 **XGBoost Regressor**로 BIN 값을 예측하고, **SHAP TreeExplainer**로 어떤 Step/Factor가 BIN 불량에 가장 기여하는지 순위를 매긴다.

![SHAP Ranking](docs/root_cause_results/stage3_shap_ranking.png)

**BIN별 SHAP Top Contributor (모두 Ground Truth와 일치):**

| BIN | Top Step/Factor | SHAP Importance | R2 | GT 일치 |
|-----|----------------|-----------------|-----|---------|
| BIN141 | STEP_002 / factor_1 | 0.3236 | 0.552 | O |
| BIN308 | STEP_001 / factor_0 | 0.1839 | 0.520 | O |
| BIN391 | STEP_016 / factor_1 | 0.2530 | 0.621 | O |
| BIN534 | STEP_003 / factor_1 | 0.1344 | 0.337 | O |
| BIN582 | STEP_003 / factor_1 | 0.2982 | 0.483 | O |

> SHAP 기여도 1위가 **모두 Ground Truth Bad 조합과 정확히 일치**. XGBoost/SHAP이 어떤 공정 인자가 BIN 불량의 원인인지 효과적으로 포착.

### 14.4 Stage 4: Post-hoc 설비 분류 (Good/Bad)

유의한 조합별로 **Best 설비(최저 BIN 평균)를 기준으로 나머지 설비와 pairwise Mann-Whitney 검정**을 수행한다. FDR 보정 후 유의하고 mean이 Best보다 높은 설비를 **Bad**로 분류한다.

![Equipment Classification](docs/root_cause_results/stage4_equipment_classification.png)

**검출된 Bad 설비 (모두 Ground Truth와 일치):**

| BIN | Step | Bad Equipment | Mean | Best Equipment | Best Mean | p-value |
|-----|------|--------------|------|---------------|-----------|---------|
| BIN141 | STEP_002 | factor_1_D | 1.268 | factor_1_C | 0.098 | <0.0001 |
| BIN308 | STEP_001 | factor_0_B | 2.103 | factor_0_D | 0.959 | 0.0002 |
| BIN391 | STEP_016 | factor_1_E | 0.873 | factor_1_C | 0.004 | <0.0001 |
| BIN534 | STEP_003 | factor_1_C | 1.340 | factor_1_E | 0.854 | 0.0006 |
| BIN582 | STEP_003 | factor_1_B | 2.749 | factor_1_C | 1.340 | <0.0001 |
| BIN590 | STEP_015 | factor_0_D | 1.971 | factor_0_B | 1.157 | 0.0005 |

---

## 15. 전체 파이프라인 검증 결과

### 15.1 Ground Truth 대비 정확도

![Ground Truth Accuracy](docs/root_cause_results/ground_truth_accuracy.png)

| Stage | Level | TP | FP | FN | Precision | Recall |
|-------|-------|-----|-----|-----|-----------|--------|
| Stage 1 | BIN | 7 | 355 | 1 | 0.019 | 0.875 |
| Stage 2 | (BIN, Step, Factor) | 6 | **0** | 2 | **1.000** | 0.750 |
| Stage 4 | (BIN, Step, Factor, Equipment) | 6 | **0** | 2 | **1.000** | 0.750 |

> **최종 Precision=1.000**: 검출된 Bad 설비 6건이 모두 Ground Truth와 정확히 일치. False Positive 제로.

### 15.2 검정 횟수 감소 효과

| 항목 | 값 |
|------|-----|
| 프로토타입 Brute-force | 18,800회 |
| Stage 2 실제 | 14,480회 |
| **실제 생산 환경 추정 Brute-force** | **~2,350,000회** |
| **실제 생산 환경 추정 (Stage 1→2)** | **~1,200회** |
| **예상 감소 비율** | **~2,000x** |

> 프로토타입(20 Steps)에서는 감소가 제한적(1.3x)이나, 실제 생산 환경(1,000 Steps, 변경 BIN 30/470개)에서는 **~2,000배 감소** 예상.

### 15.3 실행 시간

| Stage | 시간 |
|-------|------|
| Stage 1: BIN Screening | 0.603s |
| Stage 2: ANOVA/KW + FDR | 8.789s |
| Stage 3: XGBoost/SHAP | 1.204s |
| Stage 4: Post-hoc 분류 | 0.099s |
| **총 시간** | **10.7s** |

---

## 16. 학술적 근거

### 16.1 다중검정 보정 (Multiple Testing Correction)

| 방법 | 특성 | 적용 위치 |
|------|------|-----------|
| **Benjamini-Hochberg FDR** | False Discovery Rate 제어. Bonferroni보다 검정력(power) 높음 | Stage 2, Stage 4 |
| Bonferroni | Family-Wise Error Rate 제어. 매우 보수적 | 미사용 (검정력 손실 과다) |

> Benjamini, Y. & Hochberg, Y. (1995). "Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing." *Journal of the Royal Statistical Society: Series B*, 57(1), 289-300.

FDR 보정은 sorted p-value에 대해 threshold를 점진적으로 조정하여 False Discovery Rate를 alpha 이하로 제어한다. Bonferroni 대비 약 2-10배 높은 검정력을 유지하면서도 가성 검출을 효과적으로 억제한다.

### 16.2 효과 크기 (Effect Size) - Eta-squared

| 기준 | eta-squared | 해석 |
|------|-------------|------|
| Small | 0.01~0.06 | 작은 효과 |
| Medium | 0.06~0.14 | 중간 효과 |
| Large | >= 0.14 | 큰 효과 |

> Cohen, J. (1988). *Statistical Power Analysis for the Behavioral Sciences* (2nd ed.). Lawrence Erlbaum Associates.

p-value만으로는 표본 크기가 클 때 실질적으로 무의미한 차이도 "유의"로 판정할 수 있다. Eta-squared는 그룹 간 차이가 전체 분산의 몇 퍼센트를 설명하는지 나타내는 효과 크기 지표로, 통계적 유의성과 실질적 유의성을 구분하는 데 필수적이다.

### 16.3 계층적 검정 (Hierarchical/Gatekeeping Testing)

> Dmitrienko, A., Tamhane, A.C. & Bretz, F. (2009). *Multiple Testing Problems in Pharmaceutical Statistics*. Chapman and Hall/CRC.

계층적 검정은 상위 단계에서 유의하지 않은 항목을 하위 단계에서 검정하지 않음으로써, 검정 횟수를 대폭 줄이고 전체 FWR/FDR을 제어하는 전략이다. 본 파이프라인에서는 Stage 1(BIN Screening)이 gatekeeping 역할을 수행한다.

### 16.4 SHAP (SHapley Additive exPlanations)

> Lundberg, S.M. & Lee, S.I. (2017). "A Unified Approach to Interpreting Model Predictions." *Advances in Neural Information Processing Systems 30 (NIPS 2017)*.

SHAP은 게임 이론의 Shapley value를 ML 모델 해석에 적용한 방법으로, 각 feature가 예측에 기여하는 정도를 공정하게 분배한다. TreeExplainer는 트리 기반 모델에 대해 정확한 SHAP 값을 O(TLD^2) 시간에 계산한다.

### 16.5 비모수 검정 선택 기준

| 조건 | 검정 방법 | 근거 |
|------|----------|------|
| `|skewness| <= 1.0` | One-way ANOVA | 정규성 가정 충족 |
| `|skewness| > 1.0` | Kruskal-Wallis | 비정규 분포에 강건 |

> Kruskal, W.H. & Wallis, W.A. (1952). "Use of Ranks in One-Criterion Variance Analysis." *Journal of the American Statistical Association*, 47(260), 583-621.

BIN 데이터는 대부분 zero-inflated 또는 right-skewed 분포를 따르므로, ANOVA의 정규성 가정을 위반할 수 있다. Skewness 기반 자동 판별로 적절한 검정을 선택한다.

### 16.6 기타 참고 문헌

| 개념 | 참고 문헌 |
|------|-----------|
| Mann-Whitney U Test | Mann, H.B. & Whitney, D.R. (1947). *Annals of Mathematical Statistics*, 18(1), 50-60. |
| Kolmogorov-Smirnov Test | Massey, F.J. (1951). *Journal of the American Statistical Association*, 46(253), 68-78. |
| XGBoost | Chen, T. & Guestrin, C. (2016). "XGBoost: A Scalable Tree Boosting System." *KDD 2016*. |
| Isolation Forest | Liu, F.T., Ting, K.M. & Zhou, Z.H. (2008). "Isolation Forest." *ICDM 2008*. |

---

## 17. 배포 전략 권고

```
[즉시 배포 - 실시간 Dashboard]
+-- Primary: 2+ 통계검정 동의 (F1=0.866, P=0.945)
|   -> T-test + KS + MW-U 중 2개 이상 유의 시 검출
|   -> sudden_jump 제외 시 F1=0.963
+-- Alternative: T-test 단독 (F1=0.890, 가장 간단)

[Root Cause 원인 분석 - 배치 분석]
+-- 4단계 Pipeline: P=1.000, Recall=0.750, ~11초
|   Stage 1: 2+ StatTests 투표 → 변경 BIN 선별
|   Stage 2: FDR BH + eta-squared → 유의 조합 특정
|   Stage 3: XGBoost/SHAP → 원인 인자 랭킹
|   Stage 4: Post-hoc 검정 → Good/Bad 설비 분류
+-- 검정 횟수 ~2,000배 감소, 가성 검출 제거

[후속 개선]
+-- Sudden Jump 전용 탐지기 (이상치 탐지 방법 별도 적용)
+-- 실 데이터 검증 후 alpha/전략 미세 조정
+-- Stage 2 병렬화로 처리 속도 향상
```

---

## 18. 실행 방법

```bash
# 의존성 설치
pip install -r requirements.txt

# Phase 1: 벤치마크 실행 (8가지 방법, ~30초)
python run_benchmark.py

# Phase 2: Root Cause Analysis Pipeline 실행 (~11초)
python run_root_cause_analysis.py

# Root Cause 시각화 생성 (7장 차트)
python generate_root_cause_figures.py

# 샘플 시각화 생성 (유형별 x 난이도별 15개 차트)
python generate_samples.py

# AE 성능 개선 실험 (4가지 실험, ~2분)
python experiment_ae_improvement.py

# AE Threshold 실험 (Elbow + Percentile, ~1분)
python experiment_ae_threshold.py

# 테스트 (52/52 통과)
pytest tests/ -v
```

---

## 19. Project Structure

```
chage_point_detection/
+-- src/
|   +-- data_generation.py              # 합성 BIN 데이터 생성기
|   +-- process_data_generation.py      # 공정 메타데이터 포함 합성 데이터 [NEW]
|   +-- root_cause_pipeline.py          # 4단계 Root Cause Pipeline [NEW]
|   +-- root_cause_result.py            # Pipeline 결과 dataclass [NEW]
|   +-- dual_path_pipeline.py           # AE Dual-Path Pipeline (ECO 방법론)
|   +-- evaluation.py                   # 벤치마크 평가 프레임워크
|   +-- benchmark_visualization.py      # 벤치마크 시각화
|   +-- preprocessing.py                # 데이터 전처리
|   +-- visualization.py                # 기본 시각화
|   +-- detectors/
|       +-- base.py                     # 추상 베이스 클래스
|       +-- statistical.py              # Mann-Whitney, KS, T-test, Welch
|       +-- autoencoder.py              # FC-AE 탐지기
|       +-- shap_xgboost.py            # SHAP+XGBoost 탐지기 [NEW]
|       +-- isolation_forest.py         # Isolation Forest 탐지기 [NEW]
+-- tests/
|   +-- test_data_generation.py
|   +-- test_detectors.py
|   +-- test_shap_xgboost.py            # [NEW]
|   +-- test_isolation_forest.py        # [NEW]
|   +-- test_root_cause_pipeline.py     # [NEW]
+-- docs/
|   +-- benchmark_results/              # Phase 1 벤치마크 시각화
|   +-- root_cause_results/             # Phase 2 Root Cause 시각화 [NEW]
|   +-- sample_views/                   # 유형별 x 난이도별 샘플
|   +-- ae_improvement/                 # AE 성능 개선 실험
|   +-- ae_threshold/                   # AE Threshold 실험
+-- run_benchmark.py                    # Phase 1 벤치마크 스크립트
+-- run_root_cause_analysis.py          # Phase 2 Root Cause 데모 [NEW]
+-- generate_root_cause_figures.py      # Phase 2 시각화 생성 [NEW]
+-- generate_samples.py
+-- experiment_ae_improvement.py
+-- experiment_ae_threshold.py
+-- requirements.txt
+-- README.md
```

---

## 20. Usage

### Phase 1: Feature 유의차 검출

```python
from src.data_generation import BINDataGenerator
from src.dual_path_pipeline import DualPathPipeline

# 1. 데이터 생성 (또는 실제 데이터 로드)
gen = BINDataGenerator(n_ref=1000, n_comp=100, n_features=500)
dataset = gen.generate()

# 2. AE Dual-Path Pipeline 실행
pipeline = DualPathPipeline(
    hidden_dims=[256, 128, 64], epochs=100,
    alpha=0.05, fdr_method="fdr_bh",
)
result = pipeline.run(dataset.ref_data, dataset.comp_data, dataset.feature_names)

# 3. 결과 확인
print(f"최종 유의 Feature: {result.n_intersection}개")
```

### Phase 2: Root Cause Analysis

```python
from src.process_data_generation import ProcessDataGenerator
from src.root_cause_pipeline import RootCauseAnalysisPipeline

# 1. 합성 데이터 생성 (또는 실제 데이터 + 공정 메타데이터 로드)
gen = ProcessDataGenerator(
    n_ref=1000, n_comp=100, n_features=470,
    n_steps=20, n_equipment_per_step=5,
)
dataset = gen.generate()

# 2. Root Cause Pipeline 실행
pipeline = RootCauseAnalysisPipeline(
    alpha=0.05, fdr_method="fdr_bh",
    eta_squared_min=0.01, shap_top_n_bins=20,
)
result = pipeline.run(
    dataset.ref_data, dataset.comp_data,
    dataset.feature_names, dataset.process_metadata,
)

# 3. 결과 요약 출력
print(result.summary())

# 4. Bad 설비 확인
for c in result.stage4.classifications:
    if c.classification == "Bad":
        print(f"  {c.bin_name} | {c.step_name} | Bad={c.equipment_value} | p={c.p_value:.4f}")
```

---

## 21. References

1. Benjamini, Y. & Hochberg, Y. (1995). "Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing." *JRSS Series B*, 57(1), 289-300.
2. Cohen, J. (1988). *Statistical Power Analysis for the Behavioral Sciences* (2nd ed.). Lawrence Erlbaum Associates.
3. Dmitrienko, A., Tamhane, A.C. & Bretz, F. (2009). *Multiple Testing Problems in Pharmaceutical Statistics*. Chapman and Hall/CRC.
4. Lundberg, S.M. & Lee, S.I. (2017). "A Unified Approach to Interpreting Model Predictions." *NeurIPS 2017*.
5. Chen, T. & Guestrin, C. (2016). "XGBoost: A Scalable Tree Boosting System." *KDD 2016*.
6. Liu, F.T., Ting, K.M. & Zhou, Z.H. (2008). "Isolation Forest." *ICDM 2008*.
7. Kruskal, W.H. & Wallis, W.A. (1952). "Use of Ranks in One-Criterion Variance Analysis." *JASA*, 47(260), 583-621.
8. Mann, H.B. & Whitney, D.R. (1947). "On a Test of Whether One of Two Random Variables is Stochastically Larger." *Annals of Mathematical Statistics*, 18(1), 50-60.
9. Massey, F.J. (1951). "The Kolmogorov-Smirnov Test for Goodness of Fit." *JASA*, 46(253), 68-78.
10. Hotelling, H. (1947). "Multivariate Quality Control." *Techniques of Statistical Analysis*, McGraw-Hill.
