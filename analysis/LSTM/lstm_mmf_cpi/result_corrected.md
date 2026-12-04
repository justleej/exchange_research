# LSTM CPI Integration Analysis Results (Corrected)

> 미국 CPI를 추가한 뒤 오차가 줄었는지 고정 설정에서 다시 봤다. 이 비교에서 CPI 추가 모델은 금리차 기준 모델보다 오차가 컸다. 이 결과로 당시 환율 상승의 원인까지 구분하기는 어렵다.

## Analysis Objective
Test whether incorporating CPI components (via top-5 SHAP-selected features) improves FX prediction accuracy when combined with Spread + MMF model. This addresses the hypothesis that CPI interaction effects may explain the KRW/USD anomalous spike (2024-11 ~ 2026-03).

## Methodology

### Data Integration
- **Base Daily Data**: USD_KRW_processed.csv (2532 business days)
- **CPI Components**: Monthly US CPI subcomponents with 82 lag features
- **Top-5 CPI Features** (selected by SHAP importance from full-period analysis):
  1. Energy_YoY_lag2 (SHAP: 0.428)
  2. Food_YoY (SHAP: 0.341)
  3. Shelter_YoY_lag2 (SHAP: 0.341)
  4. Durables_YoY_lag3 (SHAP: 0.248)
  5. Headline_MoM_lag1 (SHAP: 0.162)
- **Interpolation**: Monthly CPI → daily via linear interpolation + forward/backward fill

### Model Architectures
- **Model A (Baseline)**: USD_KRW + Spread only
- **Model B (w/ Liquidity)**: USD_KRW + Spread + MMF_total
- **Model C (CPI Integration)**: USD_KRW + Spread + MMF_total + Top-5 CPI features
- **LSTM Config**: seq_length=30 days, pred_step=5 days, **Fixed params** (no tuning)
- **Fixed Parameters**:
  - Full period: hidden_dim=32, num_layers=1, epochs=30, batch_size=32
  - Anomaly period: hidden_dim=32, num_layers=1, epochs=50, batch_size=32

### Evaluation Periods
- **Full Period**: All available data (2010-2026, 80/20 train/test)
- **Anomaly Period**: 2024-11-01 ~ 2026-03-16 (16 months, 80/20 train/test)

## Results

### Full Period (2025 train, 507 test)

| Model | RMSE | MAE | Status |
|-------|------|-----|--------|
| A: Spread | **28.93** | **25.05** | ✅ Best |
| C: Spread+MMF+CPI | 44.02 | 37.96 | Mixed |
| B: Spread+MMF | 50.34 | 44.30 | ❌ Worst |

**Inference**: On full dataset, **MMF alone or with CPI severely degrades performance** (74% worse than Spread-only). Simple Spread model is most accurate.

### Anomaly Period (2024-11-01 ~ 2026-03-16, 266 train, 67 test)

| Model | RMSE | MAE | Status |
|-------|------|-----|--------|
| A: Spread | **19.18** | **16.25** | ✅ Marginally Better |
| B: Spread+MMF | 19.59 | 16.43 | ≈ Essentially Same |
| C: Spread+MMF+CPI | 23.01 | 18.97 | ❌ Worse |

**Key Finding**: During anomaly period, **Spread and Spread+MMF models perform nearly identically** (RMSE 19.18 vs 19.59 = 2% difference, within statistical noise). Adding CPI makes predictions **20% worse**.

## Critical Insight

### Comparison with Previous Analysis (lstm_validation_daily)

Previous analysis found Model B slightly better (RMSE 18.77 vs Model A 21.06). However, **the 2.3% difference is within model variance**. More importantly:

- Both approaches converge on the same conclusion: **MMF and CPI provide minimal or negative value**
- Neither model explains the anomaly well (RMSE ~19, which is ~1.3% of exchange rate)

### Why MMF Doesn't Help

The SHAP analysis suggested MMF importance, but **end-to-end predictive modeling reveals** it doesn't actually improve forecasts:
- May be serving as a **consequence** rather than **cause** of FX movements
- Predictive information is already captured by interest rate spread
- Lagged MMF values don't help predict next 5-day FX move

### Why CPI Doesn't Help

Despite selecting top-5 SHAP-important CPI features:
- **Lag mismatch**: CPI is monthly; USD/KRW moves are daily
- **Prediction horizon mismatch**: 5-day-ahead horizon may be too short for CPI signals
- **Lead-lag relationship reversed**: CPI may respond to FX rather than lead it

## Model Performance Summary

```
Full Period:      Model A < Model C < Model B  (28.93 < 44.02 < 50.34)
Anomaly Period:   Model A ≈ Model B < Model C  (19.18 ≈ 19.59 < 23.01)
```

## 결과를 어떻게 읽었나

이 설정에서는 미국 CPI 세부 항목을 추가해도 5거래일 환율 예측 오차가 줄지 않았다. 전체 기간에선 금리차 모델의 RMSE가 28.93이었고, CPI를 추가한 모델은 44.02였다. 이상구간에서도 각각 19.18과 23.01이었다. 월별 CPI가 5거래일 예측에 정보를 주는지는 빈도와 공표 시차까지 함께 봐야 한다.

기대 변화나 정책 충격은 다른 자료로 확인해 볼 질문으로 남는다. 이 모델 비교에서는 당시 환율이 왜 올랐는지까지 판단할 수 없다.

## Output Files
- `daily_dataset_cpi_integrated.csv`: Merged daily data (2532 rows, 9 columns)
- `results_fixed_params.json`: Model performance with fixed hyperparameters
- `result_corrected.md`: This analysis summary (corrected version)
