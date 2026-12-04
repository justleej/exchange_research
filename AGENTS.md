# Repository Guidelines

## 저장소에서 자료 찾기

`data/`에는 거시·환율 원본과 가공 자료를, `data/process_scripts/`에는 수집·정제 코드를 둔다. `analysis/`에는 장기 관계, 이상구간, SHAP, M2 구성, LSTM·Hybrid, 환율 파급효과(`fx_impact/`) 분석이 있다. `reports/`에는 보고서와 발표 자료를 두고, 재현 흐름과 패키지는 각각 `README.md`와 `requirements.txt`에서 확인한다.

## 실행 방법
가상환경을 만들고 의존성을 설치한다.
```bash
pip install -r requirements.txt
```
저장소 루트에서 데이터를 전처리한다.
```bash
python data/process_scripts/process_all_indicators.py
python data/process_scripts/rebuild_daily_pipeline.py
```
필요한 분석을 실행한다.
```bash
python analysis/baseline/analyze_factors.py
python analysis/anomaly/detect_anomaly_period.py
python analysis/LSTM/lstm_m2_demand_deposit/train_eval_extended.py
python analysis/fx_impact/predict_varx.py
```
Typst 원고를 수정했으면 PDF도 다시 만든다.
```bash
typst compile reports/report_mid.typ
```

## Coding Style & Naming Conventions
This repository is Python-first. Use 4-space indentation, `snake_case` for functions/files, and clear column names that match dataset semantics. Prefer `pathlib.Path` and relative path derivation from `__file__` for new code; several legacy scripts still hardcode `/Applications/dollar_price`, and new changes should avoid expanding that pattern. Keep generated artifacts inside the relevant `analysis/*/`, `data/`, or `reports/` subdirectory.

## Testing Guidelines
There is no formal `pytest` suite or coverage gate. Validation is script-driven: rerun the pipeline or model you changed and inspect regenerated CSV, JSON, PNG, or PDF outputs. Files named `test_*.py` under `data/process_scripts/` are manual API/data probes, not CI-ready unit tests. For data changes, verify the affected processed dataset; for modeling changes, check `results.json`, `predictions.csv`, and evaluation plots.

## Commit & Pull Request Guidelines
Recent history uses short, scope-aware subjects such as `fx_impact analysis`, `causality analysis`, and `chore: reorganizing files and data`. Follow that pattern with concise imperative summaries, preferably `<scope>: <change>`. In PRs, state which pipeline or analysis stage changed, whether outputs were regenerated, and include updated plots or report screenshots when visual results moved. Never commit secrets from `.env`; ECOS API usage should stay local.
