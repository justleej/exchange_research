"""의존성 없는 점검 테스트(pytest 없이 실행): python tests/run_tests.py

미래 정보 누수 점검(walk-forward, EWMA, 공표 지연), 예측구간 커버리지, 자료 무결성(환율, MMF, CMA 단위와 일치)을 확인한다.
자료 파일이 없으면 해당 테스트는 건너뛴다고 출력한다.
"""
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "data" / "process_scripts"))

import walkforward_daily as w  # noqa: E402
from run_time_ordered_checks import DATA, series  # noqa: E402


def test_walkforward_ignores_future_data():
    """T 이후 자료를 흔들어도 T까지의 원점 예측과 예측구간은 같아야 한다."""
    cut = pd.Timestamp("2018-06-29")
    base = w.build_daily_frame()
    fc0 = w.walk_forward(base)
    iv0 = w.intervals(base, fc0, w.regimes(base, fc0.index))

    fx = series("exchange_rate/USD_KRW_processed.csv", "USD_KRW")
    sp = series("policy_rate/spread_KOR_USA_processed.csv", "RATE_SPREAD_KOR_USA")
    m = pd.read_csv(DATA / "m2/KOR/MMF/MMF_daily_2006_2026.csv", skiprows=4, header=None, usecols=[0, 1],
                    names=["date", "mmf"], thousands=",")
    mmf = m.assign(date=pd.to_datetime(m.date, format="%Y/%m/%d")).set_index("date").mmf.sort_index() / 10
    rng = np.random.default_rng(0)

    def shake(s):
        s = s.copy()
        after = s.index > cut
        s[after] = s[after] * (1 + rng.normal(0, 0.1, after.sum()))
        return s

    pert = w.build_daily_frame(fx=shake(fx), spread=shake(sp), mmf=shake(mmf))
    fc1 = w.walk_forward(pert)
    iv1 = w.intervals(pert, fc1, w.regimes(pert, fc1.index))
    idx = fc0.index[fc0.index <= cut]
    for col in ("AR", "A", "B"):
        assert np.allclose(fc0.loc[idx, col], fc1.loc[idx, col]), f"{col} 예측이 미래 자료에 의존한다"
    for col in ("sigma", "conf_hw_80", "conf_hw_95", "confr_hw_80", "confr_hw_95", "const_hw_80"):
        a, b = iv0.loc[idx, col], iv1.loc[idx, col]
        assert np.allclose(a.fillna(-1), b.fillna(-1)), f"{col} 구간이 미래 자료에 의존한다"


def test_har_sigma_is_causal():
    """HAR 변동성: T 이후 수익률을 바꿔도 T까지의 값은 같아야 한다(학습에 실현된 목표만 쓴다)."""
    d = w.build_daily_frame()
    idx = d.index[(d.index >= "2012-01-02") & (d.index <= "2024-12-31")][:: 1]
    cut = pd.Timestamp("2018-06-29")
    d2 = d.copy()
    rng = np.random.default_rng(3)
    after = d2.index > cut
    d2.loc[after, "r1"] = d2.loc[after, "r1"] * (1 + rng.normal(0, 0.5, after.sum()))
    s0, s1 = w.har_sigma(d, idx), w.har_sigma(d2, idx)
    keep = idx[idx <= cut]
    assert np.allclose(s0.loc[keep].fillna(-1), s1.loc[keep].fillna(-1)), "HAR 변동성이 미래 수익률에 의존한다"


def test_garch_sigma_is_causal():
    """GARCH-t 변동성: T 이후 수익률을 바꿔도 T까지의 값은 같아야 한다(재추정은 원점까지의 수익률만 쓴다)."""
    d = w.build_daily_frame()
    idx = d.index[(d.index >= "2012-01-02") & (d.index <= "2018-12-31")]
    cut = pd.Timestamp("2016-06-30")
    d2 = d.copy()
    rng = np.random.default_rng(4)
    after = d2.index > cut
    d2.loc[after, "r1"] = d2.loc[after, "r1"] * (1 + rng.normal(0, 0.5, after.sum()))
    s0, s1 = w.garch_sigma(d, idx), w.garch_sigma(d2, idx)
    keep = idx[idx <= cut]
    assert np.allclose(s0.loc[keep], s1.loc[keep], rtol=1e-6), "GARCH 변동성이 미래 수익률에 의존한다"


def test_ewma_is_causal():
    r = pd.Series(np.random.default_rng(1).normal(0, 0.01, 400), index=pd.date_range("2020-01-01", periods=400))
    full, part = w.ewma_sigma(r), w.ewma_sigma(r.iloc[:300])
    assert np.allclose(full.iloc[:300], part), "EWMA가 미래 수익률을 쓴다"


def test_conformal_coverage_on_synthetic_iid():
    n = 3000
    rng = np.random.default_rng(2)
    idx = pd.date_range("2010-01-01", periods=n, freq="B")
    r1 = pd.Series(rng.normal(0, 0.007, n), index=idx)
    d = pd.DataFrame({"r1": r1})
    fc = pd.DataFrame({"y": rng.normal(0, 0.007 * np.sqrt(w.H), n)}, index=idx)
    iv = w.intervals(d, fc).dropna()
    for lev in w.LEVELS:
        cov = (iv.y.abs() <= iv[f"conf_hw_{int(lev * 100)}"]).mean()
        assert abs(cov - lev) < 0.03, f"conformal 커버리지 {cov:.3f} (목표 {lev})"


def test_monthly_brief_interval_is_causal():
    """21거래일 범위: 원점 t 이후의 y를 바꿔도 t의 반폭은 같아야 한다(h를 바꿔도 보정은 실현된 점수만)."""
    import monthly_brief as mb
    rng = np.random.default_rng(3)
    idx = pd.date_range("2010-01-01", periods=1500, freq="B")
    fx = pd.Series(1100 * np.exp(np.cumsum(rng.normal(0, 0.006, len(idx)))), index=idx)
    d0 = mb.daily_frame(fx)
    cut = d0.index[1200]
    fx1 = fx.copy()
    fx1[fx1.index > cut] *= 1.2
    a, b = mb.ranges(d0), mb.ranges(mb.daily_frame(fx1))
    i = d0.index[d0.index <= cut - pd.Timedelta(days=40)]  # 실현값(t+21)이 cut 이전인 원점까지
    for col in ("confr_hw_80", "confr_hw_95"):
        assert np.allclose(a.loc[i, col].fillna(-1), b.loc[i, col].fillna(-1)), f"{col}이 미래 자료에 의존한다"


def test_monthly_brief_ledger_scoring():
    """채점은 21거래일 뒤 값만 채우고 발행한 범위는 바꾸지 않는다. 아직 실현되지 않은 호는 비워 둔다."""
    import monthly_brief as mb
    idx = pd.date_range("2026-01-01", periods=40, freq="B")
    d = pd.DataFrame({"fx": np.arange(40, dtype=float) + 1300}, index=idx)
    led = pd.DataFrame([dict(asof=idx[0].date().isoformat(), lo80=1310.0, hi80=1330.0, lo95=1300.0, hi95=1340.0),
                        dict(asof=idx[30].date().isoformat(), lo80=0.0, hi80=1.0, lo95=0.0, hi95=1.0)])
    led[["realized_date", "realized", "in80", "in95"]] = [None, np.nan, None, None]
    led = led.astype({"realized": float, "in80": object, "in95": object})
    out = mb.score_ledger(led.copy(), d)
    assert out.loc[0, "realized"] == 1321.0 and out.loc[0, "in80"] and out.loc[0, "in95"]
    assert np.isnan(out.loc[1, "realized"]), "아직 21거래일이 지나지 않은 호를 채점했다"
    assert (out[["lo80", "hi80", "lo95", "hi95"]] == led[["lo80", "hi80", "lo95", "hi95"]]).all().all()
    # 기준일: 달 중간에 실행하면 직전 달의 마지막 거래일, 지정하면 그날 이전 마지막 거래일
    days = pd.bdate_range("2026-11-02", "2026-12-04")
    assert mb.month_end_asof(days) == pd.Timestamp("2026-11-30")
    assert mb.month_end_asof(days, "2026-11-29") == pd.Timestamp("2026-11-27")
    assert mb.month_end_asof(pd.bdate_range("2026-11-02", "2026-11-30")) == pd.Timestamp("2026-11-30")


def test_annual_plan_range_is_causal():
    """연간 계획 범위: 계획 시점 이후 환율을 바꿔도 그해 범위는 같아야 하고, 창 평균은 직접 계산과 같아야 한다."""
    import annual_plan_range as ap
    rng = np.random.default_rng(5)
    idx = pd.bdate_range("1995-01-02", "2012-12-31")
    fx = pd.Series(1000 * np.exp(np.cumsum(rng.normal(0, 0.006, len(idx)))), index=idx)
    t = fx.loc[:"2010-11-30"].index[-1]
    fx1 = fx.copy()
    fx1[fx1.index > t] *= 1.3
    a, b = ap.plan(fx, ap.window_targets(fx), 2011), ap.plan(fx1, ap.window_targets(fx1), 2011)
    assert a == b, "계획 시점 이후 자료가 범위에 섞였다"
    tg = ap.window_targets(fx)
    o = tg.index[100]
    win = fx[(fx.index >= o + ap.W0) & (fx.index < o + ap.W1)]
    assert np.isclose(tg.loc[o, "y"], np.log(win.mean() / fx.loc[o])), "창 평균 계산이 다르다"
    assert tg.end.max() <= fx.index[-1], "창이 끝나지 않은 원점이 들어갔다"


def test_interval_score_formula():
    assert np.isclose(w.interval_score(np.array([0.0]), np.array([0.01]), 0.8), 0.02)
    assert np.isclose(w.interval_score(np.array([0.03]), np.array([0.01]), 0.8), 0.02 + (2 / 0.2) * 0.02)


def test_asof_publication_lag():
    """월별 자료는 해당 월 말 다음 달 말부터 보여야 한다(당일 제외)."""
    import build_asof_m2 as b

    s = pd.DataFrame({"observation_date": ["2020-01-01"], "M2": [1.0]})
    tmp = ROOT / "analysis" / "results_walkforward" / "_asof_test.csv"
    tmp.parent.mkdir(exist_ok=True)
    s.to_csv(tmp, index=False)
    old = b.DATA
    try:
        b.DATA = tmp.parent
        v = b.asof_series(tmp.name, "M2", pd.to_datetime(["2020-02-28", "2020-02-29", "2020-03-02"]))
        assert v.isna().tolist() == [True, True, False], v.tolist()
    finally:
        b.DATA = old
        tmp.unlink(missing_ok=True)


def test_data_integrity():
    raw = DATA / "exchange_rate/주요국 통화의 대원화환율_24092601.csv"
    if not raw.exists():
        print("  (건너뜀: 원본 환율 파일 없음)")
    else:
        r = pd.read_csv(raw, encoding="utf-8-sig")
        row = r[r["계정항목"].str.contains("원/미국달러")].iloc[0].iloc[4:]
        row.index = pd.to_datetime(row.index, format="%Y/%m/%d")
        row = pd.to_numeric(row.astype(str).str.replace(",", ""), errors="coerce").dropna()
        proc = series("exchange_rate/USD_KRW_processed.csv", "USD_KRW")
        j = pd.concat([row, proc], axis=1, join="inner")
        assert len(j) == len(proc) and (j.iloc[:, 0] - j.iloc[:, 1]).abs().max() < 0.01, "가공 환율이 ECOS 원본과 다르다"
    old_mmf, new_mmf = DATA / "m2/KOR/MMF/MMF_daily.csv", DATA / "m2/KOR/MMF/MMF_daily_2006_2026.csv"
    if old_mmf.exists() and new_mmf.exists():
        o = pd.read_csv(old_mmf, skiprows=5, header=None, usecols=[0, 1], names=["d", "v"], thousands=",")
        o = o.assign(d=pd.to_datetime(o.d, errors="coerce")).dropna().set_index("d").v
        n = pd.read_csv(new_mmf, skiprows=4, header=None, usecols=[0, 1], names=["d", "v"], thousands=",")
        n = n.assign(d=pd.to_datetime(n.d, format="%Y/%m/%d")).set_index("d").v / 10
        j = pd.concat([o, n], axis=1, join="inner")
        assert len(j) > 3000 and (j.iloc[:, 0] - j.iloc[:, 1]).abs().max() <= 0.5, "MMF 새 자료와 기존 자료가 다르다"
    old_cma, new_cma = DATA / "m2/KOR/CMA/운용대상별 CMA잔고 추이.csv", DATA / "m2/KOR/CMA/CMA_balance_2006_2026.csv"
    if old_cma.exists() and new_cma.exists():
        o = pd.read_csv(old_cma, skiprows=2).rename(columns={"일자": "d", "합계": "v"})
        o = pd.to_numeric(o.assign(d=pd.to_datetime(o.d, format="%Y/%m/%d")).set_index("d").v.astype(str).str.replace(",", ""),
                          errors="coerce").dropna()
        n = pd.read_csv(new_cma, skiprows=3, header=None, thousands=",", na_values=["-"]).iloc[:, [0, 6]]
        n = n.assign(d=pd.to_datetime(n[0], format="%Y/%m/%d")).set_index("d")[6] / 10
        j = pd.concat([o, n], axis=1, join="inner")
        rel = ((j.iloc[:, 0] - j.iloc[:, 1]).abs() / j.iloc[:, 0]).max()  # 구성항목 반올림 합산 차이로 절대 일치는 아니다
        assert len(j) > 2000 and rel < 1e-4, f"CMA 새 자료와 기존 자료가 다르다(상대 오차 {rel:.2e})"


def test_oos_data_matches_existing_files():
    """새 무료 자료(ECOS 환율, 기준금리-DFF 금리차)가 기존 파일과 겹치는 날짜에서 같다. 없으면 건너뛴다."""
    fx_p, sp_p = DATA / "oos/usd_krw_ecos_2026.csv", DATA / "oos/spread_2025_2026.csv"
    if not (fx_p.exists() and sp_p.exists()):
        print("  (건너뜀: data/oos 없음, data/process_scripts/fetch_oos_2026.py로 받는다)")
        return
    for old, new, col in (("exchange_rate/USD_KRW_processed.csv", "oos/usd_krw_ecos_2026.csv", "USD_KRW"),
                          ("policy_rate/spread_KOR_USA_processed.csv", "oos/spread_2025_2026.csv", "RATE_SPREAD_KOR_USA")):
        j = pd.concat([series(old, col), series(new, col)], axis=1, join="inner").dropna()
        assert len(j) >= 10 and (j.iloc[:, 0] - j.iloc[:, 1]).abs().max() < 1e-6, f"{col}: 새 자료가 기존과 다르다"


def test_extended_data_keeps_old_forecasts():
    """새 자료를 이어 붙여도 기존 원점의 walk-forward 예측과 구간은 그대로여야 한다."""
    if not (DATA / "oos/usd_krw_ecos_2026.csv").exists():
        print("  (건너뜀: data/oos 없음)")
        return
    import run_hybrid_oos as ho

    base = w.build_daily_frame()
    fc0 = w.walk_forward(base)
    fx, sp = ho.extended_inputs()
    ext = w.build_daily_frame(fx=fx, spread=sp)
    fc1 = w.walk_forward(ext)
    assert len(fc1) > len(fc0)
    for col in ("AR", "A", "B"):
        assert np.allclose(fc0[col], fc1.loc[fc0.index, col]), f"{col}: 새 자료가 기존 예측을 바꿨다"
    iv0 = w.intervals(base, fc0, w.regimes(base, fc0.index))
    iv1 = w.intervals(ext, fc1, w.regimes(ext, fc1.index))
    for col in ("sigma", "confr_hw_95"):
        assert np.allclose(iv0[col].fillna(-1), iv1.loc[iv0.index, col].fillna(-1)), f"{col}: 새 자료가 기존 구간을 바꿨다"


def test_hedge_rule_is_causal_and_bounded():
    """위험 목표 헤지 비율은 0~1이고, 미래 반폭을 바꿔도 이전 값은 같다. 전부 헤지하면 손익은 캐리뿐이다."""
    import run_hedge_simulation as hs

    rng = np.random.default_rng(6)
    hw = pd.Series(0.01 * np.exp(rng.normal(0, 0.4, 800)), index=pd.date_range("2015-01-01", periods=800, freq="B"))
    h = hs.risk_target_h(hw)
    assert h.dropna().between(0, 1).all()
    hw2 = hw.copy()
    hw2.iloc[500:] *= 3
    assert np.allclose(h.iloc[:500].fillna(-1), hs.risk_target_h(hw2).iloc[:500].fillna(-1)), "헤지 비율이 미래 반폭에 의존한다"
    y = pd.Series(rng.normal(0, 0.01, 50))
    full = pd.Series(1.0, index=y.index)
    p = hs.weekly_pnl(y, full, 0.001, 1, 0.0)
    assert np.allclose(p, 0.001) and np.allclose(hs.weekly_pnl(y, full, 0.001, -1, 0.0), -0.001)
    assert np.isclose(hs.weekly_pnl(y, pd.Series(0.0, index=y.index), 0.0, 1, 1e-4).sum(), y.sum())


def slow_hybrid_walkforward_ignores_future_data():
    """Hybrid walk-forward(--slow): 앞쪽 2블록에서 원점 T 이후 자료를 흔들어도 T까지의 예측이 같아야 한다(약 3~5분)."""
    import run_hybrid_walkforward as h

    d0 = w.build_daily_frame()
    fc = w.walk_forward(d0)
    d = h.add_daily_features(d0)
    origins = np.array([d.index.get_loc(t) for t in fc.index if t in d.index])
    nb = 2
    cut_pos = origins[nb * h.REFIT - 1]
    cut = d.index[cut_pos]
    p0 = h.hybrid_predictions(d, origins, max_blocks=nb)
    d2 = d.copy()
    rng = np.random.default_rng(5)
    after = d2.index > cut
    for col in ("r1", "ds1", "dm1", "y"):
        d2.loc[after, col] = d2.loc[after, col] * (1 + rng.normal(0, 0.5, after.sum()))
    p1 = h.hybrid_predictions(d2, origins, max_blocks=nb)
    idx = p0.index[p0.index <= cut]
    for col in p0.columns:
        assert np.allclose(p0.loc[idx, col], p1.loc[idx, col], rtol=1e-4, atol=1e-6), f"{col} 예측이 미래 자료에 의존한다"


def test_regime_labels_are_causal():
    """R0~R3 레짐 라벨은 원점 이후 수익률을 바꿔도 이전 값이 같다(HMM은 구성상 필터링 확률이라 느려서 제외)."""
    import run_regime_definition as rd

    rng = np.random.default_rng(7)
    idx = pd.date_range("2010-01-01", periods=1200, freq="B")
    r1 = pd.Series(rng.normal(0, 0.005, 1200), index=idx)
    d = pd.DataFrame({"r1": r1, "vol20": r1.rolling(20).std()})
    d2 = d.copy()
    d2.iloc[800:, 0] *= 5
    d2["vol20"] = d2.r1.rolling(20).std()
    for f in (rd.r0, rd.r1, rd.r2, rd.r3):
        a, b = f(d).iloc[:800], f(d2).iloc[:800]
        assert (a.fillna("-") == b.fillna("-")).all(), f"{f.__name__} 라벨이 미래 값에 의존한다"


def test_har_extra_is_causal():
    """추가 변수를 넣은 HAR sigma도 원점 이후 값(수익률, 추가 변수)을 바꿔도 이전 원점 값이 같다."""
    import walkforward_daily as w

    rng = np.random.default_rng(8)
    idx = pd.date_range("2010-01-01", periods=900, freq="B")
    d = pd.DataFrame({"r1": rng.normal(0, 0.005, 900)}, index=idx)
    x = pd.DataFrame({"x_m": rng.normal(0, 0.01, 900)}, index=idx)
    origins = idx[300:880]
    a = w.har_sigma(d, origins, extra=x)
    d2, x2 = d.copy(), x.copy()
    d2.iloc[700:, 0] *= 4
    x2.iloc[700:, 0] += 1
    b = w.har_sigma(d2, origins, extra=x2)
    keep = origins < idx[700 - w.H]
    assert np.allclose(a[keep].fillna(-1), b[keep].fillna(-1)), "HAR+추가 변수가 미래 값에 의존한다"
    assert np.allclose(w.har_sigma(d, origins).fillna(-1), w.har_sigma(d, origins, extra=None).fillna(-1))


def main():
    slow ="--slow" in sys.argv  # 오래 걸리는 점검은 --slow일 때만
    tests = [(k, v) for k, v in globals().items() if callable(v) and (k.startswith("test_") or (slow and k.startswith("slow_")))]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"통과  {name}")
        except Exception:  # noqa: BLE001
            failed += 1
            print(f"실패  {name}")
            traceback.print_exc()
    print(f"{len(tests) - failed}/{len(tests)} 통과")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
