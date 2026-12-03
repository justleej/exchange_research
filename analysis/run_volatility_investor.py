"""MMF와 변동성(H11), 투자자 유형별 MMF(H12) 점검. 계획과 판정 기준: docs/analysis_plan_volatility_investor.md.
H11: HAR vs HAR+MMF(|dm5|, dm5)의 5일 실현분산 QLIKE와 conformal 95% 구간 점수. 대조로 금리차, 가짜 MMF(2,520일 순환 이동).
H12: 평균 예측 A vs A+법인/개인 MMF(MSE, DM), 변동성 HAR vs HAR+법인/개인(QLIKE).
입력: 확장 자료(run_hybrid_oos.extended_inputs), 일별 MMF 개인/법인 열. 결과: results_walkforward/volatility_investor.csv
"""
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

import run_hybrid_oos as ho
import walkforward_daily as w
from dm_test import dm
from run_direction_signal_checks import hit_tests
from run_regime_definition import block_boot_diff
from run_time_ordered_checks import DATA

OUT = DATA.parent / "analysis" / "results_walkforward"
OOS_START = pd.Timestamp("2026-03-16")
LEV = 0.95


def investor_mmf(d):
    """개인/법인 MMF를 build_daily_frame의 MMF와 같은 방식(직전 관측, 당일 제외)으로 붙이고 5일 로그 변화를 만든다."""
    m = pd.read_csv(DATA / "m2/KOR/MMF/MMF_daily_2006_2026.csv", skiprows=4, header=None, usecols=[0, 2, 3],
                    names=["date", "ind", "corp"], thousands=",")
    m = m.assign(date=pd.to_datetime(m.date, format="%Y/%m/%d")).set_index("date").sort_index()
    for c in ("ind", "corp"):
        s = pd.merge_asof(d[[]], m[[c]], left_index=True, right_index=True, allow_exact_matches=False,
                          tolerance=pd.Timedelta("45D"))[c]
        d[f"dm5_{c}"] = np.log(s).diff(5)
    return d


def qlike(rv, s2):
    x = rv / s2
    return x - np.log(x) - 1


def dm_one_sided(l1, l2):
    """손실 l1이 l2보다 작은가(단측). dm()은 e1^2 - e2^2를 쓰므로 sqrt(손실)을 넣는다(손실은 0 이상)."""
    diff, stat, p2 = dm(np.sqrt(l1), np.sqrt(l2))
    return diff, stat, p2 / 2 if stat < 0 else 1 - p2 / 2


def main():
    fx, sp = ho.extended_inputs()
    d = investor_mmf(w.build_daily_frame(fx=fx, spread=sp))
    assert d[["dm5_ind", "dm5_corp"]].iloc[5:].notna().all().all(), "개인/법인 MMF에 빈 날이 있다"
    d = d.iloc[5:]
    w.FEATURES["B_법인"] = w.FEATURES["A"] + ["dm5_corp"]
    w.FEATURES["B_개인"] = w.FEATURES["A"] + ["dm5_ind"]
    fc = w.walk_forward(d)
    rv5 = (d.r1 ** 2)[::-1].rolling(w.H).sum()[::-1].shift(-1).reindex(fc.index)

    fake = np.roll(d.dm5.to_numpy(), 2520)  # 10년 순환 이동: 원점의 정보가 없어야 하는 대조 변수
    feats = {"HAR": None,
             "HAR+MMF": pd.DataFrame({"x_abs_dm5": d.dm5.abs(), "x_dm5": d.dm5}),
             "HAR+금리차(대조)": pd.DataFrame({"x_abs_ds5": d.ds5.abs()}),
             "HAR+가짜 MMF(대조)": pd.DataFrame({"x_abs_fake": np.abs(fake), "x_fake": fake}, index=d.index),
             "HAR+법인": pd.DataFrame({"x_abs_corp": d.dm5_corp.abs(), "x_corp": d.dm5_corp}),
             "HAR+개인": pd.DataFrame({"x_abs_ind": d.dm5_ind.abs(), "x_ind": d.dm5_ind})}
    sig = pd.DataFrame({k: w.har_sigma(d, fc.index, extra=v) for k, v in feats.items()})
    ok = sig.notna().all(axis=1) & (rv5 > 0) & fc[list(w.FEATURES)].notna().all(axis=1)
    fc, sig, rv5 = fc[ok], sig[ok], rv5[ok]
    pre = fc.index < OOS_START
    L = {k: qlike(rv5.to_numpy(), sig[k].to_numpy() ** 2) for k in sig}
    rows = []

    def add(test, **kw):
        rows.append(dict(test=test, **kw))

    # H11a, 대조, H12b: QLIKE
    for k in ["HAR+MMF", "HAR+금리차(대조)", "HAR+가짜 MMF(대조)", "HAR+법인", "HAR+개인"]:
        diff, stat, p1 = dm_one_sided(L[k][pre], L["HAR"][pre])
        add(f"QLIKE {k} vs HAR", n=int(pre.sum()), model=L[k][pre].mean(), ref=L["HAR"][pre].mean(), diff=diff, stat=stat, p_one=p1,
            new_diff=L[k][~pre].mean() - L["HAR"][~pre].mean(), new_n=int((~pre).sum()))
    h12b = multipletests([r["p_one"] for r in rows[-2:]], method="holm")[1]
    for r, a in zip(rows[-2:], h12b):
        r["p_holm"] = a

    # H11b: conformal 95% 구간
    iv = {k: w.intervals(d, fc, sigma=sig[k])[f"conf_hw_{int(LEV * 100)}"] for k in ["HAR", "HAR+MMF"]}
    m = iv["HAR"].notna() & iv["HAR+MMF"].notna()
    y = fc.y[m].to_numpy()
    pm = pre[m.to_numpy()]
    sc = {k: w.interval_score(y, iv[k][m].to_numpy(), LEV) for k in iv}
    dist = block_boot_diff(sc["HAR+MMF"][pm], sc["HAR"][pm])
    lo, hi = np.percentile(dist, [2.5, 97.5])
    cov = (np.abs(y) <= iv["HAR+MMF"][m].to_numpy())[pm].mean()
    add("구간 95% HAR+MMF vs HAR (Winkler)", n=int(pm.sum()), model=sc["HAR+MMF"][pm].mean(), ref=sc["HAR"][pm].mean(),
        diff=sc["HAR+MMF"][pm].mean() - sc["HAR"][pm].mean(), ci_lo=lo, ci_hi=hi, cov=cov,
        cov_ref=(np.abs(y) <= iv["HAR"][m].to_numpy())[pm].mean(),
        new_diff=sc["HAR+MMF"][~pm].mean() - sc["HAR"][~pm].mean(), new_n=int((~pm).sum()))
    h11a = rows[0]["p_one"] < 0.05
    h11b = hi < 0 and 0.93 <= cov <= 0.97
    rows[0]["adopt"], rows[-1]["adopt"] = h11a, h11b

    # H12a: 평균 예측 MSE
    eA = (fc.y - fc["A"]).to_numpy()
    start = len(rows)
    for k in ["B_법인", "B_개인", "B"]:
        e = (fc.y - fc[k]).to_numpy()
        diff, stat, p2 = dm(e[pre], eA[pre])
        add(f"MSE {k} vs A", n=int(pre.sum()), model=np.mean(e[pre] ** 2), ref=np.mean(eA[pre] ** 2), diff=diff, stat=stat,
            p_one=p2 / 2 if stat < 0 else 1 - p2 / 2, new_diff=np.mean(e[~pre] ** 2) - np.mean(eA[~pre] ** 2), new_n=int((~pre).sum()))
    h12a = multipletests([rows[start]["p_one"], rows[start + 1]["p_one"]], method="holm")[1]
    for r, a in zip(rows[start:start + 2], h12a):
        r["p_holm"], r["adopt"] = a, a < 0.05
    for r in rows:
        if r["test"] in ("QLIKE HAR+법인 vs HAR", "QLIKE HAR+개인 vs HAR"):
            r["adopt"] = r["p_holm"] < 0.05

    # 보조: 방향 적중률(블록 부트스트랩 구간)
    aux = []
    for k in ["A", "B", "B_법인", "B_개인"]:
        hit_tests(((fc[k] > 0) == (fc.y > 0))[pre], f"방향 {k}", aux)
    for r in aux:
        add(r["test"], n=r["n"], model=r["hit"], ci_lo=r["ci_lo"], ci_hi=r["ci_hi"], p_one=r["p_block_boot"],
            note="보조(판정 아님), p는 블록 부트스트랩")

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "volatility_investor.csv", index=False, float_format="%.4g")
    pd.set_option("display.width", 250)
    print(res.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
