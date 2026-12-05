"""다음 해 계획 환율: 한 숫자 계획과 범위 계획을 2001~2025년으로 비교하고, 2027년 기준·보수·위기 환율을 공개한다.

판정 기준은 결과를 보기 전에 docs/analysis_plan_annual_range.md에 적었다.
- 대상: 다음 해 1~12월 매매기준율 일별 값의 연평균. 계획 시점은 전년 11월 마지막 거래일.
- 범위: 계획 시점까지 창이 끝난 과거 원점의 |log(t+32일~t+397일 평균) - log(t 환율)| 분위수(80%, 95%). 중심은 지금 환율.
- 기록: reports/annual_range/ledger.csv. 공개한 범위는 고치지 않고 실현 연평균만 나중에 채운다.
실행: python analysis/annual_plan_range.py
"""
import numpy as np
import pandas as pd
from scipy.stats import binom

import run_hybrid_oos as ho
from run_time_ordered_checks import DATA

OUT = DATA.parent / "reports" / "annual_range"
LEDGER = OUT / "ledger.csv"
EXPOSURE_USD = 100_000_000
LEVELS = (80, 95)
W0, W1 = pd.Timedelta(days=32), pd.Timedelta(days=397)  # 11월 30일 원점이면 다음 해 1월 1일 ~ 12월 31일


def window_targets(fx):
    """원점마다 (창이 끝나는 날, 창 평균 대비 로그 변화). 창이 아직 끝나지 않은 원점은 뺀다."""
    cs = np.concatenate([[0.0], fx.cumsum().to_numpy()])
    idx = fx.index
    a = idx.searchsorted(idx + W0)
    b = idx.searchsorted(idx + W1)
    done = (idx + W1) <= idx[-1]
    y = np.log((cs[b] - cs[a]) / np.maximum(b - a, 1)) - np.log(fx.to_numpy())
    return pd.DataFrame({"end": idx + W1, "y": y}, index=idx)[done]


def plan(fx, tg, year):
    """year년 계획: 전년 11월 마지막 거래일 기준, 그때까지 창이 끝난 원점만 쓴다."""
    t = fx.loc[: f"{year - 1}-11-30"].index[-1]
    past = tg[tg.end <= t]
    assert len(past) and past.end.max() <= t, "계획 시점 이후 자료가 섞였다"
    spot = fx.loc[t]
    row = dict(plan_year=year, asof=t.date().isoformat(), spot=spot, n_origins=len(past))
    for lev in LEVELS:
        q = np.quantile(past.y.abs(), lev / 100)
        row[f"lo{lev}"], row[f"hi{lev}"] = round(spot * np.exp(-q), 1), round(spot * np.exp(q), 1)
    return row


def main():
    fx, _ = ho.extended_inputs()
    fx = fx[fx.index.dayofweek < 5].dropna()
    tg = window_targets(fx)
    avg = fx.groupby(fx.index.year).mean()

    bt = pd.DataFrame([plan(fx, tg, y) for y in range(2001, 2026)])
    bt["realized"] = bt.plan_year.map(avg).round(1)
    bt["miss_pct"] = (bt.realized / bt.spot - 1) * 100
    bt["miss_krw"] = (bt.realized - bt.spot) * EXPOSURE_USD
    for lev in LEVELS:
        bt[f"in{lev}"] = bt.realized.between(bt[f"lo{lev}"], bt[f"hi{lev}"])
    bt["below_cons"] = bt.realized < bt.lo80  # 달러 수취 회사: 보수 환율보다 낮으면 예산 미달
    bt["above_cons"] = bt.realized > bt.hi80  # 달러 지급 회사
    bt["buffer_pct"] = (1 - bt.lo80 / bt.spot) * 100
    OUT.mkdir(parents=True, exist_ok=True)
    bt.to_csv(OUT / "backtest_2001_2025.csv", index=False, float_format="%.4g")

    n = len(bt)
    big = (bt.miss_pct.abs() >= 5).sum()
    hits = {lev: int(bt[f"in{lev}"].sum()) for lev in LEVELS}
    below, above = int(bt.below_cons.sum()), int(bt.above_cons.sum())
    verdict = {  # 판정 기준(docs/analysis_plan_annual_range.md)
        "big": big >= 9, 80: hits[80] >= 17, 95: hits[95] >= 22, "below": below <= 5,
    }

    new = plan(fx, tg, 2027)
    cols = ["plan_year", "asof", "spot", "lo80", "hi80", "lo95", "hi95", "realized", "in80", "in95", "below_lo80"]
    led = pd.read_csv(LEDGER) if LEDGER.exists() else pd.DataFrame(columns=cols)
    for k, r in led[led.realized.isna()].iterrows():  # 연평균이 끝난 해만 채점, 범위 열은 건드리지 않는다
        if fx.index[-1].year > r.plan_year:
            v = round(avg[r.plan_year], 1)
            led.loc[k, ["realized", "in80", "in95", "below_lo80"]] = [
                v, r.lo80 <= v <= r.hi80, r.lo95 <= v <= r.hi95, v < r.lo80]
    if new["plan_year"] not in set(led.plan_year):
        led = pd.concat([led, pd.DataFrame([{c: new.get(c) for c in cols}])], ignore_index=True)
    led[cols].to_csv(LEDGER, index=False)

    def krw(v):
        return f"{v / 1e8:+,.0f}억 원"

    def ok(b):
        return "통과" if b else "미달"
    s = new["spot"]
    lines = [
        "# 2027년 계획 환율 범위",
        "",
        f"2026년 11월 30일 원/달러 환율 {s:,.1f}원을 기준으로 2027년 연평균 환율의 범위를 미리 공개한다. "
        "판정 기준은 결과를 보기 전에 [분석 계획](../../docs/analysis_plan_annual_range.md)에 적었다. "
        "1억 달러를 1년 동안 받는(또는 내는) 가상의 회사를 예로 든다.",
        "",
        "## 2027년 기준·보수·위기 환율",
        "",
        "| 구분 | 달러를 받는 회사 | 달러를 내는 회사 | 기준 대비 원화 차이 (1억 달러) |",
        "| --- | ---: | ---: | --- |",
        f"| 기준 환율 (지금 환율) | {s:,.1f}원 | {s:,.1f}원 | 0 |",
        f"| 보수 환율 (80% 범위 경계) | {new['lo80']:,.1f}원 | {new['hi80']:,.1f}원 | "
        f"{krw((new['lo80'] - s) * EXPOSURE_USD)} / {krw((new['hi80'] - s) * EXPOSURE_USD)} |",
        f"| 위기 환율 (95% 범위 경계) | {new['lo95']:,.1f}원 | {new['hi95']:,.1f}원 | "
        f"{krw((new['lo95'] - s) * EXPOSURE_USD)} / {krw((new['hi95'] - s) * EXPOSURE_USD)} |",
        "",
        f"달러를 받는 회사가 기준 환율 대신 보수 환율 {new['lo80']:,.1f}원으로 예산을 잡으면, 1억 달러당 "
        f"{abs(new['lo80'] - s) * EXPOSURE_USD / 1e8:,.0f}억 원의 여유분을 미리 두는 셈이다. "
        f"범위는 1995년 이후 {new['n_origins']:,}개 원점의 1년 변동에서 구했다.",
        "",
        "## 한 숫자로 계획했다면 얼마나 빗나갔나 (2001~2025년)",
        "",
        f"매년 11월 말 환율을 다음 해 계획 환율로 썼다면, 다음 해 연평균과의 차이는 평균 {bt.miss_pct.abs().mean():.1f}%였다. "
        f"1억 달러로 치면 평균 {bt.miss_krw.abs().mean() / 1e8:,.0f}억 원이다. "
        f"{n}년 중 {big}년은 5% 이상, {(bt.miss_pct.abs() >= 10).sum()}년은 10% 이상 빗나갔다. "
        f"가장 크게 빗나간 해는 {int(bt.loc[bt.miss_pct.abs().idxmax(), 'plan_year'])}년({bt.miss_pct.abs().max():.1f}%)이다.",
        "",
        "| 판정 항목 | 기준 | 결과 | 판정 |",
        "| --- | --- | --- | --- |",
        f"| 한 숫자 계획이 5% 이상 빗나간 해 | 9년 이상 | {big}년 / {n}년 | {'받아들임' if verdict['big'] else '받아들이지 않음'} |",
        f"| 80% 범위 안에 든 해 | 17년 이상 | {hits[80]}년 | {ok(verdict[80])} |",
        f"| 95% 범위 안에 든 해 | 22년 이상 | {hits[95]}년 | {ok(verdict[95])} |",
        f"| 연평균이 보수 환율(아래쪽)보다 낮았던 해 | 5년 이하 | {below}년 | {ok(verdict['below'])} |",
        "",
        f"달러를 내는 회사 쪽(위쪽 보수 환율)을 넘은 해는 {above}년이다. "
        f"보수 환율은 기준 환율보다 평균 {bt.buffer_pct.mean():.1f}% 낮았다(예산 여유분).",
        "",
    ]
    if not verdict["big"]:
        lines += [f"5% 이상 빗나간 해는 {big}년으로 미리 정한 9년에 못 미친다. 그래서 '한 숫자 계획은 매년 크게 빗나간다'고 쓰지 않는다. "
                  "대부분의 해는 차이가 작고, 몇 해에 큰 차이가 몰린다. 계획에서 대비해야 하는 것은 그 몇 해다.", ""]
    if hits[95] == n:
        lo95_gap = ((1 - bt.lo95 / bt.spot) * 100).mean()
        lines += [f"95% 범위는 {n}년을 모두 포함했다. 그만큼 넓어서 아래쪽 위기 환율은 기준보다 평균 {lo95_gap:.1f}% 낮았다. "
                  "위기 환율은 예산 숫자보다는 '이 선을 넘으면 계획을 다시 본다'는 점검선으로 쓰는 편이 맞다.", ""]
    miss_years = bt[~bt.in95 | ~bt.in80]
    if len(miss_years):
        lines += ["범위를 벗어난 해: " + ", ".join(
            f"{int(r.plan_year)}년({'95%도 벗어남' if not r.in95 else '80%만 벗어남'}, 차이 {r.miss_pct:+.1f}%)"
            for r in miss_years.itertuples()) + ".", ""]
    if not all(verdict[k] for k in (80, 95, "below")):
        lines += ["미리 정한 기준을 넘지 못한 항목이 있다. 계획대로 방법은 고치지 않고 2027년 범위를 같은 방법으로 냈다. "
                  "범위의 경계를 손실 한도로 그대로 쓰기보다 여유를 더 두는 편이 안전하다.", ""]
    lines += [
        "![한 숫자 계획과 범위 (2001~2025년)](plan_vs_range.png)",
        "",
        "## 읽을 때 주의할 점",
        "",
        "- 채점한 해는 25년뿐이고 서로 겹치지 않는다. 몇 번 맞았는지는 우연에 크게 흔들린다.",
        "- 범위는 과거 1년 변동의 크기만 쓴다. 방향은 예측하지 않는다. 1997년 같은 위기는 범위를 만든 과거 자료에 들어 있지만, 그보다 큰 충격은 위기 환율도 넘을 수 있다.",
        "- 환율은 한국은행 매매기준율이다. 투자나 헤지 권유가 아니다.",
        "",
        "2027년 범위와 채점 결과는 `reports/annual_range/ledger.csv`에 남고, 2028년 1월에 채점한다. "
        "다시 만들려면 `python analysis/annual_plan_range.py`.",
    ]
    (OUT / "plan_2027.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    plot(bt)
    print(f"2027: spot {s} / 80% {new['lo80']}~{new['hi80']} / 95% {new['lo95']}~{new['hi95']}")
    print(f"backtest n={n}: |miss|>=5% {big}, in80 {hits[80]}, in95 {hits[95]}, below lo80 {below}, above hi80 {above}")
    print("binom p (too narrow):", {lev: round(binom.cdf(hits[lev], n, lev / 100), 3) for lev in LEVELS})


def plot(bt):
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = bt.plan_year
    ax.fill_between(x, bt.lo95, bt.hi95, step="mid", color="#c6dbef", label="95% 범위")
    ax.fill_between(x, bt.lo80, bt.hi80, step="mid", color="#6baed6", label="80% 범위")
    ax.plot(x, bt.spot, "k_", ms=14, mew=2, label="한 숫자 계획 (전년 11월 말 환율)")
    ax.plot(x, bt.realized, "o", color="#d62728", label="실제 연평균")
    ax.set_ylabel("원/달러")
    ax.set_title("계획 환율과 실제 연평균 (2001~2025년)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=4, fontsize=9, frameon=False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "plan_vs_range.png", dpi=150)


if __name__ == "__main__":
    main()
