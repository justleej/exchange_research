"""월간 환율 위험 브리프: 다음 21거래일(약 1개월) 뒤 원/달러 범위를 미리 공개하고, 지난 호의 범위를 실제 환율로 채점한다.

- 범위: 무변화 중심, EWMA 변동성 x sqrt(21), 변동성 구간별 conformal(walkforward_daily.intervals, h=21). 새 모델이 아니라 5거래일 구간의 지평만 늘렸다.
- 기록: reports/monthly_brief/ledger.csv. 발행한 범위는 고치지 않고, 실현값과 적중 여부만 나중에 채운다.
- 과거 점검: 2010년 이후 매 원점의 21거래일 범위 적중률(겹치는 원점, 참고용)과 21거래일 간격의 겹치지 않는 원점.
실행: 새 자료를 받은 뒤(python data/process_scripts/fetch_oos_2026.py) python analysis/monthly_brief.py
shortcut: 자료는 run_hybrid_oos.extended_inputs()가 이어 붙인 환율만 쓴다. 자료 기간이 2026 파일 밖으로 넘어가면 그 함수의 입력 파일을 늘린다.
"""
import numpy as np
import pandas as pd

import run_hybrid_oos as ho
import walkforward_daily as w
from run_time_ordered_checks import DATA

H = 21
OUT = DATA.parent / "reports" / "monthly_brief"
LEDGER = OUT / "ledger.csv"
EXPOSURE_USD = 100_000_000  # 예시 노출(가상의 회사, 1억 달러 수취 예정)


def daily_frame(fx):
    d = pd.DataFrame({"fx": fx[fx.index.dayofweek < 5]}).loc["2000-01-01":]
    lf = np.log(d.fx)
    d["r1"] = lf.diff()
    d["vol20"] = d.r1.rolling(20).std()
    d["y"] = lf.shift(-H) - lf
    return d.dropna(subset=["r1", "vol20"])


def ranges(d):
    fc = d[["y"]]
    reg = w.regimes(d, fc.index)
    iv = w.intervals(d, fc, reg, h=H)
    iv["regime"], iv["fx"] = reg, d.fx
    return iv


def score_ledger(led, d):
    """발행된 범위 중 21거래일이 지난 것만 채점한다. 범위 열은 건드리지 않는다."""
    pos = {t: i for i, t in enumerate(d.index)}
    for k, r in led[led.realized.isna()].iterrows():
        i = pos.get(pd.Timestamp(r["asof"]))
        if i is None or i + H >= len(d):
            continue
        led.loc[k, "realized_date"] = d.index[i + H].date().isoformat()
        led.loc[k, "realized"] = d.fx.iloc[i + H]
        for lev in (80, 95):
            led.loc[k, f"in{lev}"] = r[f"lo{lev}"] <= led.loc[k, "realized"] <= r[f"hi{lev}"]
    return led


def main():
    fx, sp = ho.extended_inputs()
    d = daily_frame(fx)
    iv = ranges(d)
    t = iv.index[-1]
    spot, now = iv.fx.iloc[-1], iv.iloc[-1]
    assert not np.isnan(now.confr_hw_95), "최신 원점의 범위를 만들 수 없다"
    row = dict(asof=t.date().isoformat(), spot=spot, regime=now.regime)
    for lev in (80, 95):
        hw = now[f"confr_hw_{lev}"]
        row[f"lo{lev}"], row[f"hi{lev}"] = round(spot * np.exp(-hw), 1), round(spot * np.exp(hw), 1)

    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["asof", "spot", "regime", "lo80", "hi80", "lo95", "hi95", "realized_date", "realized", "in80", "in95"]
    led = pd.read_csv(LEDGER, dtype={"realized_date": object}) if LEDGER.exists() else pd.DataFrame(columns=cols)
    led = led.astype({"realized": float, "in80": object, "in95": object})
    led = score_ledger(led, d)
    if row["asof"] not in set(led["asof"]):
        led = pd.concat([led, pd.DataFrame([row])], ignore_index=True)
    led[cols].to_csv(LEDGER, index=False)

    # 과거 점검(2010년 이후, 실현된 원점만)
    past = iv.loc["2010-01-01":].dropna(subset=["y", "confr_hw_80", "confr_hw_95"])
    nonov = past.iloc[::H]
    def cov(x, lev):
        return (x.y.abs() <= x[f"confr_hw_{lev}"]).mean()
    last12 = past.loc[past.index[-1] - pd.DateOffset(months=12):]
    scored = led.dropna(subset=["realized"])
    sp_now = sp.loc[:t].iloc[-1]

    def krw(v):
        return f"{v / 1e8:+,.0f}억 원"
    pnl = {lev: (EXPOSURE_USD * (row[f"lo{lev}"] - spot), EXPOSURE_USD * (row[f"hi{lev}"] - spot)) for lev in (80, 95)}
    lines = [
        f"# 월간 환율 위험 브리프 ({t.year}년 {t.month}월 말 기준)",
        "",
        f"기준일 {row['asof']}, 원/달러 {spot:,.1f}원, 한미 정책금리차 {sp_now:+.2f}%p, 현재 변동성 구간: **{now.regime}**",
        "",
        "## 1. 다음 21거래일(약 1개월) 뒤 범위",
        "",
        "| 범위 | 하단 | 상단 | 1억 달러 수취 예정 회사의 원화 손익(헤지 없음) |",
        "| --- | ---: | ---: | --- |",
        f"| 10번 중 8번 (80%) | {row['lo80']:,.1f}원 | {row['hi80']:,.1f}원 | {krw(pnl[80][0])} ~ {krw(pnl[80][1])} |",
        f"| 100번 중 95번 (95%) | {row['lo95']:,.1f}원 | {row['hi95']:,.1f}원 | {krw(pnl[95][0])} ~ {krw(pnl[95][1])} |",
        "",
        "범위의 중심은 현재 환율이다. 환율 방향은 예측하지 않는다(이 프로젝트의 검증에서 방향과 수준은 무변화 기준선을 넘지 못했다).",
        "",
        "## 2. 지난 호 채점",
        "",
    ]
    if scored.empty:
        lines.append("이번이 1호라 채점할 지난 범위가 없다. 다음 호부터 이 표가 쌓인다.")
    else:
        lines += ["| 기준일 | 80% 범위 | 실현 | 80% 안 | 95% 안 |", "| --- | --- | ---: | :---: | :---: |"]
        for _, r in scored.iterrows():
            lines.append(f"| {r["asof"]} | {r.lo80:,.1f}~{r.hi80:,.1f} | {r.realized:,.1f} ({r.realized_date}) | "
                         f"{'O' if r.in80 in (True, 'True') else 'X'} | {'O' if r.in95 in (True, 'True') else 'X'} |")
        hit80 = scored.in80.astype(str).eq("True").mean()
        lines += ["", f"누적 {len(scored)}호, 80% 범위 적중률 {hit80:.0%}. 호 수가 적어 적중률 자체로 판단하지 않는다."]
    lines += [
        "",
        "## 3. 같은 방법을 과거에 적용했다면",
        "",
        "| 표본 | 원점 수 | 80% 적중률 | 95% 적중률 |",
        "| --- | ---: | ---: | ---: |",
        f"| 2010년 이후 매일(겹침, 참고용) | {len(past):,} | {cov(past, 80):.1%} | {cov(past, 95):.1%} |",
        f"| 2010년 이후 21거래일 간격(겹치지 않음) | {len(nonov):,} | {cov(nonov, 80):.1%} | {cov(nonov, 95):.1%} |",
        f"| 최근 12개월(겹침) | {len(last12):,} | {cov(last12, 80):.1%} | {cov(last12, 95):.1%} |",
        "",
        "각 시점에는 그때까지 실현된 자료만 썼다. 5거래일 범위는 walk-forward로 검증했고(README), 21거래일 범위는 이 표가 첫 점검이다.",
        "",
    ]
    short = [f"{lab} {lev}% {c:.1%}" for lab, x in (("2010년 이후 겹치지 않는 원점", nonov), ("최근 12개월", last12))
             for lev in (80, 95) if (c := cov(x, lev)) < lev / 100 - 0.03]
    if short:  # 목표보다 3%p 넘게 낮으면 숨기지 않고 적는다
        lines += [f"**주의: 목표보다 낮게 덮은 표본이 있다({', '.join(short)}).** 범위가 실제 움직임보다 좁았다는 뜻이므로 "
                  "하단과 상단을 손실 한도의 끝으로 쓰지 말고 여유를 둔다. 최근 12개월은 원점이 서로 겹쳐 사실상 독립 표본이 12개 남짓이다.", ""]
    lines += [
        "## 읽는 법과 한계",
        "",
        "- 이 브리프는 환율 전망이 아니라 범위다. 헤지 비율이나 손실 한도를 정할 때 \"얼마나 움직일 수 있나\"의 입력으로 쓴다.",
        "- 손익은 1억 달러를 헤지 없이 들고 있다고 가정한 예시이며 투자나 헤지 권유가 아니다.",
        "- 환율은 한국은행 ECOS 매매기준율이다. 실제 거래 환율과 다를 수 있다.",
        "- 위기처럼 과거에 드물던 움직임은 범위를 벗어날 수 있다. 95% 범위도 20번에 1번은 벗어나는 것이 정상이다.",
        "",
        f"재현: `python analysis/monthly_brief.py` / 기록: `reports/monthly_brief/ledger.csv`",
    ]
    path = OUT / f"brief_{row['asof']}.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{path.name}: 80% {row['lo80']}~{row['hi80']}, 95% {row['lo95']}~{row['hi95']}, 구간 {now.regime}")
    print(f"과거 적중률 80% {cov(past, 80):.3f} / 95% {cov(past, 95):.3f}, 겹치지 않음 {cov(nonov, 80):.3f} / {cov(nonov, 95):.3f} (n={len(nonov)})")


if __name__ == "__main__":
    main()
