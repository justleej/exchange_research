"""월간 환율 위험 브리프: 다음 21거래일(약 1개월) 뒤 원/달러 범위를 미리 공개하고, 지난 호의 범위를 실제 환율로 채점한다.

- 범위: 무변화 중심, EWMA 변동성 x sqrt(21), 변동성 구간별 conformal(walkforward_daily.intervals, h=21). 새 모델이 아니라 5거래일 구간의 지평만 늘렸다.
- 기록: reports/monthly_brief/ledger.csv. 발행한 범위는 고치지 않고, 실현값과 적중 여부만 나중에 채운다.
- 과거 점검: 2010년 이후 매 원점의 21거래일 범위 적중률(겹치는 원점, 참고용)과 21거래일 간격의 겹치지 않는 원점.
실행: 달이 바뀐 뒤 새 자료를 받고(python data/process_scripts/fetch_oos_2026.py) python analysis/monthly_brief.py
기준일은 자료 안에서 가장 최근에 끝난 달의 마지막 거래일이다. 다른 날로 만들려면 python analysis/monthly_brief.py 2026-11-30
shortcut: 자료는 run_hybrid_oos.extended_inputs()가 이어 붙인 환율만 쓴다. 자료 기간이 2026 파일 밖으로 넘어가면 그 함수의 입력 파일을 늘린다.
"""
import sys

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


def month_end_asof(index, asof=None):
    """기준일: 주어진 날짜, 없으면 자료의 마지막 날이 속한 달이 끝났을 때 그날, 아니면 직전 달 말. 그 이전 마지막 거래일을 돌려준다."""
    last = index.max()
    if asof is None:
        asof = last if last == last + pd.offsets.MonthEnd(0) else last - pd.offsets.MonthEnd(1)
    return index[index <= pd.Timestamp(asof)].max()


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


def main(asof=None):
    fx, sp = ho.extended_inputs()
    d_all = daily_frame(fx)
    t = month_end_asof(d_all.index, asof)
    d = daily_frame(fx.loc[:t])  # 범위와 과거 점검은 기준일까지의 자료만 쓴다
    iv = ranges(d)
    spot, now = iv.fx.iloc[-1], iv.iloc[-1]
    assert iv.index[-1] == t and not np.isnan(now.confr_hw_95), "기준일의 범위를 만들 수 없다"
    row = dict(asof=t.date().isoformat(), spot=spot, regime=now.regime)
    for lev in (80, 95):
        hw = now[f"confr_hw_{lev}"]
        row[f"lo{lev}"], row[f"hi{lev}"] = round(spot * np.exp(-hw), 1), round(spot * np.exp(hw), 1)

    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["asof", "spot", "regime", "lo80", "hi80", "lo95", "hi95", "realized_date", "realized", "in80", "in95"]
    led = pd.read_csv(LEDGER, dtype={"realized_date": object}) if LEDGER.exists() else pd.DataFrame(columns=cols)
    led = led.astype({"realized": float, "in80": object, "in95": object})
    led = score_ledger(led, d_all)  # 채점은 지금까지 받은 자료 전체로
    if row["asof"] not in set(led["asof"]):
        led = pd.concat([led, pd.DataFrame([row])], ignore_index=True)
    led[cols].to_csv(LEDGER, index=False)

    # 과거 점검(2010년 이후, 기준일까지 실현된 원점만)
    past = iv.loc["2010-01-01":].dropna(subset=["y", "confr_hw_80", "confr_hw_95"])
    nonov = past.iloc[::H]
    last12 = past.loc[past.index[-1] - pd.DateOffset(months=12):]

    def cov(x, lev):
        return (x.y.abs() <= x[f"confr_hw_{lev}"]).mean()

    def krw(v):
        return f"{v / 1e8:+,.0f}억 원"

    def hit(v):
        return "O" if v in (True, "True") else "X"
    scored = led.dropna(subset=["realized"])
    sp_now = sp.loc[:t].iloc[-1]
    issue = t + pd.offsets.MonthBegin(1)
    target = (t + pd.offsets.BDay(H)).date()  # 공휴일을 빼지 않은 어림값
    pnl = {lev: (EXPOSURE_USD * (row[f"lo{lev}"] - spot), EXPOSURE_USD * (row[f"hi{lev}"] - spot)) for lev in (80, 95)}
    calm = "평소 수준" if now.regime == "안정" else "평소보다 큰 편"
    lines = [
        f"# 월간 환율 위험 브리프 {issue.year}년 {issue.month}월호",
        "",
        f"{t.month}월 {t.day}일 원/달러 환율은 {spot:,.1f}원이었다. 이 브리프는 앞으로 약 한 달(21거래일) 동안 환율이 "
        "어디까지 움직일 수 있는지를 범위로 보여 준다. 오를지 내릴지는 예측하지 않는다. 이 프로젝트에서 검증한 모델 중 "
        "방향을 맞힌 것이 없어서, 범위의 가운데는 늘 지금 환율이다.",
        "",
        f"## {target.month}월 {target.day}일 무렵 환율의 범위",
        "",
        "| 구분 | 범위 | 1억 달러를 받을 회사의 원화 손익 (헤지 없음) |",
        "| --- | --- | --- |",
        f"| 80% 범위 (10번 중 8번) | {row['lo80']:,.1f}원 ~ {row['hi80']:,.1f}원 | {krw(pnl[80][0])} ~ {krw(pnl[80][1])} |",
        f"| 95% 범위 (100번 중 95번) | {row['lo95']:,.1f}원 ~ {row['hi95']:,.1f}원 | {krw(pnl[95][0])} ~ {krw(pnl[95][1])} |",
        "",
        f"최근 20거래일의 환율 변동은 과거와 비교해 {calm}이다. 변동이 클 때는 범위도 넓어진다. "
        f"한국 기준금리는 미국 정책금리보다 {abs(sp_now):.2f}%p {'낮다' if sp_now < 0 else '높다'}.",
        "",
        "## 지난 호는 맞았나",
        "",
    ]
    if scored.empty:
        nxt = issue + pd.offsets.MonthBegin(1)
        lines.append(f"이번이 첫 호라 채점할 범위가 아직 없다. {nxt.year}년 {nxt.month}월호부터 이번 호의 범위를 실제 환율과 비교한다.")
    else:
        lines += ["| 기준일 | 80% 범위 | 실제 환율 | 80% 범위 안 | 95% 범위 안 |", "| --- | --- | --- | :---: | :---: |"]
        for _, r in scored.iterrows():
            lines.append(f"| {r['asof']} | {r.lo80:,.1f} ~ {r.hi80:,.1f} | {r.realized:,.1f}원 ({r.realized_date}) | {hit(r.in80)} | {hit(r.in95)} |")
        n_in = scored.in80.astype(str).eq("True").sum()
        lines += ["", f"지금까지 {len(scored)}번 채점했고 80% 범위에 {n_in}번 들었다. "
                  "채점 횟수가 적을 때는 이 비율이 우연에 크게 흔들린다."]
    lines += [
        "",
        "## 이 방법은 과거에 얼마나 맞았나",
        "",
        "2010년부터 같은 방식으로 범위를 냈다고 가정하고 채점했다. 각 시점에는 그때까지 알려진 자료만 썼다.",
        "",
        "| 채점 방식 | 채점 횟수 | 80% 범위 안에 든 비율 | 95% 범위 안에 든 비율 |",
        "| --- | ---: | ---: | ---: |",
        f"| 2010년 이후, 한 달 간격 | {len(nonov):,} | {cov(nonov, 80):.0%} | {cov(nonov, 95):.0%} |",
        f"| 2010년 이후, 매일 (기간이 겹쳐 참고용) | {len(past):,} | {cov(past, 80):.0%} | {cov(past, 95):.0%} |",
        f"| 최근 12개월, 매일 | {len(last12):,} | {cov(last12, 80):.0%} | {cov(last12, 95):.0%} |",
        "",
    ]
    short = [(lab, lev, c) for lab, x in (("2010년 이후 한 달 간격 채점", nonov), ("최근 12개월", last12))
             for lev in (80, 95) if (c := cov(x, lev)) < lev / 100 - 0.03]
    if short:  # 목표보다 3%p 넘게 낮으면 숨기지 않고 적는다
        detail = ", ".join(f"{lab}의 {lev}% 범위가 {c:.0%}" for lab, lev, c in short)
        lines += [f"범위가 실제 움직임보다 좁았던 때가 있다({detail}). 그러니 범위의 끝을 손실 한도로 그대로 쓰지 말고 "
                  "여유를 두는 편이 안전하다. 최근 12개월은 서로 겹치지 않는 한 달이 12개뿐이라, 이것만으로 방법이 "
                  "틀렸다고 보기는 어렵다.", ""]
    lines += [
        "## 읽을 때 주의할 점",
        "",
        "- 손익은 1억 달러를 헤지 없이 들고 있는 가상의 회사를 가정한 예시다. 투자나 헤지 권유가 아니다.",
        "- 환율은 한국은행 매매기준율이다. 은행에서 실제로 바꾸는 환율과는 조금 다르다.",
        "- 95% 범위도 20번에 1번은 벗어난다. 위기처럼 과거에 드물던 일이 생기면 더 자주 벗어날 수 있다.",
        "",
        "범위는 `python analysis/monthly_brief.py`로 다시 만들 수 있고, 지난 호의 범위와 채점 결과는 "
        "`reports/monthly_brief/ledger.csv`에 쌓인다. 한 번 낸 범위는 고치지 않는다.",
    ]
    path = OUT / f"brief_{issue.year}-{issue.month:02d}.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{path.name} (기준일 {row['asof']}): 80% {row['lo80']}~{row['hi80']}, 95% {row['lo95']}~{row['hi95']}, 구간 {now.regime}")
    print(f"과거 적중률 한 달 간격 {cov(nonov, 80):.3f} / {cov(nonov, 95):.3f} (n={len(nonov)}), 최근 12개월 {cov(last12, 80):.3f} / {cov(last12, 95):.3f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
