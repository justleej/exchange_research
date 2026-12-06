"""기아 사례 2단계: 2027년 환율 시나리오별 영업이익 영향.

python analysis/kia_fx_scenarios.py
입력: data/kia/kia_2025_facts.csv, reports/annual_range/ledger.csv, 환율(기존 + 2026 새 자료)
출력: reports/kia_case/scenario_table.csv, reports/kia_case/scenario_grid.csv

가정 (결과를 보기 전에 정함)
1. 환율에 노출된 매출은 본사 수출 매출이다(2025년 44.7조 원). 국내에서 원화 비용으로 만들어
   해외 판매법인에 넘기는 물량이라, 원화로 환산한 매출이 환율에 따라 바뀐다.
   해외 공장(미국·멕시코·슬로바키아·인도) 물량은 현지 통화로 만들고 팔아 자연 헤지로 본다.
2. 수출 매출의 외화 금액은 2025년 값(44.7조 원 ÷ 2025년 평균 환율)으로 고정한다. 물량과 외화 가격은 그대로 둔다.
3. 유로 등 다른 통화도 달러와 같은 비율로 움직인다고 본다.
4. 수출 원가 중 외화로 나가는 비중 m: 기본 10% (국내 공장 매입처가 대부분 국내 계열사라 작게 잡음).
5. 가격 전가 p: 환율로 생긴 이익·손실 중 현지 가격·인센티브 조정으로 1년 안에 되돌려지는 비율.
   공시로 알 수 없어 0%, 30%, 60%를 나란히 계산한다. 기본값은 30%.
6. 해외 판매법인 이익의 원화 환산 효과와 헤지 손익은 넣지 않는다(헤지는 대응안 단계에서 따로 계산).
7. 금융자산·부채 환산 효과는 공시 민감도(USD 10% 상승 시 세전이익 -1,749억 원)를 그대로 비례 적용한다.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from run_hybrid_oos import extended_inputs  # noqa: E402

OUT = ROOT / "reports" / "kia_case"
M_BASE, P_BASE = 0.10, 0.30
P_GRID, M_GRID = (0.0, 0.3, 0.6), (0.0, 0.1, 0.2)


def facts():
    f = pd.read_csv(ROOT / "data" / "kia" / "kia_2025_facts.csv")
    get = lambda sec, item, y=2025: float(f[(f.구분 == sec) & (f.항목 == item) & (f.연도 == y)].값.iloc[0])
    return {"export": get("본사 매출(별도)", "수출") / 1e6,  # 조 원
            "disclosed_10pct": get("환율 민감도(공시)", "USD 10% 상승 시 세전이익") / 1e6}


def scenarios():
    led = pd.read_csv(ROOT / "reports" / "annual_range" / "ledger.csv")
    r = led[led.plan_year == 2027].iloc[-1]
    return r.spot, {"기준": r.spot, "보수(원화 강세)": r.lo80, "보수(원화 약세)": r.hi80,
                    "위기(원화 강세)": r.lo95, "위기(원화 약세)": r.hi95}


def impact(export_fc, base, rate, m, p):
    """영업이익 변화(조 원) = 외화 수출액 × (시나리오 환율 - 기준 환율) × (1 - m) × (1 - p)."""
    return export_fc * (rate - base) * (1 - m) * (1 - p)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fx, _ = extended_inputs()
    fx25 = fx[str(2025)].mean()
    fc = facts()
    export_fc = fc["export"] / fx25  # 조 원 / (원/달러) = 외화 금액(조 달러 단위와 같은 비율)
    op25 = float(pd.read_csv(ROOT / "data" / "dart" / "accounts_2025.csv", dtype={"corp_code": str})
                 .set_index("corp_code").loc["00106641", "op"]) / 1e12
    base, sc = scenarios()

    rows = []
    for name, rate in sc.items():
        chg = (rate / base - 1) * 100
        op = impact(export_fc, base, rate, M_BASE, P_BASE)
        fin = fc["disclosed_10pct"] * chg / 10
        rows.append({"시나리오": name, "2027 평균 환율": rate, "기준 대비 %": round(chg, 1),
                     "영업이익 변화(조)": round(op, 2), "2025 영업이익 대비 %": round(op / op25 * 100, 1),
                     "공시 기준 세전이익 변화(조)": round(fin, 2)})
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "scenario_table.csv", index=False, encoding="utf-8-sig")

    grid = []
    for name in ("위기(원화 강세)", "보수(원화 강세)", "보수(원화 약세)", "위기(원화 약세)"):
        for m in M_GRID:
            for p in P_GRID:
                v = impact(export_fc, base, sc[name], m, p)
                grid.append({"시나리오": name, "m": m, "p": p, "영업이익 변화(조)": round(v, 2),
                             "2025 영업이익 대비 %": round(v / op25 * 100, 1)})
    pd.DataFrame(grid).to_csv(OUT / "scenario_grid.csv", index=False, encoding="utf-8-sig")

    per1 = impact(export_fc, base, base * 1.01, M_BASE, P_BASE)
    gross1 = impact(export_fc, base, base * 1.01, 0, 0)
    # 자체 점검: 기준 시나리오는 변화 0, 강세·약세는 부호가 반대
    assert tab.loc[0, "영업이익 변화(조)"] == 0
    assert (tab.set_index("시나리오")["영업이익 변화(조)"]["위기(원화 강세)"] < 0 <
            tab.set_index("시나리오")["영업이익 변화(조)"]["위기(원화 약세)"])
    print(f"2025 평균 환율 {fx25:.1f}, 수출 외화액 {export_fc * 1e4:.1f}억 달러, 2025 영업이익 {op25:.2f}조, 기준 {base}")
    print(f"환율 1%당 영업이익: 총액 {gross1 * 1e4:,.0f}억 원, 기본 가정(m={M_BASE}, p={P_BASE}) {per1 * 1e4:,.0f}억 원, "
          f"공시 세전이익 {fc['disclosed_10pct'] / 10 * 1e4:,.0f}억 원")
    print(tab.to_string(index=False))


if __name__ == "__main__":
    main()
