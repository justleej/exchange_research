"""회사 사례 2단계: 2027년 환율 시나리오별 영업이익 영향.

python analysis/fx_case_scenarios.py [kia|hyundai|samsung]   (기본 kia)
입력: CASES의 사실 파일, reports/annual_range/ledger.csv, 환율(기존 + 2026 새 자료)
출력: <case out>/scenario_table.csv, <case out>/scenario_grid.csv

공통 가정 (결과를 보기 전에 정함. 기아는 reports/kia_case/02_scenarios.md, 나머지는 docs/analysis_plan_fx_cases.md)
1. 환율에 노출된 매출은 본사(별도) 수출 매출이다. 해외 공장 물량은 현지 통화로 만들고 팔아 자연 헤지로 본다.
2. 수출 매출의 외화 금액은 2025년 값(수출 매출 ÷ 2025년 평균 환율)으로 고정한다. 물량과 외화 가격은 그대로 둔다.
3. 유로 등 다른 통화도 달러와 같은 비율로 움직인다고 본다.
4. 수출 원가 중 외화로 나가는 비중 m과 가격 전가 p는 회사별 값(CASES)을 쓰고, 민감도 표로 범위를 함께 본다.
5. 해외 판매법인 이익의 원화 환산 효과와 헤지 손익은 넣지 않는다(헤지는 대응안 단계에서 따로 계산).
6. 금융자산·부채 환산 효과는 공시 USD 민감도를 1%당 값으로 바꿔 비례 적용한다.
"""
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from run_hybrid_oos import extended_inputs  # noqa: E402

P_GRID = (0.0, 0.3, 0.6)
UNIT = {"백만원": 1e6, "억원": 1e4}  # 조 원으로 바꾸는 나눗수

# shift: 생산지 조정 대응안. product_rev는 본사 제품 매출(백만원), 대당 매출 = product_rev ÷ 국내 공장 생산 대수
CASES = {
    "kia": dict(name="기아", corp="00106641", facts="data/kia/kia_2025_facts.csv", out="reports/kia_case",
                m=0.10, p=0.30, m_grid=(0.0, 0.1, 0.2),
                shift=dict(label="멕시코", plant="멕시코공장", home="국내공장", units=(50_000, 111_900),
                           product_rev=8_289_084 + 42_830_165 + 2_322_858)),  # II-4 (2) 별도 제품 합계 2025
    "hyundai": dict(name="현대자동차", corp="00164742", facts="data/cases/hyundai_2025_facts.csv",
                    out="reports/cases/hyundai", m=0.10, p=0.30, m_grid=(0.0, 0.1, 0.2),
                    shift=dict(label="HMGMA", plant="미국공장(HMGMA)", home="국내공장(HMC)", units=(34_680,),
                               product_rev=20_546_829 + 40_474_018 + 3_977_332 + 3_842_103)),  # II-4 가.② 승용·RV·상용
    "samsung": dict(name="삼성전자", corp="00126380", facts="data/cases/samsung_2025_facts.csv",
                    out="reports/cases/samsung", m=0.35, p=0.0, m_grid=(0.25, 0.35, 0.45), shift=None),
}


def case(key):
    c = dict(CASES[key], key=key)
    c["facts_df"] = pd.read_csv(ROOT / c["facts"])
    c["out"] = ROOT / c["out"]
    return c


def get(c, sec, item, y=2025):
    f = c["facts_df"]
    return f[(f.구분 == sec) & (f.항목 == item) & (f.연도 == y)].iloc[0]


def facts(c):
    """수출 매출(조 원)과 공시 USD 민감도(환율 pct% 상승 시 세전이익, 조 원)."""
    e = get(c, "본사 매출(별도)", "수출")
    f = c["facts_df"]
    d = f[(f.구분 == "환율 민감도(공시)") & f.항목.str.match(r"USD \d+% 상승 시 세전이익") & (f.연도 == 2025)].iloc[0]
    pct = float(re.match(r"USD (\d+)%", d.항목).group(1))
    return {"export": float(e.값) / UNIT[e.단위], "disclosed_pct": pct,
            "disclosed": float(d.값) / UNIT[d.단위]}


def op_2025(c):
    a = pd.read_csv(ROOT / "data" / "dart" / "accounts_2025.csv", dtype={"corp_code": str}).set_index("corp_code")
    return float(a.loc[c["corp"], "op"]) / 1e12


def scenarios():
    led = pd.read_csv(ROOT / "reports" / "annual_range" / "ledger.csv")
    r = led[led.plan_year == 2027].iloc[-1]
    return r.spot, {"기준": r.spot, "보수(원화 강세)": r.lo80, "보수(원화 약세)": r.hi80,
                    "위기(원화 강세)": r.lo95, "위기(원화 약세)": r.hi95}


def impact(export_fc, base, rate, m, p):
    """영업이익 변화(조 원) = 외화 수출액 × (시나리오 환율 - 기준 환율) × (1 - m) × (1 - p)."""
    return export_fc * (rate - base) * (1 - m) * (1 - p)


def main(key="kia"):
    c = case(key)
    out, M, P = c["out"], c["m"], c["p"]
    out.mkdir(parents=True, exist_ok=True)
    fx, _ = extended_inputs()
    fx25 = fx[str(2025)].mean()
    fc = facts(c)
    export_fc = fc["export"] / fx25  # 조 원 / (원/달러) = 외화 금액(조 달러 단위와 같은 비율)
    op25 = op_2025(c)
    base, sc = scenarios()

    rows = []
    for name, rate in sc.items():
        chg = (rate / base - 1) * 100
        op = impact(export_fc, base, rate, M, P)
        fin = fc["disclosed"] * chg / fc["disclosed_pct"]
        rows.append({"시나리오": name, "2027 평균 환율": rate, "기준 대비 %": round(chg, 1),
                     "영업이익 변화(조)": round(op, 2), "2025 영업이익 대비 %": round(op / op25 * 100, 1),
                     "공시 기준 세전이익 변화(조)": round(fin, 2)})
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "scenario_table.csv", index=False, encoding="utf-8-sig")

    grid = []
    for name in ("위기(원화 강세)", "보수(원화 강세)", "보수(원화 약세)", "위기(원화 약세)"):
        for m in c["m_grid"]:
            for p in P_GRID:
                v = impact(export_fc, base, sc[name], m, p)
                grid.append({"시나리오": name, "m": m, "p": p, "영업이익 변화(조)": round(v, 2),
                             "2025 영업이익 대비 %": round(v / op25 * 100, 1)})
    pd.DataFrame(grid).to_csv(out / "scenario_grid.csv", index=False, encoding="utf-8-sig")

    per1 = impact(export_fc, base, base * 1.01, M, P)
    gross1 = impact(export_fc, base, base * 1.01, 0, 0)
    # 자체 점검: 기준 시나리오는 변화 0, 강세·약세는 부호가 반대
    assert tab.loc[0, "영업이익 변화(조)"] == 0
    assert (tab.set_index("시나리오")["영업이익 변화(조)"]["위기(원화 강세)"] < 0 <
            tab.set_index("시나리오")["영업이익 변화(조)"]["위기(원화 약세)"])
    print(f"[{c['name']}] 2025 평균 환율 {fx25:.1f}, 수출 외화액 {export_fc * 1e4:.1f}억 달러, "
          f"2025 영업이익 {op25:.2f}조, 기준 {base}")
    print(f"환율 1%당 영업이익: 총액 {gross1 * 1e4:,.0f}억 원, 기본 가정(m={M}, p={P}) {per1 * 1e4:,.0f}억 원, "
          f"공시 세전이익 {fc['disclosed'] / fc['disclosed_pct'] * 1e4:,.0f}억 원")
    print(tab.to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:2])
