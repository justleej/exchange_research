"""기아 사례 3단계: 대응안(환헤지, 가격 조정, 생산지 조정)이 2027년 시나리오별 영업이익 영향을 얼마나 바꾸나.

python analysis/kia_fx_responses.py   (먼저 analysis/kia_fx_scenarios.py의 가정을 그대로 쓴다)
출력: reports/kia_case/response_table.csv

가정 (결과를 보기 전에 정함)
- 기본 상태: 2단계와 같다(m=10%, p=30%, 물량·외화 가격 2025년 수준).
- 환헤지: 순노출(수출 외화액 × (1-m)) 중 h만큼을 계획 시점(2026-11-30) 1년 선물환으로 판다.
  선물환율 = 현물 × (1+한국 기준금리)/(1+미국 정책금리). 헤지 손익 = h × 순노출 × (선물환율 - 실현 환율).
- 가격 조정: 원화 강세일 때 현지 가격을 더 올려 전가율 p를 30%에서 50%로 높인다.
  필요한 현지 가격 인상률은 p × 환율 변화율로 근사한다. 가격 인상에 따른 판매 감소는 넣지 않는다.
- 생산지 조정: 국내에서 만들어 북미로 수출하던 물량 일부를 멕시코 공장 남는 능력(2025년 능력 40만 대 - 생산 28.8만 대)으로 옮긴다.
  옮긴 물량의 매출과 원가는 현지 통화가 되어 원화 노출에서 빠진다. 대당 매출은 본사 제품 매출 ÷ 국내 생산 대수.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from kia_fx_scenarios import M_BASE, P_BASE, facts, impact, scenarios  # noqa: E402
from run_hybrid_oos import extended_inputs  # noqa: E402

OUT = ROOT / "reports" / "kia_case"
H_GRID = (0.0, 0.3, 0.5, 0.7)
P_PRICE = 0.5
SHIFT = (50_000, 111_900)  # 대
PICK = ("위기(원화 강세)", "보수(원화 강세)", "보수(원화 약세)", "위기(원화 약세)")


def unit_value():
    """대당 매출(조 원): 본사 제품 매출(승용·RV·상용) ÷ 국내 공장 생산 대수."""
    f = pd.read_csv(ROOT / "data" / "kia" / "kia_2025_facts.csv")
    prod = float(f[(f.구분 == "생산실적") & (f.항목 == "국내공장") & (f.연도 == 2025)].값.iloc[0])
    product_rev = 8_289_084 + 42_830_165 + 2_322_858  # 백만원, II-4 (2) 별도 기준 매출현황 2025 제품 합계
    return product_rev / 1e6 / prod, prod


def main():
    fx, sp = extended_inputs()
    fx25 = fx["2025"].mean()
    fc = facts()
    export_fc = fc["export"] / fx25
    op25 = float(pd.read_csv(ROOT / "data" / "dart" / "accounts_2025.csv", dtype={"corp_code": str})
                 .set_index("corp_code").loc["00106641", "op"]) / 1e12
    base, sc = scenarios()
    spread = float(sp.loc[:"2026-11-30"].iloc[-1])  # 한국 - 미국 정책금리, %p
    fwd = base * (1 + spread / 100)  # (1+rk)/(1+ru) 근사
    uv, prod = unit_value()

    rows = []
    def add(option, name, v):
        rows.append({"대응안": option, "시나리오": name, "영업이익 변화(조)": round(v, 2),
                     "2025 영업이익 대비 %": round(v / op25 * 100, 1)})

    for name in PICK:
        r = sc[name]
        add("대응 없음", name, impact(export_fc, base, r, M_BASE, P_BASE))
        for h in H_GRID[1:]:
            hedge = h * export_fc * (1 - M_BASE) * (fwd - r)
            add(f"환헤지 {int(h * 100)}%", name, impact(export_fc, base, r, M_BASE, P_BASE) + hedge)
        p = P_BASE if r >= base else P_PRICE  # 원화 약세일 때는 가격을 내리지 않는다
        add("가격 전가 50% (원화 강세 때만)", name, impact(export_fc, base, r, M_BASE, p))
        for s in SHIFT:
            moved = s * uv / fc["export"]  # 수출 매출 중 옮긴 비중
            add(f"멕시코로 {s // 1000}천 대 이전", name, impact(export_fc * (1 - moved), base, r, M_BASE, P_BASE))
        moved = SHIFT[1] * uv / fc["export"]
        p = P_BASE if r >= base else P_PRICE
        exp2 = export_fc * (1 - moved)
        add("묶음: 헤지 50% + 가격 전가 50% + 멕시코 이전", name,
            impact(exp2, base, r, M_BASE, p) + 0.5 * exp2 * (1 - M_BASE) * (fwd - r))

    t = pd.DataFrame(rows)
    t.to_csv(OUT / "response_table.csv", index=False, encoding="utf-8-sig")
    piv = t.pivot(index="대응안", columns="시나리오", values="영업이익 변화(조)")[list(PICK)]
    piv = piv.loc[t.대응안.drop_duplicates()]
    # 자체 점검: 헤지 비율이 높을수록 원화 강세 손실은 줄고 원화 약세 이익도 줄어야 한다
    hs = piv.loc[["대응 없음"] + [f"환헤지 {int(h * 100)}%" for h in H_GRID[1:]]]
    assert hs["위기(원화 강세)"].is_monotonic_increasing and hs["위기(원화 약세)"].is_monotonic_decreasing
    # 실제 가격 전가율을 모를 때: 헤지 비율 × 실제 전가율 조합 (위기 두 방향)
    rob = []
    for h in H_GRID:
        for p_true in (0.0, 0.3, 0.6):
            for name in ("위기(원화 강세)", "위기(원화 약세)"):
                r = sc[name]
                v = impact(export_fc, base, r, M_BASE, p_true) + h * export_fc * (1 - M_BASE) * (fwd - r)
                rob.append({"헤지 비율": h, "실제 전가율": p_true, "시나리오": name, "영업이익 변화(조)": round(v, 2)})
    rob = pd.DataFrame(rob)
    rob.to_csv(OUT / "hedge_robustness.csv", index=False, encoding="utf-8-sig")
    print(rob.pivot_table(index=["헤지 비율", "실제 전가율"], columns="시나리오", values="영업이익 변화(조)").to_string())
    print(f"선물환율 {fwd:.1f} (금리차 {spread}%p), 대당 매출 {uv * 1e4:.2f}억 원, "
          f"멕시코 11.19만 대 = 수출 매출의 {SHIFT[1] * uv / fc['export'] * 100:.1f}%")
    for name in ("보수(원화 강세)", "위기(원화 강세)"):
        chg = abs(sc[name] / base - 1)
        print(f"{name}: 전가 50%에 필요한 현지 가격 인상 약 {P_PRICE * chg * 100:.1f}% (기본 30%는 {P_BASE * chg * 100:.1f}%)")
    print(piv.to_string())


if __name__ == "__main__":
    main()
