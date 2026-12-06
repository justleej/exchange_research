"""회사 사례 3단계: 대응안(환헤지, 가격 조정, 생산지 조정)이 2027년 시나리오별 영업이익 영향을 얼마나 바꾸나.

python analysis/fx_case_responses.py [kia|hyundai|samsung]   (2단계 fx_case_scenarios.py의 가정을 그대로 쓴다)
출력: <case out>/response_table.csv, <case out>/hedge_robustness.csv

가정 (결과를 보기 전에 정함)
- 기본 상태: 2단계와 같다(회사별 m, p, 물량·외화 가격 2025년 수준).
- 환헤지: 순노출(수출 외화액 × (1-m)) 중 h만큼을 계획 시점(2026-11-30) 1년 선물환으로 판다.
  선물환율 = 현물 × (1+한국 기준금리)/(1+미국 정책금리). 헤지 손익 = h × 순노출 × (선물환율 - 실현 환율).
- 가격 조정: 원화 강세일 때 현지 가격을 더 올려 전가율 p를 50%로 높인다.
  필요한 현지 가격 인상률은 p × 환율 변화율로 근사한다. 가격 인상에 따른 판매 감소는 넣지 않는다.
- 생산지 조정(공시된 해외 공장 남는 능력이 있는 회사만): 국내에서 만들어 수출하던 물량 일부를 그 공장으로 옮긴다.
  옮긴 물량의 매출과 원가는 현지 통화가 되어 원화 노출에서 빠진다. 대당 매출은 본사 제품 매출 ÷ 국내 생산 대수.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from fx_case_scenarios import case, facts, get, impact, op_2025, scenarios  # noqa: E402
from run_hybrid_oos import extended_inputs  # noqa: E402

H_GRID = (0.0, 0.3, 0.5, 0.7)
P_PRICE = 0.5
PICK = ("위기(원화 강세)", "보수(원화 강세)", "보수(원화 약세)", "위기(원화 약세)")


def unit_value(c):
    """대당 매출(조 원)과 국내 공장 생산 대수."""
    s = c["shift"]
    prod = float(get(c, "생산실적", s["home"]).값)
    return s["product_rev"] / 1e6 / prod, prod


def main(key="kia"):
    c = case(key)
    M, P, s = c["m"], c["p"], c["shift"]
    fx, sp = extended_inputs()
    fx25 = fx["2025"].mean()
    fc = facts(c)
    export_fc = fc["export"] / fx25
    op25 = op_2025(c)
    base, sc = scenarios()
    spread = float(sp.loc[:"2026-11-30"].iloc[-1])  # 한국 - 미국 정책금리, %p
    fwd = base * (1 + spread / 100)  # (1+rk)/(1+ru) 근사
    p_up = max(P, P_PRICE)
    if s:
        uv, prod = unit_value(c)
        spare = float(get(c, "생산능력", s["plant"]).값) - float(get(c, "생산실적", s["plant"]).값)
        assert max(s["units"]) <= spare, "옮기는 물량이 공시된 남는 능력보다 크다"
        moved_max = max(s["units"]) * uv / fc["export"]  # 수출 매출 중 옮긴 비중

    rows = []
    def add(option, name, v):
        rows.append({"대응안": option, "시나리오": name, "영업이익 변화(조)": round(v, 2),
                     "2025 영업이익 대비 %": round(v / op25 * 100, 1)})

    for name in PICK:
        r = sc[name]
        add("대응 없음", name, impact(export_fc, base, r, M, P))
        for h in H_GRID[1:]:
            hedge = h * export_fc * (1 - M) * (fwd - r)
            add(f"환헤지 {int(h * 100)}%", name, impact(export_fc, base, r, M, P) + hedge)
        p = P if r >= base else p_up  # 원화 약세일 때는 가격을 내리지 않는다
        add("가격 전가 50% (원화 강세 때만)", name, impact(export_fc, base, r, M, p))
        exp2, label = export_fc, "묶음: 헤지 50% + 가격 전가 50%"
        if s:
            for u in s["units"]:
                moved = u * uv / fc["export"]
                add(f"{s['label']}로 {u // 1000}천 대 이전", name, impact(export_fc * (1 - moved), base, r, M, P))
            exp2, label = export_fc * (1 - moved_max), f"{label} + {s['label']} 이전"
        add(label, name, impact(exp2, base, r, M, p) + 0.5 * exp2 * (1 - M) * (fwd - r))

    out = c["out"]
    t = pd.DataFrame(rows)
    t.to_csv(out / "response_table.csv", index=False, encoding="utf-8-sig")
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
                v = impact(export_fc, base, r, M, p_true) + h * export_fc * (1 - M) * (fwd - r)
                rob.append({"헤지 비율": h, "실제 전가율": p_true, "시나리오": name, "영업이익 변화(조)": round(v, 2)})
    rob = pd.DataFrame(rob)
    rob.to_csv(out / "hedge_robustness.csv", index=False, encoding="utf-8-sig")
    print(f"[{c['name']}]")
    print(rob.pivot_table(index=["헤지 비율", "실제 전가율"], columns="시나리오", values="영업이익 변화(조)").to_string())
    msg = f"선물환율 {fwd:.1f} (금리차 {spread}%p)"
    if s:
        msg += (f", 대당 매출 {uv * 1e4:.2f}억 원, {s['label']} {max(s['units']) / 1e4:.2f}만 대 = 수출 매출의 "
                f"{moved_max * 100:.1f}% (남는 능력 {spare:,.0f}대)")
    print(msg)
    for name in ("보수(원화 강세)", "위기(원화 강세)"):
        chg = abs(sc[name] / base - 1)
        print(f"{name}: 전가 {p_up:.0%}에 필요한 현지 가격 인상 약 {p_up * chg * 100:.1f}% (기본 {P:.0%}는 {P * chg * 100:.1f}%)")
    print(piv.to_string())


if __name__ == "__main__":
    main(*sys.argv[1:2])
