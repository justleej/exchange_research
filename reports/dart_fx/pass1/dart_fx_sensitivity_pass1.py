"""상장사 환율 민감도와 2027년 위기 환율의 이익 영향.

python analysis/dart_fx_sensitivity.py   (먼저 data/process_scripts/fetch_dart.py)
판정 기준: docs/analysis_plan_dart_fx_sensitivity.md
"""
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from run_time_ordered_checks import series  # noqa: E402

DART = ROOT / "data" / "dart"
OUT = ROOT / "reports" / "dart_fx"
UNIT = {"원": 1e-8, "천원": 1e-5, "백만원": 1e-2, "억원": 1.0}
USD = re.compile(r"USD|US\$|U\.S\.D|미국\s*달러|미화|미달러|달러")
NUM = re.compile(r"^\(?[-△▲]?\s*[\d,]+(\.\d+)?\)?$")


def num(cell):
    c = cell.replace(" ", "").replace(" ", "")
    if not NUM.match(c) or not re.search(r"\d", c):
        return None
    neg = c.startswith("(") or c.startswith("-") or c.startswith("△")
    v = float(re.sub(r"[^\d.]", "", c))
    return -v if neg else v


def flat(html):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html)).replace("&nbsp;", " ").strip()


def rows_of(table):
    return [[flat(c) for c in re.findall(r"<T[DHE][^>]*>(.*?)</T[DHE]>", tr, re.S | re.I)]
            for tr in re.findall(r"<TR[^>]*>(.*?)</TR>", table, re.S | re.I)]


def read_main(zpath):
    z = zipfile.ZipFile(zpath)
    name = min(z.namelist(), key=len)  # 본문은 접수번호.xml, 첨부는 _00760 같은 꼬리가 붙는다
    raw = z.read(name)
    for enc in ("utf-8", "cp949"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    return raw.decode("utf-8", "ignore")


def parse_table(rows):
    """USD 행(또는 USD 열)에서 환율 상승 시 값. (값, 부호 가정 여부) 또는 None."""
    header = next((r for r in rows if any("상승" in c or "하락" in c or "증가" in c or "감소" in c for c in r)), [])
    up_col = next((i for i, c in enumerate(header) if "상승" in c or "증가" in c), None)
    for r in rows:
        if r and USD.search(r[0]):
            vals = [(i, num(c)) for i, c in enumerate(r) if i > 0 and num(c) is not None]
            if not vals:
                continue
            if up_col is not None and len(header) == len(r):
                hit = [v for i, v in vals if i == up_col]
                if hit:
                    return hit[0], False
            return vals[0][1], up_col is None
    # 전치형: 열에 통화, 행에 상승/하락
    for r in rows:
        js = [i for i, c in enumerate(r) if USD.search(c)]
        if js:
            j = js[0]
            for r2 in rows:
                if r2 and ("상승" in r2[0] or "증가" in r2[0]) and len(r2) == len(r) and num(r2[j]) is not None:
                    return num(r2[j]), False
    return None


CELL = re.compile(r'<(TE|TD)\b([^>]*ACODE="([^"]+)"[^>]*)>(.*?)</\1>', re.S | re.I)
ADEC = {"-8": "억원", "-6": "백만원", "-3": "천원", "0": "원"}


def extract_xbrl(text):
    """2025 보고서 주석의 XBRL 태그로 USD 환위험 민감도를 읽는다. 연결 먼저, 없으면 별도.
    태그: dart_Increase/DecreaseInProfitDueToIncreaseInMarketRiskVariable (환율 상승 시 이익 증가/감소)."""
    cells = []
    for m in CELL.finditer(text):
        attrs, code = m.group(2), m.group(3)
        ctx = re.search(r'ACONTEXT="([^"]+)"', attrs)
        if not ctx or not ctx.group(1).startswith("CFY2025"):
            continue
        if "USDMember" not in ctx.group(1) and not ctx.group(1).endswith("CurrencyRiskMember"):
            continue
        cells.append((code, ctx.group(1), attrs, flat(m.group(4)), m.start()))
    for basis, member, cur in (("연결", "ConsolidatedMember", "USD"), ("연결", "ConsolidatedMember", "합계"),
                               ("별도", "SeparateMember", "USD"), ("별도", "SeparateMember", "합계")):
        for code, ctx, attrs, val, pos in cells:
            if member not in ctx or (("USDMember" in ctx) != (cur == "USD")) or code not in ("dart_IncreaseInProfitDueToIncreaseInMarketRiskVariable",
                                                  "dart_DecreaseInProfitDueToIncreaseInMarketRiskVariable"):
                continue
            v = num(val)
            if v is None:
                continue
            v = abs(v) if code.startswith("dart_Increase") else -abs(v)
            desc = " ".join(t for c, x, _, t, _ in cells if x == ctx and "Description" in c)
            rate = re.findall(r"(\d+(?:\.\d+)?)\s*%", desc)
            dec = re.search(r'ADECIMAL="(-?\d+)"', attrs)
            unit = ADEC.get(dec.group(1)) if dec else None
            if not unit:
                u = re.findall(r"단위\s*[:：]?\s*(천원|백만원|억원|원)", flat(text[max(0, pos - 20000):pos])[-1500:])
                unit = u[-1] if u else None
            if rate and unit:
                return {"basis": basis, "value_raw": v, "rate_pct": float(rate[0]), "unit": unit, "sign_assumed": False,
                        "method": "XBRL", "currency": cur, "snippet": f"{code} | {ctx} | {val} | {desc[:300]}"}
    return None


def extract(text):
    """XBRL 태그로 먼저 읽고, 태그가 없으면 표 문장으로 읽는다."""
    got = extract_xbrl(text)
    if got:
        return got
    got = extract_table(text)
    if got:
        got["method"], got["currency"] = "표", "USD"
    return got


def extract_table(text):
    """환위험 민감도 표를 찾아 dict로. 연결 주석을 먼저 보고, 없으면 별도 주석."""
    # 목차 제목(<TITLE>)으로 구간을 잡는다. 본문 속 "연결재무제표 주석 참조" 같은 언급으로 잡으면
    # 사업의 내용이나 별도 주석을 연결로 잘못 읽는다(원문 대조 1차에서 발견).
    titles = [(m.start(), flat(m.group(1))) for m in re.finditer(r"<TITLE[^>]*>(.*?)</TITLE>", text, re.S | re.I)]
    def first(pat, after=-1):
        return next((p for p, t in titles if p > after and re.match(pat, t)), None)
    c0 = first(r"\d+\.\s*연결\s*재무제표\s*주석")
    s0 = first(r"\d+\.\s*재무제표\s*주석", c0 if c0 is not None else -1)
    regions = []
    if c0 is not None:
        regions.append(("연결", c0, first(r"\d+\.\s*재무제표\s*$", c0) or s0 or len(text)))
    if s0 is not None:
        regions.append(("별도", s0, first(r"(\d+\.\s*(배당|증권의\s*발행|기타\s*재무)|[IVX]+\.)", s0) or len(text)))
    if not regions:
        regions.append(("미확인", 0, len(text)))
    for basis, a, b in regions:
        seg = text[a:b]  # 반복마다 잘라 복사하면 수십 MB 문서에서 매우 느리다
        for m in re.finditer(r"<TABLE.*?</TABLE>", seg, re.S | re.I):
            ctx = flat(seg[max(0, m.start() - 1500):m.start()])[-700:]
            near = ctx[-400:]
            if "환율" not in near + flat(m.group(0))[:300] or not re.search(r"\d+(\.\d+)?\s*%", ctx + flat(m.group(0))[:300]):
                continue
            if not re.search(r"법인세|세전|손익|이익", near + flat(m.group(0))[:300]):
                continue
            rows = rows_of(m.group(0))
            got = parse_table(rows)
            if got is None:
                continue
            head = flat(m.group(0))[:300]
            head_rate = re.findall(r"(\d+(?:\.\d+)?)\s*%", head)
            near_rate = re.findall(r"(\d+(?:\.\d+)?)\s*%", near)
            rate = head_rate[0] if head_rate else (near_rate[-1] if near_rate else None)  # 표 머리글 우선, 없으면 표 바로 앞 문장
            unit = re.findall(r"단위\s*[:：]?\s*(천원|백만원|억원|원)", near + " " + head)
            if not rate or not unit:
                continue
            value, sign_assumed = got
            return {"basis": basis, "value_raw": value, "rate_pct": float(rate),
                    "unit": unit[-1], "sign_assumed": sign_assumed, "snippet": (near[-300:] + " || " + flat(m.group(0))[:600])}
    return None


def crisis_moves():
    led = pd.read_csv(ROOT / "reports" / "annual_range" / "ledger.csv").iloc[-1]
    return {k: (led[k] / led.spot - 1) * 100 for k in ("lo95", "hi95", "lo80", "hi80")}


def worst(x, lo, hi):
    return np.nanmin([x * lo, x * hi]) if pd.notna(x) else np.nan


def quarterly_beta(wide, fx):
    """분기 영업이익 전년동기 변화(억 원)를 분기 평균 환율 전년동기 변화율(%)에 회귀. HAC(시차 4)."""
    q = fx.resample("QE").mean()
    dfx = (q / q.shift(4) - 1) * 100
    dfx.index = pd.PeriodIndex(dfx.index, freq="Q")
    op = wide[wide["item"] == "op"].copy()
    long = []
    for r in op.itertuples():
        for qq, v in ((1, getattr(r, "_4")), (2, getattr(r, "_5")), (3, getattr(r, "_6")), (4, r.q4_3m)):
            long.append((r.corp_code, pd.Period(f"{r.year}Q{qq}"), v))
    s = pd.DataFrame(long, columns=["corp_code", "period", "op"]).dropna()
    out = {}
    for code, g in s.groupby("corp_code"):
        g = g.set_index("period").op.sort_index() / 1e8
        d = (g - g.shift(4)).dropna()
        d = d[(d.index >= pd.Period("2016Q1")) & (d.index <= pd.Period("2025Q4"))]
        x = dfx.reindex(d.index)
        ok = x.notna()
        if ok.sum() < 32:
            out[code] = (np.nan, np.nan, int(ok.sum()))
            continue
        fit = sm.OLS(d[ok].values, sm.add_constant(x[ok].values)).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
        out[code] = (fit.params[1], fit.bse[1], int(ok.sum()))
    return pd.DataFrame(out, index=["beta", "beta_se", "n_q"]).T


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t = pd.read_csv(DART / "targets_2025.csv", dtype={"corp_code": str, "stock_code": str, "rcept_no": str})
    acc = pd.read_csv(DART / "accounts_2025.csv", dtype={"corp_code": str}).set_index("corp_code")
    mv = crisis_moves()

    rec = []
    for r in t.itertuples():
        e = extract(read_main(DART / "raw" / f"{r.rcept_no}.zip")) if isinstance(r.rcept_no, str) else None
        rec.append({"corp_code": r.corp_code, **(e or {})})
    ex = pd.DataFrame(rec).set_index("corp_code")
    df = t.set_index("corp_code").join(ex).join(acc[["op", "pretax"]] / 1e8)
    df["s_per_1pct"] = df.value_raw * df.unit.map(UNIT) / df.rate_pct
    df["s_crisis"] = [worst(x, mv["lo95"], mv["hi95"]) for x in df.s_per_1pct]
    df["s_cons"] = [worst(x, mv["lo80"], mv["hi80"]) for x in df.s_per_1pct]
    df["s_crisis_pct"] = np.where(df.pretax > 0, df.s_crisis / df.pretax * 100, np.nan)

    wide = pd.read_csv(DART / "quarterly_wide.csv", dtype={"corp_code": str})
    wide.columns = [c if not c.isdigit() else int(c) for c in wide.columns]
    wide = wide.rename(columns={1: "_4", 2: "_5", 3: "_6", 4: "_7"})
    fx = series("exchange_rate/USD_KRW_processed.csv", "USD_KRW")
    df = df.join(quarterly_beta(wide, fx))
    df["b_crisis"] = [worst(x, mv["lo95"], mv["hi95"]) for x in df.beta]
    df["b_crisis_pct"] = np.where(df.op > 0, df.b_crisis / df.op * 100, np.nan)
    df.drop(columns=["snippet"]).to_csv(OUT / "company_table.csv", encoding="utf-8-sig")

    A, B = df[df.group == "A"], df[df.group == "B"]
    nA = int(A.s_per_1pct.notna().sum())
    rng = np.random.default_rng(2027)
    sample = A[A.s_per_1pct.notna()].iloc[sorted(rng.choice(nA, size=min(10, nA), replace=False))]
    with open(OUT / "verify_sample.md", "w", encoding="utf-8") as f:
        f.write("# 원문 대조용 무작위 10곳 (시드 2027)\n\n")
        for c, r in sample.iterrows():
            f.write(f"## {r.corp_name} ({c}, 접수번호 {r.rcept_no})\n\n- 추출({r.method}): {r.basis} · USD 상승 시 {r.value_raw:,.0f} {r.unit} · 변동률 {r.rate_pct:g}% · 부호 가정 {r.sign_assumed}\n- 원문 앞뒤: {r.snippet}\n\n")
    A[A.s_per_1pct.isna()][["corp_name", "rcept_no"]].to_csv(OUT / "extraction_failures.csv", encoding="utf-8-sig")

    ratio = A.s_crisis_pct.dropna()
    both = A.dropna(subset=["s_per_1pct", "beta"])
    fb = B.s_crisis_pct.dropna()
    verdict = {
        "1_추출": (nA, nA >= 80),
        "3_공시위기영향5%이상": (f"{int((ratio <= -5).sum())}/{len(ratio)}", (ratio <= -5).sum() * 2 >= len(ratio) and len(ratio) > 0),
        "4_|β|>|s|": (f"{int((both.beta.abs() > both.s_per_1pct.abs()).sum())}/{len(both)}",
                      (both.beta.abs() > both.s_per_1pct.abs()).sum() * 2 >= len(both) and len(both) > 0),
        "5_금융": (f"추출 {int(B.s_per_1pct.notna().sum())}/8, 5%미만 {int((fb > -5).sum())}/{len(fb)}",
                   B.s_per_1pct.notna().sum() >= 6 and (fb > -5).sum() >= 0.75 * len(fb)),
    }
    pd.Series({k: v[0] for k, v in verdict.items()}).to_csv(OUT / "verdict_values.csv", encoding="utf-8-sig")
    for k, (v, ok) in verdict.items():
        print(k, v, "통과" if ok else "미달")
    print("판정 2(원문 대조)는 verify_sample.md를 원문과 비교해 기록한다.")


if __name__ == "__main__":
    main()
