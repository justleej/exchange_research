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
# "달러"만 있으면 홍콩·싱가포르·파키스탄 달러도 걸린다. 칸 전체가 "달러(화)"일 때만 미국 달러로 본다
USD = re.compile(r"USD|US\$|U\.S\.D|미국\s*달러|미화|미달러|^\s*달러화?\s*$")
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
    """USD 행(또는 USD 열)에서 환율 상승 시 값. (값, 부호 가정 여부, 통화) 또는 None.
    USD가 없고 세전이익·합계 행만 있으면 그 값을 통화 합계로 쓴다(계획서: 합계만 공시하면 합계를 쓰고 표시)."""
    header = next((r for r in rows if any("상승" in c or "하락" in c or "증가" in c or "감소" in c or "강세" in c for c in r)), [])
    up_col = next((i for i, c in enumerate(header) if "상승" in c or "증가" in c or "강세" in c), None)

    def pick_row(r):
        vals = [(i, num(c)) for i, c in enumerate(r) if i > 0 and num(c) is not None]
        if not vals:
            return None
        if up_col is not None and len(header) == len(r):
            hit = [v for i, v in vals if i == up_col]
            if hit:
                return hit[0], False
        return vals[0][1], up_col is None

    # 가로세로 표: 열 머리가 외화(미국달러화…), 행이 자회사 기능통화, 맨 아래 합계 행(롯데케미칼).
    # 이때 "달러화" 행은 달러를 쓰는 자회사라 미국 달러 영향이 아니다. 병합 칸 때문에 열은 오른쪽 끝에서 맞춘다.
    for h in rows:
        js = [j for j, c in enumerate(h) if USD.search(c) and not re.search(r"상승|하락|증가|감소", c[:2])]
        if js and len(h) > 2:
            for r2 in rows:
                if r2 and re.search(r"합\s*계", r2[0]):
                    k = len(r2) - (len(h) - js[0])
                    if 0 < k < len(r2) and num(r2[k]) is not None:
                        return num(r2[k]), False, "USD"
            break
    for r in rows:
        if r and USD.search(r[0]):
            got = pick_row(r)
            if got:
                return (*got, "USD")
    # 전치형: 열에 통화, 행에 상승/하락
    for r in rows:
        js = [i for i, c in enumerate(r) if USD.search(c)]
        if js:
            j = js[0]
            for r2 in rows:
                if r2 and ("상승" in r2[0] or "증가" in r2[0] or "강세" in r2[0]) and len(r2) == len(r) and num(r2[j]) is not None:
                    return num(r2[j]), False, "USD"
    for r in rows:
        if r and re.search(r"합\s*계|세전|법인세|순이익|손익", r[0]) and not re.search(r"자산|부채", r[0]):
            got = pick_row(r)
            if got:
                return (*got, "합계")
    return None


CELL = re.compile(r'<(TE|TD)\b([^>]*ACODE="([^"]+)"[^>]*)>(.*?)</\1>', re.S | re.I)
ADEC = {"-8": "억원", "-6": "백만원", "-3": "천원", "0": "원"}
FOR_UP = ("dart_IncreaseInProfitDueToIncreaseInMarketRiskVariable", "dart_DecreaseInProfitDueToIncreaseInMarketRiskVariable")
UNIT_RE = r"단위\s*[:：]?\s*(천원|백만원|억원|원)"
RATE_RE = r"(?:환율|통화)[^%]{0,40}?(\d+(?:\.\d+)?)\s*%|(\d+(?:\.\d+)?)\s*%\s*(?:변동|상승|하락|강세|약세)"


def kind_of(ctx):
    if "USDMember" in ctx:
        return "USD"
    if ctx.endswith("CurrencyRiskMember"):
        return "합계"
    if "CurrencyRisk" in ctx and re.search(r"Financial(Assets|Liabilities)CategoryMember", ctx):
        return "자산부채"
    return None


def note_regions(text):
    """[(연결|별도, 시작, 끝)]. 목차 제목으로 주석 구간을 잡는다."""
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
        regions.append(("별도", s0, first(r"(\d+\.\s*(배당에\s*관한|증권의\s*발행|기타\s*재무에\s*관한)|[IVX]+\.)", s0) or len(text)))  # "22. 배당금" 같은 주석 제목에서 끊지 않는다
    return regions


def extract_xbrl(text, want):
    """2025 보고서 주석의 XBRL 태그로 환위험 민감도를 읽는다.
    태그: dart_Increase/DecreaseInProfitDueToIncreaseInMarketRiskVariable (환율 상승 시 이익 증가/감소).
    순서: 연결 USD → 연결 통화 합계 → 연결 금융자산+금융부채 합 → 별도 같은 순서."""
    cells, seen = [], set()
    for m in CELL.finditer(text):
        attrs, code = m.group(2), m.group(3)
        ctx = re.search(r'ACONTEXT="([^"]+)"', attrs)
        if not ctx or not ctx.group(1).startswith("CFY2025") or not kind_of(ctx.group(1)):
            continue
        if (code, ctx.group(1)) in seen and code in FOR_UP:
            continue  # 같은 값이 표에 두 번 나오는 경우
        seen.add((code, ctx.group(1)))
        cells.append((code, ctx.group(1), attrs, flat(m.group(4)), m.start()))

    def rate_unit(ctx, attrs, pos):
        before = flat(text[max(0, pos - 40000):pos])[-2500:]
        desc = " ".join(t for c, x, _, t, _ in cells if x == ctx and "Description" in c)
        r = re.findall(r"(\d+(?:\.\d+)?)\s*%", desc)
        rate = float(r[0]) if r else None
        if rate is None:
            pr = [num(t) for c, x, _, t, _ in cells if x == ctx and "PercentageOfReasonablyPossible" in c]
            pr = [v for v in pr if v]
            rate = (pr[0] * 100 if pr[0] < 1 else pr[0]) if pr else None
        u = re.findall(UNIT_RE, before)  # 표에 적힌 단위가 우선. ADECIMAL은 반올림 자릿수라 표시 단위와 다를 수 있다
        dec = re.search(r'ADECIMAL="(-?\d+)"', attrs)
        unit = u[-1] if u else (ADEC.get(dec.group(1)) if dec else None)
        return rate, unit, desc

    # 연결/별도는 태그가 아니라 위치로 정한다: 별도 주석 값에도 ConsolidatedMember가 붙은 보고서가 있다(DL 등)
    regions = note_regions(text)
    def basis_of(pos):
        return next((bs for bs, a, b in regions if a <= pos < b), None)
    for basis in (want,):
        for kind in ("USD", "합계", "자산부채"):
            hit = [c for c in cells if basis_of(c[4]) == basis and kind_of(c[1]) == kind and c[0] in FOR_UP and num(c[3]) is not None]
            if not hit:
                continue
            if kind != "자산부채":
                hit = [c for c in hit if c[1] == hit[0][1]]  # 다른 맥락(다른 표)의 USD 값까지 더하지 않는다
            # 같은 맥락의 '상승 시 증가'와 '상승 시 감소'가 함께 있으면 순효과(효성티앤씨: 증가 0, 감소 39,206)
            v = sum(abs(num(val)) if code.startswith("dart_Increase") else -abs(num(val)) for code, _, _, val, _ in hit)
            code, ctx, attrs, val, pos = hit[0]
            rate, unit, desc = rate_unit(ctx, attrs, pos)
            if rate is None:
                near_desc = " ".join(t for c, x, _, t, p in cells if "Description" in c and basis_of(p) == basis and 0 <= pos - p < 20000)
                hits = [g1 or g2 for g1, g2 in re.findall(RATE_RE, near_desc)]
                rate = float(hits[-1]) if hits else None
            if rate is None:
                hits = [g1 or g2 for g1, g2 in re.findall(RATE_RE, flat(text[max(0, pos - 40000):pos])[-1500:])]
                rate = float(hits[-1]) if hits else None
            if rate and unit:
                return {"basis": basis, "value_raw": v, "rate_pct": rate, "unit": unit, "sign_assumed": False,
                        "method": "XBRL", "currency": "합계" if kind == "자산부채" else kind,
                        "snippet": f"{kind} | {code} | {ctx} | {val} | {desc[:300]}"}
    return None


def extract(text):
    """연결 기준을 먼저: XBRL 태그 → 표 문장, 없으면 별도 기준 같은 순서."""
    for want in ("연결", "별도"):
        got = extract_xbrl(text, want)
        if got:
            return got
        got = extract_table(text, want)
        if got:
            got["method"] = "표"
            return got
    return None


def extract_table(text, want):
    """환위험 민감도 표를 찾아 dict로. 연결 주석을 먼저 보고, 없으면 별도 주석."""
    regions = [r for r in note_regions(text) if r[0] == want] or ([("미확인", 0, len(text))] if want == "별도" and not note_regions(text) else [])
    for basis, a, b in regions:
        seg = text[a:b]  # 반복마다 잘라 복사하면 수십 MB 문서에서 매우 느리다
        tables = list(re.finditer(r"<TABLE.*?</TABLE>", seg, re.S | re.I))
        for k, m in enumerate(tables):
            ctx = flat(seg[max(0, m.start() - 1500):m.start()])[-700:]
            near = ctx[-400:]
            body = m.group(0)
            if len(rows_of(body)) <= 1 and k + 1 < len(tables):  # "(단위: 백만원)"만 든 표 다음에 본표가 따로 온다
                body = body + tables[k + 1].group(0)
            head = flat(body)[:300]
            if "환율" not in near + head:  # 변동률(%, 소수)이 있는지는 아래 rate에서 따진다
                continue
            if not re.search(r"법인세|세전|손익|이익", near + head):
                continue
            if "이자율" in head and not re.search(r"환율|환위험|외환|외화", head):
                continue  # 앞 문단의 '환율'만 보고 이자율 표를 집지 않는다(한국전력)
            rows = [r for r in rows_of(body) if len(r) > 1 or (r and not re.search("단위", r[0]))]
            got = parse_table(rows)
            if got is None:
                continue
            # 변동률은 "환율 10% 변동", "10% 상승시"처럼 환율 변동을 말하는 % 만 쓴다. 아무 % 나 쓰면 지분율(58.09%)을 집는다(아시아나항공)
            head_rate = [g1 or g2 for g1, g2 in re.findall(RATE_RE, head)]
            near_rate = [g1 or g2 for g1, g2 in re.findall(RATE_RE, near[-300:])]
            rate = head_rate[0] if head_rate else (near_rate[-1] if near_rate else None)  # 표 머리글 우선, 없으면 표 바로 앞 문장
            if rate is None:  # "발생가능한 증가율 0.10"처럼 소수로 적은 표(아시아나항공). 첫 값이 환위험 열
                frac = re.findall(r"(?:증가율|변동률|변동폭)[^\d]{0,20}(0\.\d+)", head)
                rate = str(float(frac[0]) * 100) if frac else None
            unit = re.findall(UNIT_RE, near + " " + head)
            if not rate or not unit:
                continue
            value, sign_assumed, cur = got
            return {"basis": basis, "value_raw": value, "rate_pct": float(rate), "currency": cur,
                    "unit": unit[-1], "sign_assumed": sign_assumed, "snippet": (near[-300:] + " || " + flat(body)[:600])}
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
            f.write(f"## {r.corp_name} ({c}, 접수번호 {r.rcept_no})\n\n- 추출({r.method}): {r.basis} · {r.currency} · 환율 상승 시 {r.value_raw:,.0f} {r.unit} · 변동률 {r.rate_pct:g}% · 부호 가정 {r.sign_assumed}\n- 원문 앞뒤: {r.snippet}\n\n")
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
