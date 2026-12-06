"""OpenDART 수집: 대상 회사 선정, 2025 사업보고서 원문, 2015~2025 분기 주요계정.

python data/process_scripts/fetch_dart.py
판정 기준: docs/analysis_plan_dart_fx_sensitivity.md
응답은 data/dart/cache/, 원문은 data/dart/raw/에 저장해 다시 실행해도 같은 호출을 반복하지 않는다(둘 다 git 제외).
"""
import hashlib
import json
import os
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "dart"
CACHE, RAW = OUT / "cache", OUT / "raw"
API = "https://opendart.fss.or.kr/api/"
load_dotenv(ROOT / ".env")
KEY = os.environ.get("DART_API_KEY", "")

N_TARGET = 100
# 같은 이름의 옛 법인(상장폐지)이 있어 고유번호로 고정한다
FIN = {"00688996": "KB금융", "00382199": "신한지주", "00547583": "하나금융지주", "01350869": "우리금융지주",
       "00149646": "기업은행", "00126256": "삼성생명", "00139214": "삼성화재해상보험", "00111722": "미래에셋증권"}
REPRT = {"11013": 1, "11012": 2, "11014": 3, "11011": 4}  # 1분기, 반기, 3분기, 사업보고서


def get(api, **params):
    """JSON API 호출. 정상(000)과 자료 없음(013)만 캐시한다."""
    tag = hashlib.md5(json.dumps([api, params], sort_keys=True).encode()).hexdigest()
    f = CACHE / f"{api.split('.')[0]}_{tag}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    for _ in range(3):
        try:
            j = requests.get(API + api, params={"crtfc_key": KEY, **params}, timeout=60).json()
            break
        except (requests.RequestException, ValueError):
            time.sleep(3)
    else:
        raise RuntimeError(f"{api} 호출 실패")
    if j.get("status") == "020":
        raise RuntimeError("OpenDART 일일 호출 한도 초과: 내일 다시 실행")
    if j.get("status") in ("000", "013"):
        f.write_text(json.dumps(j, ensure_ascii=False), encoding="utf-8")
    time.sleep(0.15)
    return j


def multi_accounts(codes, year, reprt):
    rows = []
    for i in range(0, len(codes), 100):
        j = get("fnlttMultiAcnt.json", corp_code=",".join(codes[i:i + 100]), bsns_year=str(year), reprt_code=reprt)
        rows += j.get("list", [])
    return pd.DataFrame(rows)


def amount(s):
    s = str(s).replace(",", "").strip()
    return float(s) if s not in ("", "-", "nan", "None") else None


def pick(df, names, col="thstrm_amount"):
    """연결(CFS) 계정 값만, 회사별로 첫 번째 일치 계정."""
    d = df[(df.fs_div == "CFS") & df.account_nm.str.replace(" ", "").isin([n.replace(" ", "") for n in names])]
    return d.drop_duplicates("corp_code").set_index("corp_code")[col].map(amount)


def report_2025(code):
    """사업보고서 (2025.12) 접수번호. 정정본이 있으면 가장 늦은 것."""
    j = get("list.json", corp_code=code, bgn_de="20260101", end_de="20261231", pblntf_detail_ty="A001", page_count="100")
    # [첨부정정]·[첨부추가]는 첨부서류만 다시 낸 것이라 본문(재무제표 주석)이 없다
    hits = [x for x in j.get("list", []) if "(2025.12)" in x["report_nm"] and "[첨부" not in x["report_nm"]]
    return max(hits, key=lambda x: x["rcept_no"])["rcept_no"] if hits else None


def document(rcept_no):
    f = RAW / f"{rcept_no}.zip"
    if not f.exists():
        r = requests.get(API + "document.xml", params={"crtfc_key": KEY, "rcept_no": rcept_no}, timeout=180)
        if not r.content.startswith(b"PK"):
            raise RuntimeError(f"{rcept_no} 원문을 받지 못했다: {r.content[:200]!r}")
        f.write_bytes(r.content)
        time.sleep(0.3)
    return f


def select_targets(corps):
    """2025 연결 매출 상위, 금융(KSIC 64~66)·지주회사 제외 100곳 + 금융 8곳."""
    acc = multi_accounts(corps.corp_code.tolist(), 2025, "11011")
    sales = pick(acc, ["매출액", "수익(매출액)", "영업수익"]).dropna()
    uni = corps.set_index("corp_code").join(sales.rename("sales_2025"), how="inner").sort_values("sales_2025", ascending=False)
    uni.to_csv(OUT / "universe_2025.csv", encoding="utf-8-sig")
    chosen, skipped = [], []
    for code, r in uni.iterrows():
        info = get("company.json", corp_code=code)
        ksic = str(info.get("induty_code", ""))
        holding = ksic.startswith("64992") or "홀딩스" in r.corp_name or "지주" in r.corp_name
        if ksic[:2] in ("64", "65", "66") or holding:
            skipped.append((code, r.corp_name, ksic, "금융" if not holding else "지주회사"))
            continue
        chosen.append((code, r.corp_name, r.stock_code, ksic, r.sales_2025, "A"))
        if len(chosen) == N_TARGET:
            break
    for code, n in FIN.items():
        m = corps[corps.corp_code == code].iloc[0]
        assert m.corp_name == n, (code, m.corp_name)
        chosen.append((m.corp_code, n, m.stock_code, str(get("company.json", corp_code=m.corp_code).get("induty_code", "")),
                       uni.sales_2025.get(m.corp_code), "B"))
    t = pd.DataFrame(chosen, columns=["corp_code", "corp_name", "stock_code", "ksic", "sales_2025", "group"])
    pd.DataFrame(skipped, columns=["corp_code", "corp_name", "ksic", "reason"]).to_csv(OUT / "excluded_above_cutoff.csv", index=False, encoding="utf-8-sig")
    return t


def quarterly(codes):
    """2015~2025 분기 연결 영업이익·매출. 분기·반기 보고서는 3개월 값(thstrm_amount), 4분기는 연간 - 1~3분기."""
    rows = []
    for y in range(2015, 2026):
        for rc, q in REPRT.items():
            df = multi_accounts(codes, y, rc)
            if df.empty:
                continue
            for nm, key in (("영업이익", "op"), ("매출액", "sales"), ("법인세차감전 순이익", "pretax")):
                s = pick(df, [nm])
                rows += [(c, y, q, key, v) for c, v in s.items()]
    d = pd.DataFrame(rows, columns=["corp_code", "year", "q", "item", "value"])
    w = d.pivot_table(index=["corp_code", "item", "year"], columns="q", values="value").reset_index()
    w["q4_3m"] = w[4] - w[[1, 2, 3]].sum(axis=1, min_count=3)
    return d, w


def main():
    assert KEY, ".env에 DART_API_KEY가 없다"
    for p in (CACHE, RAW):
        p.mkdir(parents=True, exist_ok=True)
    corps = pd.read_csv(OUT / "corp_codes.csv", dtype=str)
    targets = select_targets(corps)
    targets["rcept_no"] = targets.corp_code.map(report_2025)
    for r in targets.dropna(subset=["rcept_no"]).itertuples():
        document(r.rcept_no)
    targets.to_csv(OUT / "targets_2025.csv", index=False, encoding="utf-8-sig")
    print(f"대상 {len(targets)}곳, 2025 사업보고서 있음 {targets.rcept_no.notna().sum()}곳")

    acc = multi_accounts(targets.corp_code.tolist(), 2025, "11011")
    fin = pd.DataFrame({"sales": pick(acc, ["매출액", "수익(매출액)", "영업수익"]), "op": pick(acc, ["영업이익"]),
                        "pretax": pick(acc, ["법인세차감전 순이익", "법인세비용차감전순이익"])})
    fin.to_csv(OUT / "accounts_2025.csv", encoding="utf-8-sig")
    long, wide = quarterly(targets[targets.group == "A"].corp_code.tolist())
    long.to_csv(OUT / "quarterly_raw.csv", index=False, encoding="utf-8-sig")
    wide.to_csv(OUT / "quarterly_wide.csv", index=False, encoding="utf-8-sig")
    print(f"분기 자료 {long.corp_code.nunique()}곳, {len(long)}행")


if __name__ == "__main__":
    main()
