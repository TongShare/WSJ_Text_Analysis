"""公共 I/O、时间序列与配置。所有路径以命令行当前目录为准。"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

START_DATE = "1984-01-01"
REPORT_START = "2005-07-21"
END_DATE = "2025-02-28"
OOS_START = "2018-01-02"
CORPORA = ("all", "expect", "history")
DEFAULT_K = {"all": 6, "expect": 6, "history": 4}
BASE4 = ("cpi_diff", "ip_diff", "m2_diff", "rate3m_diff")
EXTENDED10 = BASE4 + ("rate10y_diff", "epu", "sp500", "vix", "wti", "gold")
CONTROL_FILES = {
    "cpi_diff": "CPI_diff_daily.csv", "ip_diff": "IP_diff_daily.csv",
    "m2_diff": "M2_diff_daily.csv", "rate3m_diff": "rate3m_diff_daily.csv",
    "rate10y_diff": "rate10y_diff_daily.csv", "epu": "EPU_daily.csv",
    "sp500": "SP500_daily.csv", "vix": "VIX.csv", "wti": "WTI.csv",
    "gold": "Gold_daily.csv",
}

def require_columns(df, columns, name):
    missing = set(columns) - set(df.columns)
    if missing:
        raise ValueError(f"{name}: 缺少列 {sorted(missing)}")

def read_csv(path, required=()):
    path = Path(path)
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = df.columns.str.strip().str.lower()
    require_columns(df, required, str(path))
    if "date" in df:
        df["date"] = pd.to_datetime(df["date"], errors="raise").dt.normalize()
    if "article_id" in df:
        df["article_id"] = df["article_id"].astype(str)
    return df

def write_csv(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(path)
    print(f"[输出] {path} ({len(df)} 行)")

def write_json(obj, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)

def load_fx(path, quote="usdcny"):
    df = read_csv(path, ("date", "close")).sort_values("date")
    if df["date"].duplicated().any():
        raise ValueError("汇率日期存在重复，请先核准交易日历。")
    p = pd.to_numeric(df["close"], errors="raise")
    if p.isna().any() or (p <= 0).any():
        raise ValueError("汇率收盘价必须为正数且无缺失。")
    direction = -1 if quote == "usdcny" else 1
    # 统一人民币升值为正；保留原始报价与转换后的人民币价值。
    df["log_rmb"] = direction * np.log(p)
    df["ret_1d"] = df["log_rmb"].diff()
    return df.reset_index(drop=True)

def forward_target(fx, horizon, aggregation="sum", scale=100.0):
    """t 日至 t+H 的正向收益；最后 H 日为空，保留真实可得日期。"""
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    result = fx[["date"]].copy()
    target = fx["log_rmb"].shift(-horizon) - fx["log_rmb"]
    if aggregation == "mean":
        target /= horizon
    result["y"] = target * scale
    result["available_date"] = fx["date"].shift(-horizon)
    return result

def align_news_dates(dates, calendar, mode="exact"):
    """exact: 仅交易日；next: 周末/休市公告映射到下个交易日。"""
    dates = pd.Series(pd.to_datetime(dates)).reset_index(drop=True)
    cal = pd.DatetimeIndex(calendar).sort_values().unique()
    pos = cal.searchsorted(dates, side="left")
    matched = pd.Series(pd.NaT, index=dates.index, dtype="datetime64[ns]")
    ok = pos < len(cal)
    matched.loc[ok] = cal.take(pos[ok]).to_numpy()
    if mode == "exact":
        matched = matched.where(matched.eq(dates))
    return matched

def metrics(y, pred, bench):
    y, pred, bench = map(lambda x: np.asarray(x, dtype=float), (y, pred, bench))
    ok = np.isfinite(y) & np.isfinite(pred) & np.isfinite(bench)
    y, pred, bench = y[ok], pred[ok], bench[ok]
    if not len(y):
        return dict(N_test=0, R2_model_vs_bench=np.nan, relative_RMSE=np.nan)
    sse = np.sum((y-pred)**2); ssb = np.sum((y-bench)**2)
    return dict(N_test=len(y),
                R2_model_vs_bench=float(1-sse/ssb) if ssb>0 else np.nan,
                relative_RMSE=float(np.sqrt(sse/ssb)) if ssb>0 else np.nan)

def read_controls(path, control_set, individual_dir=None):
    names = {"base4": BASE4, "extended10": EXTENDED10}[control_set]
    if individual_dir:
        series = []
        for name in names:
            f = Path(individual_dir)/CONTROL_FILES[name]
            d = read_csv(f, ("date", "close")).sort_values("date")
            x = pd.to_numeric(d["close"], errors="raise")
            # 计算 VIX 和 WTI 的对数差分。
            if name in ("wti", "vix"):
                x = np.log(x.where(x>0)).diff()
            if d["date"].duplicated().any():
                raise ValueError(f"{f}: 日期重复")
            series.append(d.assign(**{name:x})[["date",name]].set_index("date"))
        df = pd.concat(series, axis=1).sort_index().reset_index()
    else:
        df = read_csv(path, ("date", *names)).sort_values("date")
        if df["date"].duplicated().any():
            raise ValueError("控制变量发布日期重复，请先核对")
    return df, list(names)
