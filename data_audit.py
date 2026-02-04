from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd


BASE_DIR = Path(r"c:\Users\xyd06\OneDrive\Desktop\mathmodel\2026数学建模美赛A题：数据集")
DATA_DIR = BASE_DIR / "2026美赛A题【锂电池数据】合集！"
OUT_DIR = Path(r"c:\Users\xyd06\OneDrive\Desktop\mathmodel\mathmodel\代码\smartphone_battery_v21\reports")


def _safe_read_csv(path: Path, **kwargs) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(str(path))
    try:
        return pd.read_csv(path, **kwargs)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin1", **kwargs)


def _describe_df(df: pd.DataFrame, head_n: int = 3) -> Dict:
    return {
        "rows": int(len(df)),
        "cols": int(len(df.columns)),
        "columns": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing": df.isna().sum().to_dict(),
        "head": df.head(head_n).to_dict(orient="list"),
    }


def _range_stats(series: pd.Series) -> Dict[str, float]:
    return {
        "min": float(series.min()),
        "max": float(series.max()),
        "mean": float(series.mean()),
    }


def _audit_state_table(df: pd.DataFrame) -> Dict:
    stats = {
        "rows": int(len(df)),
        "missing_any": int(df.isna().any(axis=1).sum()),
        "Q_full_Ah": _range_stats(df["Q_full_Ah"]),
        "SOH": _range_stats(df["SOH"]),
        "Q_eff_C": _range_stats(df["Q_eff_C"]),
    }
    return stats


def _audit_master_table(df: pd.DataFrame) -> Dict:
    key_cols = [
        "soc0",
        "temp_c",
        "I_obs_A",
        "P_total_uW",
        "duration_s_est",
        "dSOC_dt_est_per_s",
        "t_empty_h_est",
        "t_empty_s_est",
    ]
    stats = {"rows": int(len(df))}
    for c in key_cols:
        if c in df.columns:
            col = df[c]
            stats[c] = {
                "missing": int(col.isna().sum()),
                **_range_stats(col),
            }

    checks = {
        "soc0_out_of_0_1": int(((df["soc0"] < 0) | (df["soc0"] > 1)).sum()),
        "temp_c_out_of_-20_80": int(((df["temp_c"] < -20) | (df["temp_c"] > 80)).sum()),
        "I_obs_A_negative": int((df["I_obs_A"] < 0).sum()),
        "P_total_uW_negative": int((df["P_total_uW"] < 0).sum()),
    }

    avg_cols = [c for c in df.columns if c.endswith("_ENERGY_AVG_UWS")]
    ratio = None
    top5 = None
    if avg_cols:
        sum_avg = df[avg_cols].sum(axis=1)
        ratio = {
            "min": float((sum_avg / df["P_total_uW"]).min()),
            "mean": float((sum_avg / df["P_total_uW"]).mean()),
            "max": float((sum_avg / df["P_total_uW"]).max()),
            "count_cols": int(len(avg_cols)),
        }
        top5 = df[avg_cols].mean().sort_values(ascending=False).head(5).to_dict()

    return {
        "stats": stats,
        "checks": checks,
        "avg_energy_ratio": ratio,
        "avg_energy_top5": top5,
    }


def _audit_battery_log(df: pd.DataFrame) -> Dict:
    stats = {
        "rows": int(len(df)),
        "level_min": float(df["level"].min()),
        "level_max": float(df["level"].max()),
        "level_out_of_0_100": int(((df["level"] < 0) | (df["level"] > 100)).sum()),
    }
    return stats


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    files = {
        "variables_dict": DATA_DIR / "锂电池数据集：变量字典.csv",
        "battery_state_table": DATA_DIR / "MCM2026_battery_state_table.csv",
        "master_modeling_table": DATA_DIR / "MCM2026A题锂电池数据表：master_modeling_table.csv",
        "battery": DATA_DIR / "2026美赛A题锂电池数据集！" / "battery.csv",
        "bluetooth": DATA_DIR / "2026美赛A题锂电池数据集！" / "bluetooth.csv",
        "metadata": DATA_DIR / "2026美赛A题锂电池数据集！" / "metadata.csv",
        "articles": DATA_DIR / "2026美赛A题锂电池数据集！" / "articles.csv",
    }

    summary = {}

    for key, path in files.items():
        if key == "metadata":
            df = _safe_read_csv(path, header=None)
        else:
            df = _safe_read_csv(path)

        summary[key] = _describe_df(df)

    state = _safe_read_csv(files["battery_state_table"])
    master = _safe_read_csv(files["master_modeling_table"])
    battery = _safe_read_csv(files["battery"])

    audit = {
        "battery_state_table": _audit_state_table(state),
        "master_modeling_table": _audit_master_table(master),
        "battery_log": _audit_battery_log(battery),
    }

    report_path = OUT_DIR / "data_audit_report.md"
    json_path = OUT_DIR / "data_audit_report.json"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump({"summary": summary, "audit": audit}, f, ensure_ascii=False, indent=2)

    lines: List[str] = []
    lines.append("# 数据集审计报告\n")
    lines.append("## 文件概览\n")
    for key, info in summary.items():
        lines.append(f"- **{key}**: {info['rows']} 行 × {info['cols']} 列")
    lines.append("")

    lines.append("## 关键审计结果\n")
    bs = audit["battery_state_table"]
    lines.append("### battery_state_table\n")
    lines.append(f"- 行数: {bs['rows']}")
    lines.append(f"- 含缺失行数: {bs['missing_any']}")
    lines.append(f"- Q_full_Ah: {bs['Q_full_Ah']}")
    lines.append(f"- SOH: {bs['SOH']}")
    lines.append(f"- Q_eff_C: {bs['Q_eff_C']}")
    lines.append("")

    mt = audit["master_modeling_table"]
    lines.append("### master_modeling_table\n")
    lines.append(f"- 行数: {mt['stats']['rows']}")
    lines.append(f"- 检查: {mt['checks']}")
    lines.append(f"- avg 能耗组件列数: {mt['avg_energy_ratio']['count_cols'] if mt['avg_energy_ratio'] else 0}")
    lines.append(f"- sum(avg)/P_total_uW 比例: {mt['avg_energy_ratio']}")
    lines.append(f"- avg 组件 top5: {mt['avg_energy_top5']}")
    lines.append("")

    bl = audit["battery_log"]
    lines.append("### battery.csv\n")
    lines.append(f"- 行数: {bl['rows']}")
    lines.append(f"- level 范围: [{bl['level_min']}, {bl['level_max']}]")
    lines.append(f"- level 越界行数: {bl['level_out_of_0_100']}")
    lines.append("")

    report_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()