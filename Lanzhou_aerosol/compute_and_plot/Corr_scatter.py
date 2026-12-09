from pathlib import Path
import re

import numpy as np
import pandas as pd
import scipy.stats as stats
import matplotlib.pyplot as plt


# ==================================================
# 1. 参数设置
# ==================================================
MERGED_FILE = Path(
    r"D:\Coding\Data\Lanzhou_chemical\INP+ns+phys+chem.csv"
)
SOURCE_FILE = Path(
    r"D:\Coding\Data\Lanzhou_chemical"
    r"\PMF Processed (SigOnly)\source_contrib_clean.csv"
)

OUTPUT_DIR = Path(
    r"D:\Coding\Data\Lanzhou_chemical\INP_Correlation_Scatter"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 默认只绘制 -30 ℃；需要多个温度时，可以改为 [-20, -25, -30, -35]
TARGET_TEMPS = [-20, -25, -30, -35]

# 时间筛选
time_start = pd.to_datetime("2025-09-11 00:00:00")
time_end = pd.to_datetime("2025-09-17 23:59:59")

# 只绘制冬季时，可改为 ["Winter"]
SEASON_LIST = ["Autumn"]

ELEMENT_LIST = [
    "Mineral dust",
    "Vehicle emissions",
    "Secondary formation",
    "OC(thermal)",
    "EC(thermal)",
    "OC(optical)",
    "EC(optical)",
    "Ca2+",
    "Mg2+",
    "K+",
    "NH4+",
    "Na+",
    "SO42-",
    "NO3-",
    "Cl-",
    "NH3",
    "HNO3",
    "SO2",
    "HNO2",
    "HCl",
    "Pb",
    "Se",
    "Hg",
    "Cr",
    "Cd",
    "Zn", "Cu", "Ni", "Fe", "Mn", "Ti", "Sb", "Sn", "V", "Ba", "As",
    "Ca", "K", "Co", "Mo", "Ag", "Sc", "Tl", "Pd", "Br", "Te", "Ga", "Cs", "Si", "Au", "Al", "Nb",
    "PM2.5", "PM10", "NO2", "AQI", "CO", "O3",
    "N_10-500nm", "N_10-1000nm", "N_500-2500nm", "N_1000-2500nm",
    "N_10-300nm",
    "N_500-1000nm", "N_1000-1500nm", "N_1500-2000nm", "N_2000-2500nm",
]

INP_COL = "N_INP(#/L)"   # 可改为 "n_s(#/m2)"
LOG_TAG = 0              # 0：原始数据；1：log10 转换

DPI = 300


# ==================================================
# 2. 绘图格式
# ==================================================
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "stix"

col_mapping = {
    "NH4+": r"NH$_4^+$",
    "SO42-": r"SO$_4^{2-}$",
    "NO3-": r"NO$_3^-$",
    "Cl-": r"Cl$^-$",
    "NH3": r"NH$_3$",
    "HNO3": r"HNO$_3$",
    "SO2": r"SO$_2$",
    "HNO2": r"HNO$_2$",
    "HCl": r"HCl",
    # "OC(optical)": "OC",
    # "EC(optical)": "EC",
    "N_10-300nm": r"N$_{10-300\,nm}$",
    "N_10-500nm": r"N$_{10-500\,nm}$",
    "N_10-1000nm": r"N$_{10-1000\,nm}$",
    "N_100-300nm": r"N$_{100-300\,nm}$",
    "N_500-1000nm": r"N$_{500-1000\,nm}$",
    "N_1000-1500nm": r"N$_{1000-1500\,nm}$",
    "N_1500-2500nm": r"N$_{1500-2500\,nm}$",
    "N_2000-2500nm": r"N$_{2000-2500\,nm}$",
}

inp_mapping = {
    "N_INP(#/L)": r"INP concentration (# L$^{-1}$)",
    "n_s(#/m2)": r"$n_s$ (# m$^{-2}$)",
}


# ==================================================
# 3. 读取与合并数据
# ==================================================
df_merged = pd.read_csv(MERGED_FILE)
df_source = pd.read_csv(SOURCE_FILE)

df_merged["Time"] = pd.to_datetime(df_merged["Time"], errors="coerce")
df_source["Time"] = pd.to_datetime(df_source["Time"], errors="coerce")

# merge_asof 不允许匹配键存在缺失值
df_merged = df_merged.dropna(subset=["Time"])
df_source = df_source.dropna(subset=["Time"])

df_merged = pd.merge_asof(
    df_merged.sort_values("Time"),
    df_source.sort_values("Time"),
    on="Time",
    direction="nearest",
    tolerance=pd.Timedelta("30min"),
    # 若存在同名列，保留左表原列名
    suffixes=("", "_source"),
)

df_merged = df_merged.loc[
    (df_merged["Time"] >= time_start)
    & (df_merged["Time"] <= time_end)
].copy()

required_cols = ["Season", "T_a(degC)", INP_COL]
missing_cols = [col for col in required_cols if col not in df_merged.columns]
if missing_cols:
    raise ValueError(f"缺少必要的数据列：{missing_cols}")

df_merged["T_a(degC)"] = pd.to_numeric(df_merged["T_a(degC)"], errors="coerce")
df_merged["Season"] = df_merged["Season"].astype("string").str.strip()


# ==================================================
# 4. 获取有效数据并计算 Pearson 相关
# ==================================================
def calculate_corr_cell(df, temp, element, log_tag):
    """
    返回：
        x, y        : 实际参与计算和绘图的数据（已剔除未检出值）
        r, p        : Pearson 相关系数及其 p 值（不满足条件时为 NaN）
        n           : 参与计算的样本数
        n_total     : 剔除无效值之前的成对样本数（两列都非缺失）
        n_removed   : 因未检出（元素 ≤ 0）或 INP ≤ 0 被剔除的样本数
        status      : 数据状态
    """
    df_temp = df.loc[
        df["T_a(degC)"].eq(temp),
        [element, INP_COL],
    ].copy()

    # 转换为数值，剔除占位值、无穷值和缺失值
    df_temp = df_temp.apply(pd.to_numeric, errors="coerce")
    df_temp = df_temp.replace([-999, np.inf, -np.inf], np.nan)
    df_temp = df_temp.dropna(subset=[element, INP_COL])

    n_total = len(df_temp)

    # 剔除未检出样本（元素 ≤ 0）；同时剔除 INP ≤ 0（无法用于对数坐标）
    df_temp = df_temp.loc[(df_temp[element] > 0) & (df_temp[INP_COL] > 0)]

    n_removed = n_total - len(df_temp)

    x = df_temp[element].to_numpy(dtype=float)
    y = df_temp[INP_COL].to_numpy(dtype=float)

    if log_tag:
        x = np.log10(x)
        y = np.log10(y)

    n = len(x)
    r, p = np.nan, np.nan

    # 沿用原代码：至少需要 3 个有效样本
    if n < 3:
        status = "Insufficient samples"
    # 剔除之后，若任一变量恒定，则不计算相关系数
    elif np.unique(x).size < 2 or np.unique(y).size < 2:
        status = "Constant data"
    else:
        r, p = stats.pearsonr(x, y)
        status = "OK"

    return x, y, r, p, n, n_total, n_removed, status


def get_significance_star(p):
    """与原代码保持相同的显著性标记规则。"""
    if not np.isfinite(p):
        return ""
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def safe_filename(text):
    """替换 Windows 文件名中的非法字符。"""
    return re.sub(r'[<>:"/\\|?*]', "_", str(text))


# ==================================================
# 5. 绘制单张散点图
# ==================================================
def plot_corr_scatter(df, temp, season, element, log_tag):
    x, y, r, p, n, n_total, n_removed, status = calculate_corr_cell(
        df, temp, element, log_tag
    )

    base_result = {
        "Temperature": temp,
        "Season": season,
        "Element": element,
        "INP_COL": INP_COL,
        "LOG_TAG": log_tag,
        "r": r,
        "p": p,
        "Significance": "",
        "n": n,
        "n_total_pairs": n_total,
        "n_removed_nondetect_or_invalid": n_removed,
        "Status": status,
        "Figure": "",
    }

    # 不满足条件的数据不绘图，只在统计表中记录
    if status != "OK":
        print(
            f"跳过绘图：T={temp:g}, {season}, {element} | "
            f"n={n}, status={status}"
        )
        return base_result

    star = get_significance_star(p)

    fig, ax = plt.subplots(figsize=(5.6, 4.8))

    ax.scatter(
        x,
        y,
        s=42,
        color="#377EB8",
        alpha=0.75,
        edgecolors="white",
        linewidths=0.5,
    )

    # 坐标轴标签
    xlabel = col_mapping.get(element, element)
    ylabel = inp_mapping.get(INP_COL, INP_COL)

    if log_tag:
        xlabel = f"log10({xlabel})"
        ylabel = f"log10({ylabel})"
    else:
        # 数据已为正值，使用对数坐标
        ax.set_xscale("log")
        ax.set_yscale("log")

    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(f"{season} | T = {temp:g} °C", fontsize=14, pad=12)

    # 右上角标注，位置使用坐标轴比例，避免随数据范围变化
    annotation = f"Pearson r = {r:.2f}{star}\nn = {n}"
    ax.text(
        0.97,
        0.97,
        annotation,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=12,
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "white",
            "edgecolor": "0.75",
            "alpha": 0.9,
        },
        zorder=5,
    )

    ax.tick_params(axis="both", labelsize=11, direction="in")
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.25)
    ax.set_axisbelow(True)
    ax.margins(x=0.08, y=0.12)

    fig.tight_layout()

    # 每个温度、季节分别存入子文件夹
    save_dir = OUTPUT_DIR / f"T_{temp:g}C" / season
    save_dir.mkdir(parents=True, exist_ok=True)

    filename = (
        f"{safe_filename(element)}"
        f"_vs_{safe_filename(INP_COL)}"
        f"_log{log_tag}.png"
    )
    output_path = save_dir / filename

    try:
        fig.savefig(output_path, dpi=DPI, bbox_inches="tight")
    finally:
        plt.close(fig)

    print(
        f"已保存：{output_path.name} | "
        f"T={temp:g}, {season}, n={n}（总成对样本 {n_total}，剔除 {n_removed}）"
    )
    print(f"Pearson r = {r:.4f}, p = {p:.4e}, significance = {star}")

    base_result["Significance"] = star
    base_result["Figure"] = str(output_path)
    return base_result


# ==================================================
# 6. 批量绘图并保存统计结果
# ==================================================
results = []

for temp in TARGET_TEMPS:
    for season in SEASON_LIST:
        df_season = df_merged.loc[df_merged["Season"].eq(season)]

        for element in ELEMENT_LIST:
            if element not in df_merged.columns:
                print(f"跳过：数据中不存在列 {element}")
                continue

            result = plot_corr_scatter(
                df=df_season,
                temp=temp,
                season=season,
                element=element,
                log_tag=LOG_TAG,
            )
            results.append(result)

df_result = pd.DataFrame(results)

output_filename = OUTPUT_DIR / "Pearson_Scatter_Statistics.csv"
df_result.to_csv(output_filename, index=False, encoding="utf-8-sig")

print(f"\n散点图保存目录：{OUTPUT_DIR}")
print(f"相关统计结果：{output_filename}")