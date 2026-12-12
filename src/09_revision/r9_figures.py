"""원고 Figure 2(R3 월별 수준 gap)와 Figure 3(R4 포트폴리오 AR)를 투고용으로 다시 그린다 (사후(post hoc) 탐색 분석 그림).

- 그림 제목 없음 (캡션은 원고에 있음), sans-serif 8pt, 패널 라벨 A·B, 흑백, 폭 6.3 in.
- 1200 dpi TIFF (LZW 압축, 8비트 회색조). BEJEAP 저자 안내: line art 1200 dpi.
- 값은 이미 저장된 결과 파일을 그대로 쓴다: results/revision/R3a_monthly_gap.csv, R4c_daily_AR_jun_sep2023.csv (다시 추정하지 않음).
산출: results/revision/Figure2_R3_monthly_gap.tif, Figure3_R4_portfolio_AR.tif (+ 확인용 PNG 300 dpi)
실행: python -m src.09_revision.r9_figures
"""
from __future__ import annotations

import importlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

rv = importlib.import_module("src.09_revision.common")
DPI = 1200
W = 6.3
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8,
                     "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
EVENTS = ["2023-07-04", "2023-08-22", "2023-08-24"]


def label(ax, s):
    ax.text(-0.08, 1.02, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def save(fig, stem):
    png = rv.OUT / f"{stem}.png"
    fig.savefig(png, dpi=300)
    tmp = rv.OUT / f"{stem}_rgb.tif"
    fig.savefig(tmp, dpi=DPI, pil_kwargs={"compression": "tiff_lzw"})
    im = Image.open(tmp).convert("L")
    im.save(rv.OUT / f"{stem}.tif", compression="tiff_lzw", dpi=(DPI, DPI))
    tmp.unlink()
    plt.close(fig)
    return im.size


def fig2():
    t = pd.read_csv(rv.OUT / "R3a_monthly_gap.csv")
    fig, axes = plt.subplots(2, 1, figsize=(W, 4.4), sharex=True)
    for ax, (lab, g), pl, yl in zip(axes, t.groupby("outcome", sort=False), "AB", ["Log unit price gap", "Log landed volume gap"]):
        x = pd.PeriodIndex(g.month, freq="M").to_timestamp()
        ax.fill_between(x, g.ci95_lo, g.ci95_hi, color="0.82", lw=0, label="95% interval")
        ax.plot(x, g.gap_mean, color="black", lw=1.0, marker="o", ms=2.2, label="Mean gap, 116 series")
        ax.axhline(0, color="0.4", lw=0.5)
        ax.axvline(pd.Timestamp("2023-07-01"), color="0.25", ls="--", lw=0.7)
        ax.axvline(pd.Timestamp("2023-08-01"), color="0.25", ls=":", lw=0.9)
        ax.set_ylabel(yl)
        ax.spines[["top", "right"]].set_visible(False)
        label(ax, pl)
    axes[0].legend(frameon=False, loc="upper right", ncol=2)
    axes[1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.tight_layout(h_pad=1.2)
    return save(fig, "Figure2_R3_monthly_gap")


def fig3():
    d = pd.read_csv(rv.OUT / "R4c_daily_AR_jun_sep2023.csv", parse_dates=["date"])
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(W, 4.0), sharex=True)
    a1.bar(d.date, d.portfolio_ar, color="0.45", width=0.8)
    a1.set_ylabel("Daily abnormal return")
    a2.plot(d.date, d.cum_ar_from_jun1, color="black", lw=1.0)
    a2.set_ylabel("Cumulative abnormal return")
    for ax, pl in [(a1, "A"), (a2, "B")]:
        ax.axhline(0, color="0.4", lw=0.5)
        for e in EVENTS:
            ax.axvline(pd.Timestamp(e), color="0.25", ls="--", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        label(ax, pl)
    a2.xaxis.set_major_locator(mdates.MonthLocator())
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.tight_layout(h_pad=1.2)
    return save(fig, "Figure3_R4_portfolio_AR")


def main() -> None:
    print("Figure 2", fig2(), "px at", DPI, "dpi")
    print("Figure 3", fig3(), "px at", DPI, "dpi")


if __name__ == "__main__":
    main()
