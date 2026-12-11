"""08_export: 논문용 표 1–5와 그림 1–3 (TASK_08). 영문 제목·주석을 달아 config paths.paper_out에 CSV·LaTeX·PNG·PDF로 쓴다.

숫자는 확인 단계 산출(06_confirm, config paths.confirm_out), 강건성 산출(07_robust, paths.robust_out)과
공용 로더(load·load_confirm)로 읽은 패널에서만 가져온다. 새 추정은 하지 않는다 (그림 3의 일별 CAR 경로는 06 사건연구와 같은
시장모형으로 다시 계산하고, [−1,+1]·[0,+5] 합이 T25와 같은지 확인한다).
  표 1 T1_descriptives      기술통계 (발견 2019–2022 / 확인 2023–2025)
  표 2 T2_verdicts          가설별 판정 요약 (T32)
  표 3 T3_H1_H4_main        H1·H4 주 결과 (T21, T22)
  표 4 T4_event_study       사건연구 (T25, T46)
  표 5 T5_robustness        강건성 요약 (T49)
  그림 1 F1_attention_timeseries, 그림 2 F2_H4_equivalence, 그림 3 F3_event_CAR
제목·주석은 LaTeX 표(caption·note), 그림 안 제목·주석, captions.md에 같은 문장으로 넣는다.
실행: python -m src.08_export.paper (06_confirm·07_robust 뒤)
"""
from __future__ import annotations

import importlib
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.common import ROOT, load_config, split_date  # noqa: E402
from src.loader import load, load_confirm  # noqa: E402

c = importlib.import_module("src.06_confirm.common")
rc = importlib.import_module("src.07_robust.common")
CFG = load_config()
OUT = ROOT / CFG["paths"]["paper_out"]
CONF = c.OUT
ROB = rc.OUT
A = c.C["alpha"]
BOUND = c.C["tost_bound"]
E0, E1 = c.C["event_est_window"]

# 차트 색 (dataviz 기본 팔레트: 범주 1·2, 텍스트·보조 회색)
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID, SHADE = "#191919", "#666666", "#e6e6e6", "#efefef"
EVENT_LABEL = {"2021-04-13": "E1 Discharge decision", "2023-07-04": "E2 IAEA report", "2023-08-24": "E3 Discharge start"}
CAPTIONS: list[tuple[str, str, str]] = []


# ---------------------------------------------------------------- 공용

def rd(folder, name: str) -> pd.DataFrame:
    return pd.read_csv(folder / f"{name}.csv")


def no_hangul(df: pd.DataFrame, name: str) -> None:
    bad = [str(v) for v in df.astype(str).to_numpy().ravel() if re.search(r"[가-힣]", str(v))]
    bad += [str(col) for col in df.columns if re.search(r"[가-힣]", str(col))]
    assert not bad, f"{name}: 한글이 남음 {bad[:3]}"


def tex_escape(s) -> str:
    s = "" if (s is None or (isinstance(s, float) and np.isnan(s))) else str(s)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"),
                 ("$", r"\$"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("−", "$-$"), ("×", r"$\times$"),
                 ("≥", r"$\geq$"), ("≤", r"$\leq$"), ("Δ", r"$\Delta$"), ("β", r"$\beta$"), ("σ", r"$\sigma$"),
                 ("±", r"$\pm$"), ("–", "--"), ("†", r"$^\dagger$"), ("√", r"$\surd$"), ("Σ", r"$\Sigma$"), ("<", "$<$"), (">", "$>$")]:
        s = s.replace(a, b)
    return s


def write_table(df: pd.DataFrame, name: str, title: str, note: str, align: str | None = None) -> None:
    """CSV(utf-8-sig) + LaTeX(booktabs, threeparttable). 제목·주석은 LaTeX와 captions.md에."""
    no_hangul(df, name)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
    align = align or ("l" * min(2, df.shape[1]) + "r" * max(0, df.shape[1] - 2))
    lines = [r"\begin{table}[htbp]", r"\centering", r"\begin{threeparttable}", rf"\caption{{{tex_escape(title)}}}",
             rf"\label{{tab:{name}}}", r"\small", rf"\begin{{tabular}}{{{align}}}", r"\toprule",
             " & ".join(tex_escape(col) for col in df.columns) + r" \\", r"\midrule"]
    prev = None
    for row in df.itertuples(index=False):
        first = row[0]
        if prev is not None and first != prev and first != "":
            lines.append(r"\addlinespace")
        prev = first if first != "" else prev
        lines.append(" & ".join(tex_escape(v) for v in row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\begin{tablenotes}[flushleft]", r"\footnotesize",
              rf"\item \textit{{Notes:}} {tex_escape(note)}", r"\end{tablenotes}", r"\end{threeparttable}", r"\end{table}"]
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    CAPTIONS.append((name, title, note))


def fnum(v, d=4, sign=False) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    return f"{v:+.{d}f}" if sign else f"{v:.{d}f}"


def fp(p) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def style_axes(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
        ax.spines[s].set_linewidth(0.6)
    ax.tick_params(colors=INK2, labelsize=8, width=0.6)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def save_fig(fig, name: str, title: str, note: str) -> None:
    fig.suptitle(title, x=0.01, ha="left", fontsize=10.5, color=INK, fontweight="bold")
    fig.text(0.01, 0.01, "Note: " + note, ha="left", va="bottom", fontsize=7, color=INK2, wrap=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300 if ext == "png" else None)
    plt.close(fig)
    CAPTIONS.append((name, title, note))


# ---------------------------------------------------------------- 표 1 기술통계

def price_both() -> tuple[pd.DataFrame, pd.DataFrame]:
    cols = ["date", "species_code", "state_code", "main_set", "kg", "price_kg"]
    out = []
    for p in (load("panel_species_daily", columns=cols), load_confirm("panel_species_daily", columns=cols)):
        p = p[p.main_set == "Y"].copy()
        p["key"] = p.species_code.astype(str) + "_" + p.state_code.astype(str)
        out.append(rc.diff_frame(p, "key"))
    return out[0], out[1]


def table1() -> None:
    p0, p1 = price_both()
    n06 = int(rd(CONF, "T21_H1_price_fe").query("stat == 'sum_l0_l7'").n_obs.iloc[0])
    assert len(p1) == n06, "확인 표본 가격 행 수가 06과 다름"
    a0 = load("attention_daily", columns=["date", "n_news", "n_news_analysis", "abn_news", "abn_search"])
    a1 = load_confirm("attention_daily", columns=["date", "n_news", "n_news_analysis", "abn_news", "abn_search"])
    sd = a0[c.ATT].std()
    fcols = ["date", "stock_code", "ret", "mkt_ret"]
    f0, f1 = load("panel_firm", columns=fcols), load_confirm("panel_firm", columns=fcols)
    rows = []

    def add(panel, var, s0, s1, scale=1.0):
        for lab, s in (("Discovery 2019–2022", s0), ("Confirmation 2023–2025", s1)):
            s = pd.Series(s, dtype=float).dropna() * scale
            rows.append({"Panel": panel, "Variable": var, "Sample": lab, "N": f"{len(s):,}", "Mean": fnum(s.mean()),
                         "SD": fnum(s.std()), "Min": fnum(s.min()), "Median": fnum(s.median()), "Max": fnum(s.max())})

    add("A. Auction prices", "Δlog price (series-day)", p0.dlogp, p1.dlogp)
    add("A. Auction prices", "Volume (tonnes, series-day)", p0.kg / 1000, p1.kg / 1000)
    add("B. Attention (daily)", "News articles, analysis set", a0.n_news_analysis, a1.n_news_analysis)
    add("B. Attention (daily)", "News articles, all", a0.n_news, a1.n_news)
    add("B. Attention (daily)", "Abnormal news attention (z)", a0.abn_news / sd["abn_news"], a1.abn_news / sd["abn_news"])
    add("B. Attention (daily)", "Abnormal search attention (z)", a0.abn_search / sd["abn_search"], a1.abn_search / sd["abn_search"])
    add("C. Listed seafood firms", "Daily stock return", f0.ret, f1.ret)
    add("C. Listed seafood firms", "Market index return", f0.mkt_ret, f1.mkt_ret)
    t = pd.DataFrame(rows)
    t.loc[t.duplicated(["Panel"]), "Panel"] = ""
    t.loc[t.Sample.str.startswith("Confirmation"), "Variable"] = ""
    note = (f"Main-set series (species × product state) of the national fish auction data: {p0.key.nunique()} series in "
            f"the discovery sample and {p1.key.nunique()} in the confirmation sample; Δlog price is the change from the "
            "previous trading day within a series (gap ≤ 7 days), computed within each sample. Abnormal attention is the "
            "residual of an AR(7) model with day-of-week effects estimated on 2019–2022 and applied with fixed coefficients; "
            "z = residual / discovery-sample SD. Search attention is the Naver search index; news attention counts "
            f"BigKinds articles. Firms: {f0.stock_code.nunique()} listed seafood firms; market return is KOSPI "
            "(KOSDAQ for the KOSDAQ-listed firm). The confirmation sample was locked until the hypotheses were registered.")
    write_table(t, "T1_descriptives", "Table 1. Descriptive statistics, discovery and confirmation samples", note,
                "lllrrrrrr")


# ---------------------------------------------------------------- 표 2 판정

VERDICT_EN = {"지지": "Supported", "지지 안 됨": "Not supported",
              "지지 안 됨 (부분: 창 밖 무관계만)": "Not supported (partial: no relation outside windows holds)",
              "지지 안 됨(정밀도 부족)": "Not supported (insufficient precision)", "기각(효과 있음)": "Rejected (effect present)",
              "지지 안 됨 (부분: ①만)": "Not supported (partial: part 1 only)", "지지 안 됨 (부분: ②만)": "Not supported (partial: part 2 only)",
              "지지 안 됨 (부분: 가격만)": "Not supported (partial: prices only)", "지지 안 됨 (부분: 기업만)": "Not supported (partial: firms only)",
              "지지 안 됨 (부분: 사건 CAR만)": "Not supported (partial: event CARs only)"}


def table2() -> None:
    t32 = rd(CONF, "T32_verdicts")
    v = {r.hypothesis.split()[0]: VERDICT_EN[r.verdict] for r in t32.itertuples()}
    t21 = rd(CONF, "T21_H1_price_fe").query("stat == 'sum_l0_l7'").set_index("attention")
    t22 = rd(CONF, "T22_H4_tost").query("primary").set_index("attention")
    t25 = rd(CONF, "T25_event_study_portfolio_CAR")
    t29 = rd(CONF, "T29_firm_attention_x_share").query("share == 'sh_coastal'")
    t23 = rd(CONF, "T23_H3_price_trust_interaction").query("model == 'H3_main'").set_index("attention")
    t30 = rd(CONF, "T30_H3_firm_trust_interaction")
    t30 = t30[t30.signal.str.startswith("S ")]
    t28 = rd(CONF, "T28_firm_attention_main")
    t31 = rd(CONF, "T31_H6_attention_x_logassets").query("primary_H6").iloc[0]
    s, n = "abn_search", "abn_news"
    rows = [
        ("H1", "Price path: higher risk attention lowers auction prices",
         "Cumulative effect of lags 0–7 < 0, Holm (2) p < 0.05",
         f"Search {fnum(t21.coef[s], 5, True)} (SE {fnum(t21.se[s], 5)}); news {fnum(t21.coef[n], 5, True)} (SE {fnum(t21.se[n], 5)}); Holm p = {t21.p_holm[s]:.2f}, {t21.p_holm[n]:.2f}",
         v["H1"]),
        ("H2", "Firm-value path: attention lowers abnormal returns, more so for firms with a high domestic fresh-seafood sales share",
         "(Event CAR < 0 or attention main effect < 0) and attention × coastal/aquaculture share < 0, Holm-adjusted",
         f"Portfolio CAR p = {t25.p_portfolio.min():.2f}–{t25.p_portfolio.max():.2f}; no negative main effect with Holm p < 0.05; interaction Holm p "
         + (f"= {t29.p_holm_coastal.min():.2f} (all six)" if t29.p_holm_coastal.min() == t29.p_holm_coastal.max()
            else f"{t29.p_holm_coastal.min():.2f}–{t29.p_holm_coastal.max():.2f}"),
         v["H2"]),
        ("H3", "Trust signal: government test-result briefings weaken the H1 and H2 effects",
         "Price: attention × briefing-day > 0 (Holm) with negative base effect; firms: same with 6 attention measures",
         f"Price interaction sums: search {fnum(t23.inter_sum[s], 5, True)} (Holm p {t23.inter_p_holm[s]:.2f}), news {fnum(t23.inter_sum[n], 5, True)} (Holm p {t23.inter_p_holm[n]:.2f}); "
         f"firm interactions significant only with negative sign ({int(((t30.g_z_x_S < 0) & (t30.p_holm < A)).sum())} of 6)",
         v["H3"]),
        ("H4", "Outside event windows (±7 days), the effect of 1 SD of abnormal attention on daily log prices lies within ±0.005",
         "TOST at 5% on the cumulative effect of lags 0–7; both attention measures",
         f"Search 90% CI [{fnum(t22.ci90_lo[s], 4, True)}, {fnum(t22.ci90_hi[s], 4, True)}], p_TOST {fp(t22.p_tost[s])}; news 90% CI [{fnum(t22.ci90_lo[n], 4, True)}, {fnum(t22.ci90_hi[n], 4, True)}], p_TOST {fp(t22.p_tost[n])}",
         v["H4"]),
        ("H5", "Event concentration: abnormal returns differ from zero in the event windows but are unrelated to attention outside them",
         "All 4 event CARs p < 0.05 and all 6 attention effects outside windows Holm p ≥ 0.05",
         f"Event CARs with p < 0.05: {(t25.p_portfolio < A).sum()} of 4; outside-window min. Holm p = {t28[t28['sample'] == 'outside_event_windows'].p_holm.min():.2f}",
         v["H5"]),
        ("H6 (exploratory)", "The return decline after 7-day news attention is smaller for larger firms",
         "Attention × standardised log assets > 0, p < 0.05",
         f"{fnum(t31.d_z_x_logassets, 5, True)} (SE {fnum(t31.se, 5)}, p = {t31.p_cluster:.2f})", v["H6"]),
    ]
    t = pd.DataFrame(rows, columns=["Hypothesis", "Prediction", "Decision rule (preregistered)", "Primary statistics", "Verdict"])
    note = ("Confirmation sample 2023–2025. H1–H3 follow the research design; H4–H6 were registered (OSF, https://osf.io/6cg8k; "
            "commit 17dff1c) before the confirmation sample was opened, and operational definitions and decision rules were "
            "fixed in a pre-result supplement (commit b43ddd5). No change was made after the data were opened. Attention "
            "effects are per 1 discovery-sample SD. Price models: series FE, month and day-of-week dummies, volume shock, "
            "two-way clustered SE (series, date). Firm models: OLS with date-clustered SE. An independent replication (Codex) "
            "reproduced all six verdicts (maximum absolute difference in primary statistics 4.4e-13).")
    write_table(t, "T2_verdicts", "Table 2. Summary of preregistered hypothesis tests", note, "p{1.6cm}p{3.6cm}p{3.4cm}p{4.6cm}p{2.4cm}")


# ---------------------------------------------------------------- 표 3 H1·H4

def table3() -> None:
    t21 = rd(CONF, "T21_H1_price_fe")
    h1 = t21[t21.stat == "sum_l0_l7"].set_index("attention")
    joint = t21[t21.stat == "joint_wald_16"].iloc[0]
    t22 = rd(CONF, "T22_H4_tost").query("primary").set_index("attention")
    rows = []
    for v, lab in (("abn_search", "Abnormal search attention"), ("abn_news", "Abnormal news attention")):
        rows.append({"Attention": lab,
                     "H1: Σβ (lags 0–7)": fnum(h1.coef[v], 5, True), "H1: SE": fnum(h1.se[v], 5),
                     "H1: p": fp(h1.p_two_sided[v]), "H1: Holm p": f"{h1.p_holm[v]:.3f}",
                     "H4: Σβ": fnum(t22.coef[v], 5, True), "H4: SE": fnum(t22.se[v], 5),
                     "H4: 90% CI": f"[{fnum(t22.ci90_lo[v], 5, True)}, {fnum(t22.ci90_hi[v], 5, True)}]",
                     "H4: p_TOST": fp(t22.p_tost[v]), "H4: min. bound": fnum(t22.min_equiv_bound[v], 4)})
    t = pd.DataFrame(rows)
    r4 = t22.iloc[0]
    note = (f"Dependent variable: daily Δlog auction price of main-set series. H1 uses all confirmation-sample observations "
            f"(N = {int(h1.n_obs.iloc[0]):,}; {int(h1.n_series.iloc[0])} series; {int(h1.n_dates.iloc[0]):,} dates); "
            f"H4 drops observations within ±7 days of the two event dates (N = {int(r4.n_obs):,}; {int(r4.n_dates):,} dates). "
            "Both attention measures enter jointly with lags 0–7, per 1 discovery-sample SD; Σβ is the sum of the eight lag "
            "coefficients. Controls: volume shock, month and day-of-week dummies, series fixed effects; SE clustered by series "
            f"and date; t-tests with min(series, dates) − 1 = {int(r4.df_t)} df. Holm p adjusts over the two attention measures. "
            f"H4 equivalence bounds ±{BOUND}; p_TOST is the larger of the two one-sided p-values; the 90% CI corresponds to TOST "
            "at 5%; min. bound is the smallest symmetric bound that would pass TOST with these data. "
            f"Joint Wald test of all 16 attention coefficients in H1: p {fp(joint.p_two_sided) if joint.p_two_sided < 0.001 else '= ' + fp(joint.p_two_sided)}.")
    write_table(t, "T3_H1_H4_main", "Table 3. Attention and auction prices: cumulative effects (H1) and equivalence test (H4)",
                note, "lrrrrrrrrr")


# ---------------------------------------------------------------- 표 4 사건연구

def table4() -> None:
    t25 = rd(CONF, "T25_event_study_portfolio_CAR")
    t25["p_holm"] = c.holm(t25.p_portfolio.tolist())
    t46 = rd(ROB, "T46_placebo_pseudo_events")
    m = t25.merge(t46[["event", "window", "share_pseudo_le_actual", "p_empirical_two_sided", "n_candidate_dates", "n_draws"]],
                  on=["event", "window"], how="left", validate="one_to_one")
    rows = []
    for r in m.itertuples():
        rows.append({"Event": f"{EVENT_LABEL[r.event][3:]} ({r.event})", "Window": r.window.replace(",", ", "),
                     "Portfolio CAR (%)": fnum(100 * r.car_portfolio, 2, True), "t": fnum(r.t_portfolio, 2, True),
                     "p": f"{r.p_portfolio:.3f}", "Holm p": f"{r.p_holm:.3f}",
                     "Firm CARs < 0": f"{r.n_negative_firms}/{r.n_firms}", "Cross-sect. p": f"{r.p_cross_section:.3f}",
                     "Pseudo-event pct.": f"{r.share_pseudo_le_actual:.2f}", "Pseudo-event p": f"{r.p_empirical_two_sided:.3f}"})
    t = pd.DataFrame(rows)
    t.loc[t.duplicated(["Event"]), "Event"] = ""
    r0 = m.iloc[0]
    note = (f"Market-model event study for {int(r0.n_firms)} listed seafood firms; firm-level market models estimated over "
            f"trading days [{E0}, {E1}] relative to each event ({int(r0.df) + 1} days). Portfolio CAR is the equal-weighted "
            "average; its t-statistic uses the standard deviation of the portfolio abnormal return in the estimation window "
            f"(Brown–Warner crude dependence adjustment, {int(r0.df)} df); Holm p adjusts over the four tests (H2). The "
            "cross-sectional test (auxiliary) ignores cross-firm correlation. Pseudo-event columns (robustness, not part of the "
            f"verdict): {int(r0.n_draws):,} dates drawn with replacement from {int(r0.n_candidate_dates)} confirmation-sample "
            "trading days more than 14 days from either event; pct. is the share of pseudo-event CARs at or below the actual "
            "CAR, and p is the two-sided empirical p-value.")
    write_table(t, "T4_event_study", "Table 4. Event study: cumulative abnormal returns of listed seafood firms", note,
                "llrrrrrrrr")


# ---------------------------------------------------------------- 표 5 강건성

CHECK_EN = {"1_winsor_1_99": "Δlog price winsorised at 1%/99%", "2_weekly_national": "Weekly aggregation†",
            "3_busan_vs_other_weekly": "Busan vs other regions (weekly)",
            "4_pooled_states": "Product states pooled", "5_news_n_news_all": "News measure: all articles",
            "6a_placebo_frozen": "Placebo: frozen series",
            "6b_placebo_pseudo_events": "Placebo: 1,000 pseudo-event dates",
            "7a_excl_dongwon_industries(holding)": "Excluding Dongwon Industries (holding co.)",
            "7b_excl_dongwon_fb": "Excluding Dongwon F&B", "7c_all_firms_KOSPI_index": "KOSPI index for all firms",
            "8_H3_by_regime": "H3 by briefing regime"}
RESULT_EN = {**VERDICT_EN, "기업 부분 지지 안 됨": "Not supported (firm part)", "가격 부분 지지 안 됨": "Not supported (price part)",
             "기업 부분 지지": "Supported (firm part)", "가격 부분 지지": "Supported (price part)",
             "기술 통계 (사전등록 가설 없음)": "Descriptive (no registered hypothesis)"}


def table5() -> None:
    t49 = rd(ROB, "T49_robust_summary")
    order = list(CHECK_EN)
    t49 = t49.assign(_o=t49.check.map(order.index)).sort_values("_o", kind="stable")
    rows = []
    t42 = rd(ROB, "T42_busan_vs_other_weekly")
    t46 = rd(ROB, "T46_placebo_pseudo_events")
    for r in t49.itertuples():
        hyp = r.hypothesis
        if hyp.startswith("보조"):
            test = "H1" if "H1" in hyp else "H4"
            hyp = f"Auxiliary ({'all weeks' if test == 'H1' else 'outside windows'})"
            d = t42[(t42.test == test) & (t42.stat == "busan_minus_other_sum")].set_index("attention")
            key = (f"Busan − other: news {fnum(d.coef['abn_news'], 4, True)} (p {d.p_two_sided['abn_news']:.3f}), "
                   f"search {fnum(d.coef['abn_search'], 4, True)} (p {d.p_two_sided['abn_search']:.3f})")
            res = RESULT_EN[r.implied_result]
        elif r.check.startswith("6b"):
            hyp = "Event CARs (H2, H5)"
            res = f"Empirical p < 0.05 in {(t46.p_empirical_two_sided < A).sum()} of 4"
            key = "Percentiles " + ", ".join(f"{v:.2f}" for v in t46.share_pseudo_le_actual) + "; empirical p " + \
                  f"{t46.p_empirical_two_sided.min():.2f}–{t46.p_empirical_two_sided.max():.2f}"
        else:
            res = RESULT_EN[r.implied_result]
            key = english_detail(r)
        if r.check.startswith("8_"):
            part = "price" if "가격" in r.check_label else "firm"
            per = "daily-briefing period" if "daily" in r.check_label else "weekly-briefing period"
            hyp = f"H3 ({part}, {per})"
        same = "" if pd.isna(r.same_as_preregistered) else ("Yes" if str(r.same_as_preregistered) == "True" else "No")
        rows.append({"Check": CHECK_EN[r.check], "Hypothesis": hyp, "Result under registered rule": res,
                     "Same as confirmatory verdict": same, "Key statistics": key})
    t = pd.DataFrame(rows)
    t.loc[t.duplicated(["Check"]), "Check"] = ""
    note = ("All checks use the confirmation sample (2023–2025) and are auxiliary: they do not change the preregistered "
            "verdicts in Table 2. Each row applies the registered decision rule to the estimates of the check; "
            "'Same as confirmatory verdict' compares with Table 2 (for H3, with the price or firm part). Placebo and Busan rows "
            "are not compared. † Weekly coefficients are per 1 SD of weekly abnormal attention (this week and last week) and "
            "are not on the scale of the ±0.005 daily bound. The placebo uses frozen series only because the auction data do "
            "not identify imported products. The main specification already uses the KOSDAQ index for the KOSDAQ-listed firm, "
            "so the index check uses KOSPI for all firms. Daily-briefing period: 2023-06-15 to 2024-05-21; weekly: from 2024-05-22.")
    write_table(t, "T5_robustness", "Table 5. Robustness checks (auxiliary analyses)", note, "p{3.2cm}p{2.6cm}p{3.2cm}p{1.6cm}p{5.6cm}")


def english_detail(r) -> str:
    """T49 detail(한국어)을 원표에서 다시 만든 영문 핵심 수치로 바꾼다."""
    ck = r.check
    price_tab = {"1_winsor_1_99": "T40_winsor_H1_H4", "2_weekly_national": "T41_weekly_H1_H4", "4_pooled_states": "T43_pooled_H1_H4",
                 "5_news_n_news_all": "T44_nnews_all_price", "6a_placebo_frozen": "T45_placebo_frozen"}
    if ck in price_tab and r.hypothesis in ("H1", "H4"):
        d = rd(ROB, price_tab[ck])
        d = d[(d.check == ck) & (d.test == r.hypothesis)].set_index("attention")
        if r.hypothesis == "H1":
            return "; ".join(f"{nm} Σβ {fnum(d.coef[v], 5, True)} (SE {fnum(d.se[v], 5)})"
                             for v, nm in (("abn_search", "search"), ("abn_news", "news")))
        return "; ".join(f"{nm} 90% CI [{fnum(d.ci90_lo[v], 4, True)}, {fnum(d.ci90_hi[v], 4, True)}], min. bound {fnum(d.min_equiv_bound[v], 4)}"
                         for v, nm in (("abn_search", "search"), ("abn_news", "news")))
    if ck.startswith("8_"):
        if "가격" in r.check_label:
            d = rd(ROB, "T48_H3_by_briefing_regime_price")
            d = d[d.model.str.startswith("daily" if "daily" in r.check_label else "weekly")].set_index("attention")
            return "; ".join(f"{nm} interaction Σ {fnum(d.inter_sum[v], 4, True)} (Holm p {d.inter_p_holm[v]:.2f})"
                             for v, nm in (("abn_search", "search"), ("abn_news", "news")))
        d = rd(ROB, "T48_H3_by_briefing_regime_firm")
        d = d[d.check.str.startswith("daily" if "daily" in r.check_label else "weekly")]
        return (f"attention × briefing day with Holm p < 0.05: {int(((d.coef > 0) & (d.p_holm < A)).sum())} positive, "
                f"{int(((d.coef < 0) & (d.p_holm < A)).sum())} negative of 6; {int(d.n_signal_dates.iloc[0])} briefing days")
    # 기업 점검 (⑤ 기업, ⑦)
    if ck.startswith("5_"):
        base = rd(ROB, "T47_firm_sample_index")
        base = base[base.check.str.startswith("0_")]
        nn = rd(ROB, "T44_nnews_all_firm")
        d = pd.concat([base[~base.attention.str.startswith("abn_news")], nn], ignore_index=True)
    else:
        d = rd(ROB, "T47_firm_sample_index")
        d = d[d.check == ck]
    d = d.copy()
    for test in d.test.unique():
        m = d.test == test
        d.loc[m, "p_holm"] = c.holm(d.loc[m, "p_cluster"].tolist())
    g = lambda k: d[d.test == k]  # noqa: E731
    if r.hypothesis == "H2":
        ev = g("H2a_event_portfolio_CAR")
        return (f"event CAR min. Holm p {ev.p_holm.min():.2f}; negative main effects (Holm p < 0.05): "
                f"{int(((g('H2b_main_effect').coef < 0) & (g('H2b_main_effect').p_holm < A)).sum())}; negative × coastal share: "
                f"{int(((g('H2c_x_coastal_share').coef < 0) & (g('H2c_x_coastal_share').p_holm < A)).sum())}")
    if r.hypothesis == "H3":
        s = g("H3_x_S")
        return (f"attention × briefing day with Holm p < 0.05: {int(((s.coef > 0) & (s.p_holm < A)).sum())} positive, "
                f"{int(((s.coef < 0) & (s.p_holm < A)).sum())} negative of 6")
    if r.hypothesis == "H5":
        ev = g("H2a_event_portfolio_CAR")
        return f"event CARs p < 0.05: {int((ev.p_cluster < A).sum())} of 4; outside-window min. Holm p {g('H5b_outside_windows').p_holm.min():.2f}"
    if r.hypothesis == "H6":
        x = g("H6_x_logassets").set_index("attention").loc["abn_news_cum7"]
        return f"news cum7 × log assets {fnum(x.coef, 5, True)} (SE {fnum(x.se, 5)}, p {x.p_cluster:.2f})"
    raise ValueError(ck)


# ---------------------------------------------------------------- 그림 1 관심 시계열

def figure1() -> None:
    a0 = load("attention_daily", columns=["date", "abn_news", "abn_search"])
    a1 = load_confirm("attention_daily", columns=["date", "abn_news", "abn_search"])
    sd = a0[c.ATT].std()
    a = pd.concat([a0, a1], ignore_index=True).sort_values("date")
    ev = pd.read_csv(ROOT / "inputs" / "events.csv")
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.8), sharex=True)
    fig.subplots_adjust(top=0.86, bottom=0.17, left=0.09, right=0.98, hspace=0.25)
    for ax, (v, lab) in zip(axes, (("abn_news", "Abnormal news attention (z)"), ("abn_search", "Abnormal search attention (z)"))):
        style_axes(ax)
        ax.axvspan(split_date(), a.date.max(), color=SHADE, zorder=0, lw=0)
        ax.plot(a.date, a[v] / sd[v], color=BLUE, lw=0.6)
        ax.axhline(0, color=INK2, lw=0.5)
        ax.set_yscale("symlog", linthresh=2)
        ax.set_yticks([-100, -10, 0, 10, 100])
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda t, _: f"{t:g}".replace("-", "−")))
        for e in ev.itertuples():
            ax.axvline(pd.Timestamp(e.date), color=INK2, lw=0.7, ls=(0, (3, 2)))
        ax.set_ylabel(lab, fontsize=8, color=INK)
    top = axes[0]
    tr = top.get_xaxis_transform()
    for i, e in enumerate(ev.itertuples()):
        top.text(pd.Timestamp(e.date), 1.02, ("" if i == 1 else " ") + EVENT_LABEL[e.date] + (" " if i == 1 else ""),
                 transform=tr, fontsize=7, color=INK, va="bottom", ha="right" if i == 1 else "left")
    top.text(pd.Timestamp("2025-12-20"), 0.04, "Confirmation sample", transform=tr, fontsize=7, color=INK2, va="bottom", ha="right")
    save_fig(fig, "F1_attention_timeseries", "Figure 1. Abnormal risk attention and event dates, 2019–2025",
             "Daily residuals of AR(7) models with day-of-week effects estimated on 2019–2022 (fixed coefficients), divided by "
             "the discovery-sample SD; symmetric log scale (linear within ±2). News: BigKinds article count (analysis set); "
             "search: Naver search index. Dashed lines: "
             "E1 2021-04-13, E2 2023-07-04, E3 2023-08-24. Shaded: confirmation sample (2023–2025), locked until the hypotheses "
             "were registered.")


# ---------------------------------------------------------------- 그림 2 H4 동등성

def figure2() -> None:
    t22 = rd(CONF, "T22_H4_tost").query("primary").assign(check="main")
    specs = [("main", "Main specification", t22)]
    for name, ck, lab in [("T40_winsor_H1_H4", "1_winsor_1_99", "Δlog price winsorised 1%/99%"),
                          ("T44_nnews_all_price", "5_news_n_news_all", "News: all articles"),
                          ("T43_pooled_H1_H4", "4_pooled_states", "Product states pooled"),
                          ("T41_weekly_H1_H4", "2_weekly_national", "Weekly aggregation†")]:
        d = rd(ROB, name)
        specs.append((ck, lab, d[(d.check == ck) & (d.test == "H4")]))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.8), sharey=True)
    fig.subplots_adjust(top=0.85, bottom=0.33, left=0.27, right=0.98, wspace=0.08)
    ys = np.arange(len(specs))[::-1]
    for ax, (v, lab) in zip(axes, (("abn_search", "Abnormal search attention"), ("abn_news", "Abnormal news attention"))):
        style_axes(ax)
        ax.grid(False)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.axvspan(-BOUND, BOUND, color=SHADE, zorder=0, lw=0)
        ax.axvline(0, color=INK2, lw=0.6)
        for s in (-BOUND, BOUND):
            ax.axvline(s, color=INK2, lw=0.7, ls=(0, (3, 2)))
        for y, (ck, nm, d) in zip(ys, specs):
            r = d.set_index("attention").loc[v]
            eq = r.p_tost < A
            ax.plot([r.ci90_lo, r.ci90_hi], [y, y], color=BLUE, lw=2, solid_capstyle="round")
            ax.plot(r.coef, y, "o", ms=6, mfc=BLUE if eq else "white", mec=BLUE, mew=1.5, zorder=3)
        ax.set_title(lab, fontsize=8.5, color=INK, loc="left")
        ax.set_xlabel("Cumulative effect, lags 0–7 (Δlog price per 1 SD)", fontsize=7.5, color=INK)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([s[1] for s in specs], fontsize=8, color=INK)
    lim = max(abs(x) for ax in axes for x in ax.get_xlim())
    for ax in axes:
        ax.set_xlim(-lim, lim)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], marker="o", ls="", mfc=BLUE, mec=BLUE, label="Equivalent at 5% (p_TOST < 0.05)"),
                        Line2D([], [], marker="o", ls="", mfc="white", mec=BLUE, mew=1.5, label="Not equivalent")],
               loc="lower right", bbox_to_anchor=(0.98, 0.13), ncol=2, fontsize=7, frameon=False)
    save_fig(fig, "F2_H4_equivalence", "Figure 2. Equivalence test (H4): attention effects on prices outside event windows",
             "Points: cumulative effect of abnormal attention (lags 0–7) on daily Δlog auction prices, excluding ±7 days around "
             "2023-07-04 and 2023-08-24; bars: 90% CI (equivalent to TOST at 5%); shaded band: registered bounds ±0.005. Main "
             "specification is the confirmatory test; other rows are auxiliary robustness checks. † Weekly: per 1 SD of weekly "
             "attention, this week + last week, not on the daily scale.")


# ---------------------------------------------------------------- 그림 3 CAR

def car_paths(lo: int = -10, hi: int = 10) -> pd.DataFrame:
    f = c.firm_returns()
    rows = []
    for ev in c.EVENTS:
        ar_win, ar_est = {}, {}
        for sc, g in f.groupby("stock_code"):
            g = g.dropna(subset=["ret", "mkt_ret"]).sort_values("date").reset_index(drop=True)
            i0 = int(np.searchsorted(g.date.to_numpy(), np.datetime64(ev)))
            est = g.iloc[i0 + E0:i0 + E1 + 1]
            al, be = rc.market_model_resid(est.ret.to_numpy(), est.mkt_ret.to_numpy())
            ar_est[sc] = est.ret.to_numpy() - al - be * est.mkt_ret.to_numpy()
            w = g.iloc[i0 + lo:i0 + hi + 1]
            ar_win[sc] = pd.Series(w.ret.to_numpy() - al - be * w.mkt_ret.to_numpy(), index=range(lo, hi + 1))
        pw = pd.DataFrame(ar_win).mean(axis=1)
        sig = float(pd.DataFrame(ar_est).mean(axis=1).std(ddof=1))
        for w0, w1 in c.C["car_windows"]:
            ref = rd(CONF, "T25_event_study_portfolio_CAR")
            ref = ref[(ref.event == str(ev.date())) & (ref.window == f"[{w0},{w1}]")].car_portfolio.iloc[0]
            assert abs(pw.loc[w0:w1].sum() - ref) < 1e-10, "CAR 경로가 T25와 다름"
        car = pw.cumsum()
        for k in pw.index:
            rows.append({"event": str(ev.date()), "day": k, "ar": pw[k], "car_from_m10": car[k],
                         "band95": 1.96 * sig * np.sqrt(k - lo + 1)})
    return pd.DataFrame(rows)


def figure3() -> None:
    d = car_paths()
    d.to_csv(OUT / "F3_event_CAR_data.csv", index=False, encoding="utf-8-sig")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.7), sharey=True)
    fig.subplots_adjust(top=0.85, bottom=0.33, left=0.09, right=0.98, wspace=0.08)
    for ax, ev in zip(axes, [str(e.date()) for e in c.EVENTS]):
        style_axes(ax)
        x = d[d.event == ev]
        ax.fill_between(x.day, -x.band95, x.band95, color=SHADE, lw=0, label="95% band under no effect")
        ax.axhline(0, color=INK2, lw=0.5)
        ax.axvline(0, color=INK2, lw=0.7, ls=(0, (3, 2)))
        ax.plot(x.day, x.car_from_m10, color=BLUE, lw=2, marker="o", ms=3, label="Portfolio CAR")
        ax.set_title(f"{EVENT_LABEL[ev][3:]} ({ev})", fontsize=8.5, color=INK, loc="left")
        ax.set_xlabel("Trading days relative to event", fontsize=7.5, color=INK)
        ax.set_xticks(range(-10, 11, 5))
    axes[0].set_ylabel("Cumulative abnormal return", fontsize=8, color=INK)
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h[::-1], lab[::-1], loc="lower right", bbox_to_anchor=(0.98, 0.13), ncol=2, fontsize=7, frameon=False)
    save_fig(fig, "F3_event_CAR", "Figure 3. Cumulative abnormal returns of listed seafood firms around the event dates",
             "Equal-weighted portfolio of 11 firms; abnormal returns from firm-level market models estimated over trading days "
             "[−250, −30]; cumulated from day −10. Shaded: ±1.96 × estimation-window SD of the portfolio abnormal return × √days. "
             "Registered test windows [−1, +1] and [0, +5] (Table 4).")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.titlepad": 4})
    table1()
    table2()
    table3()
    table4()
    table5()
    figure1()
    figure2()
    figure3()
    md = ["# Paper tables and figures: titles and notes", "",
          "Generated by `python -m src.08_export.paper`. Tables: CSV + LaTeX (booktabs, threeparttable); figures: PNG (300 dpi) + PDF.", ""]
    for name, title, note in CAPTIONS:
        md += [f"## {name}", "", f"**{title}**", "", f"*Notes:* {note}", ""]
    (OUT / "captions.md").write_text("\n".join(md), encoding="utf-8")
    print("output/paper:", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
