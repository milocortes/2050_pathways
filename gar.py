import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import pandas as pd
    import statsmodels.formula.api as smf
    import numpy as np

    return np, pd, smf


@app.cell
def _(pd):
    print("Step 1 — Loading data")

    gdp = pd.read_excel('reg_data/GDPC1.xlsx', sheet_name='Quarterly')
    gdp['date'] = pd.to_datetime(gdp['observation_date'])
    gdp = gdp.set_index('date')[['GDPC1']]
    print(f"  GDPC1   : {len(gdp)} quarterly obs  ({gdp.index[0].date()} → {gdp.index[-1].date()})")

    defl = pd.read_excel('reg_data/GDPDEF.xlsx', sheet_name='Quarterly')
    defl['date'] = pd.to_datetime(defl['observation_date'])
    defl = defl.set_index('date')[['GDPDEF']]
    print(f"  GDPDEF  : {len(defl)} quarterly obs")
    nfci_w = pd.read_csv('reg_data/NFCI.csv')
    nfci_w['date'] = pd.to_datetime(nfci_w['observation_date'])
    nfci_w = nfci_w.set_index('date')[['NFCI']]
    nfci_q = nfci_w.resample('QS').mean()
    nfci_q.columns = ['nfci']
    print(f"  NFCI    : {len(nfci_w)} weekly → {len(nfci_q)} quarterly avg  "
          f"({nfci_w.index[0].date()} → {nfci_w.index[-1].date()})")
    return defl, gdp, nfci_q


@app.cell
def _(defl, gdp, nfci_q, np):
    print("\n" + "─" * 70)
    print("Step 2 — Transformations and sample restriction")

    df = gdp.join(defl, how='inner').join(nfci_q, how='left')
    df['gdp_growth'] = np.log(df['GDPC1']).diff(4) * 100    # Δy_t  (eq. 12.9)
    df['inflation']  = np.log(df['GDPDEF']).diff(4) * 100   # π_t
    H = 4
    df['gdp_forward'] = df['gdp_growth'].shift(-H)          # target: t+4

    # Restrict to textbook sample (Section 12.7.1, Table 12.3 footnote)
    df       = df.loc['1971-01-01':'2024-09-30']
    return (df,)


@app.cell
def _(df, np, pd, smf):

    df_clean = df.dropna(subset=['gdp_growth', 'inflation', 'nfci', 'gdp_forward'])
    print(f"  Sample  : 1971Q1 → 2024Q3   N = {len(df_clean)}")

    print("\nDescriptive statistics:")
    print(df_clean[['gdp_growth', 'inflation', 'nfci']].describe().round(2).to_string())

    # ─────────────────────────────────────────────────────────────────────────────
    # 4.  QUANTILE REGRESSION  (Exercise step 2, Table 12.3)
    # ─────────────────────────────────────────────────────────────────────────────
    print("\n" + "─" * 70)


    print("Step 3 — Quantile regression  (eq. 12.9 / Table 12.3)")

    QUANTILES = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
    FORMULA   = 'gdp_forward ~ gdp_growth + inflation + nfci'

    results = {}
    for q in QUANTILES:
        results[q] = smf.quantreg(FORMULA, df_clean).fit(q=q)
    ols_res = smf.ols(FORMULA, df_clean).fit()

    VARS = [('Intercept','Intercept'), ('gdp_growth','GDP_t'),
            ('inflation','Inflation_t'), ('nfci','NFCI_t')]
    SHOW = [0.05, 0.10, 0.25, 0.50, 0.90]

    print(f"\n{'Variable':<12}", end='')
    for q in SHOW: print(f"  τ={q:.2f} ", end='')
    print("     OLS")
    print("─" * 72)

    for var, label in VARS:
        print(f"{label:<12}", end='')
        for q in SHOW:
            r = results[q]
            t = abs(r.params[var] / r.bse[var])
            s = '***' if t > 2.58 else '**' if t > 1.96 else '*' if t > 1.64 else '   '
            print(f"  {r.params[var]:>5.2f}{s}", end='')
        t = abs(ols_res.params[var] / ols_res.bse[var])
        s = '***' if t > 2.58 else '**' if t > 1.96 else '*' if t > 1.64 else '   '
        print(f"  {ols_res.params[var]:>5.2f}{s}")
        print(f"{'':12}", end='')
        for q in SHOW:
            print(f"  ({results[q].bse[var]:>4.2f})  ", end='')
        print(f"  ({ols_res.bse[var]:>4.2f})")

    print("─" * 72)
    print("* p<0.10  ** p<0.05  *** p<0.01  |  SEs: asymptotic Huber sandwich")


    # ─────────────────────────────────────────────────────────────────────────────
    # 5.  NFCI ASYMMETRY  (Section 12.7.2, Exercise step 3)
    # ─────────────────────────────────────────────────────────────────────────────
    print("\n" + "─" * 70)
    print("Step 4 — NFCI asymmetry  (Section 12.7.2)")

    b05 = results[0.05].params['nfci']
    b50 = results[0.50].params['nfci']
    b90 = results[0.90].params['nfci']
    ratio = abs(b05) / abs(b50)

    print("\nNFCI coefficient across quantiles:")
    for q in QUANTILES:
        coef = results[q].params['nfci']
        se   = results[q].bse['nfci']
        t    = coef / se
        sig  = '***' if abs(t) > 2.58 else '**' if abs(t) > 1.96 else '*' if abs(t) > 1.64 else ''
        print(f"  τ = {q:.2f}: {coef:>7.3f}  (SE {se:.3f})  {sig}")

    print(f"\n  β_f(0.05) = {b05:.3f}")
    print(f"  β_f(0.50) = {b50:.3f}")
    print(f"  β_f(0.90) = {b90:.3f}")
    print(f"  Asymmetry : {ratio:.2f}×")

    # ─────────────────────────────────────────────────────────────────────────────
    # 6.  FITTED QUANTILES
    # ─────────────────────────────────────────────────────────────────────────────
    for q in QUANTILES:
        df_clean = df_clean.copy()
        df_clean[f'gar_{int(q*100):02d}'] = results[q].predict(df_clean)

    # ─────────────────────────────────────────────────────────────────────────────
    # 7.  COVERAGE EVALUATION  (Table 12.4, Exercise step 5)
    # ─────────────────────────────────────────────────────────────────────────────
    print("\n" + "─" * 70)
    print("Step 5 — Coverage evaluation  (Table 12.4)")
    print(f"\n{'τ':<8} {'Nominal%':>10} {'Empirical%':>12} {'|Diff|':>8}   OK?")
    print("─" * 48)
    for q in QUANTILES:
        emp  = (df_clean['gdp_forward'] < df_clean[f'gar_{int(q*100):02d}']).mean() * 100
        diff = abs(emp - q * 100)
        ok   = '✓' if diff < 2.0 else '!'
        print(f"{q:<8.2f} {q*100:>10.1f} {emp:>12.1f} {diff:>8.1f}   {ok}")


    # ─────────────────────────────────────────────────────────────────────────────
    # 8.  CURRENT RISK ASSESSMENT  (Section 12.7.5)
    # ─────────────────────────────────────────────────────────────────────────────
    print("\n" + "─" * 70)
    print("Step 6 — Current risk assessment  (Section 12.7.5)")

    last       = df_clean.iloc[-1]
    q_idx      = df_clean.index[-1]
    gar5_cur   = last['gar_05']
    med_cur    = last['gar_50']
    nfci_cur   = last['nfci']

    # Quarter label helper
    def _qlabel(ts):
        return f"{ts.year}Q{(ts.month - 1) // 3 + 1}"

    # P(GDP<0): interpolate CDF over the 7 estimated quantile values
    # Apply Chernozhukov rearrangement first (Section 12.3.2) to avoid crossing
    qs_arr   = np.array(QUANTILES)
    v_arr    = np.array([last[f'gar_{int(q*100):02d}'] for q in QUANTILES])
    sort_idx = np.argsort(v_arr)
    v_sorted = v_arr[sort_idx]
    q_sorted = qs_arr[sort_idx]
    if v_sorted[0] < 0 < v_sorted[-1]:
        prob_neg = float(np.interp(0.0, v_sorted, q_sorted))
    elif v_sorted[-1] <= 0:
        prob_neg = 1.0
    else:
        prob_neg = 0.0

    print(f"\n  Last obs  : {_qlabel(q_idx)}  (NFCI = {nfci_cur:.2f})")
    print(f"  GaR (5%)  : {gar5_cur:.2f}%")
    print(f"  Median    : {med_cur:.2f}%")
    print(f"  P(GDP<0)  : {prob_neg*100:.1f}%")

    X_stress      = pd.DataFrame({'gdp_growth': [last['gdp_growth']],
                                   'inflation':  [last['inflation']],
                                   'nfci':       [2.0]})
    gar5_stress   = results[0.05].predict(X_stress).values[0]
    print(f"\n  Stress (NFCI=2.0, as in 2008): GaR(5%) = {gar5_stress:.2f}%")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Standard linear regression models the conditional mean $\mathbb{E}\left[y_t \mid x_t\right]=\alpha+\beta x_t$, where $\beta$ captures how $x_t$ affects the average value of $y_t$. Estimated via OLS, this minimizes the sum of squared residuals $\min _{\alpha, \beta} \sum_{t=1}^T\left(y_t-\alpha-\beta x_t\right)^2$. But what if we want to know how $x_t$ affects not just the average, but different parts of the distribution? How does $x_t$ affect the 10th percentile of $y_t$ representing downside outcomes? How does it affect the 90th nercentile renresenting unside outcomes? And crucially, are these effects symmetric?

    Quantile regression, introduced by Koenker and Bassett Jr (1978), provides the answer For a given quantile $\tau \in(0,1)$, the $\tau$-th conditional quantile is modeled as

    \begin{equation}
    Q_\tau\left(y_t \mid x_t\right)=\alpha(\tau)+\beta(\tau) x_t .
    \end{equation}
    """)


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
