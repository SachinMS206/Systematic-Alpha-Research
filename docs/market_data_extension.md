# Market-price research extension

This optional module demonstrates how to extend the engineering framework to independently obtained market-price data. It is **not** the competition strategy and has not been evaluated on real market prices in this revision. No market performance claim is made.

## Data contract

Provide a CSV with one `date` column and at least two asset columns of positive, adjusted closing prices, aligned to common trading dates in ascending order. Use a data source that allows your intended use, document the source and adjustment convention, and avoid survivorship-biased asset selection. Do not commit raw data without appropriate permissions.

```text
date,asset_a,asset_b,asset_c
2020-01-02,100.0,105.0,98.0
2020-01-03,101.0,103.0,99.0
```

The rows above are format examples only. Supply enough observations for the chosen lookback plus three additional dates.

```bash
python scripts/run_market_backtest.py --prices data/prices.csv --lookback 20 --cost-bps 5
```

## Baseline

At close t, calculate each asset's trailing return, rank the cross-section, and target 50% long / 50% short gross exposure. Execute at the following close; the first exposed close-to-close return ends at t+2. Charge a configurable cost in basis points on the full change in drift-adjusted portfolio weights. Cash earns zero. Report a daily ledger, total return, annualised volatility and Sharpe (zero risk-free rate), maximum drawdown and mean turnover.

## Limitations

This is a transparent research benchmark, not a deployable trading engine. It assumes equal access to closing prices, continuous rebalancing at the specified closes, no market impact, no short-sale or financing constraints, and no taxes. Weight changes model proportional costs rather than an order-book fill simulation. Annualisation assumes a daily panel with approximately 252 trading observations per year. The selected universe and data adjustment policy must be justified separately. A real study should pre-register the lookback and cost assumptions, use untouched test windows, assess sensitivity and compare with independent baselines. Tests use deterministic toy prices only.
