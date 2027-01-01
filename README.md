# BotTrade

Futures trading research for MNQ and MGC, with strategy experiments, account simulations, paper-trading tools, and NinjaTrader adapters. Historical results are simulations and do not establish future profitability or evaluation qualification.

## Repository guide

| Location | Contents |
| --- | --- |
| `experiments/` | MNQ and MGC strategy research, runners, audits, and experiment tests |
| `research/` | Experiment specifications and research log |
| `paper_trading/` | Paper-trading kernel, signal models, safeguards, and parity checks |
| `ninjatrader/` | NinjaTrader research adapters and setup instructions |
| `tests/` | Tests for the root Python modules |
| `docs/` | Strategy specifications, operating notes, and historical research |
| Root Python files | Shared backtesting engines, strategy modules, data tools, and command-line runners |

The running Eval 003 EQ25_1 strategy and its latest research are maintained separately in local NinjaTrader and Trading bot directories. They are not part of this repository snapshot. Local credentials, market data, account state, and generated outputs are excluded from Git.

## Setup and testing

Use Python 3.13 and the project virtual environment. Research modules use NumPy, pandas, and timezone data. Databento is only needed for its data tools.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy pandas tzdata
.\.venv\Scripts\python.exe -B -m unittest discover -v
```

Two existing tests in `experiments/test_breach_only_engine.py` fail under the current engine configuration. See [research history](docs/research-history.md) for model assumptions, historical results, and detailed examples. Earlier examples that reference root-level test modules should use the `tests.` package prefix.

## Documentation

- [NinjaTrader adapter guide](ninjatrader/README.md)
- [Paper trading](paper_trading/README.md)
- [Discord reporter](docs/DISCORD_REPORTER.md)
- [Strategy suite](docs/STRATEGY_SUITE.md)
- [ICT research](docs/ICT_STRATEGY.md)
- [Historical research and operating notes](docs/research-history.md)

Market data requests may incur charges. Obtain a cost estimate and approval before downloading paid data.
