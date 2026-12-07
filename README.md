# Financial AI Agent Workbench for Forecasting and Risk Management

An offline FastAPI workbench for testing whether five-session benchmark forecasts and auditable agent decisions improve the risk of an equal-weight equity portfolio. It adapts the agent registry, structured review, audit trail, tuning, and replay patterns from the [Microgrid Supervisory Agent Workbench](https://github.com/nianlee0306/microgrid-agent-workbench-main).

## Run locally

Use Python 3.12. The four views, models, audit, replay, and CSV/JSON exports work with local rules and locally imported data after dependencies are installed.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

On macOS or Linux, activate with `source .venv/bin/activate`. You can also run the virtual environment’s Python executable directly. [Open the local workbench](http://127.0.0.1:8000).

| View | Workflow |
| --- | --- |
| Agent Workspace | Select a dataset, holdings, benchmark, chart window, decision date, forecast, and agent. Run a review or ask a question about the available evidence. Expand each tool call to inspect its inputs and output. |
| Portfolio & Hedging | Inspect equal weights, trailing beta, and five-session scenario risk for each candidate. Move the slider to preview a ratio. Apply the manual ratio or the agent proposal to compare a standalone historical hold with the unhedged control. |
| Market Replay | Build a replay for a selected strategy or open a finished evaluation. Play, pause, reset, change playback speed, or jump to a session. The replay route returns observations, portfolio marks, decisions, and evidence through the cursor. |
| Evaluation | Select the models, agent, backend, strategies, and test period. Configure costs and partitions under **Study settings**. Export the full JSON report or a ZIP of CSV tables. |

Use **Load synthetic fixture** for an explicit integration sample. It generates invented weekday prices for `SIM-*` symbols with a fixed seed. The app labels the dataset and its reports as synthetic.

## Import data and preserve provenance

### Adjusted equities and ETFs

Import a UTF-8 daily CSV in long format through **Import data** or the CLI. Each selected basket needs its benchmark and at least one long instrument. The standard benchmark is SPY and the preferred initial basket is QQQ, DIA, and IWM. XLK, XLF, XLE, XLV, AAPL, MSFT, AMZN, and other symbols can be included or selected. For other markets, supply the benchmark and use a common currency and session calendar.

```csv
Date,Symbol,Adj Open,Adj Close
2020-01-02,SPY,306.70,308.08
2020-01-02,QQQ,205.91,207.04
```

The two illustrative CSV rows show the file format. A real experiment needs a multi-year archive. An alternative format supplies `Open`, `Close`, and `Adj Close`. The importer derives the adjusted open by multiplying the raw open by `Adj Close / Close`. Supply bare `Open` and `Close` only when both series already incorporate splits and distributions, and set `--adjusted` or the equivalent checkbox.

```powershell
python -m app.cli import-csv market.csv --label "US equity ETFs" --source "Vendor daily total-return OHLC snapshot" --download-date 2026-12-07
python -m app.cli import-csv --single SPY=spy.csv --single QQQ=qqq.csv --label "SPY and QQQ" --source "Vendor archive"
```

The import saves original bytes, file SHA-256 hashes, source metadata, the optional source download date, import time, normalised data hash, and per-series coverage. Use the recorded dataset ID and preserve the precise raw files. Alignment trims to common coverage and rejects missing sessions seen for some, but absent for others, within that coverage. Sessions absent from all selected series require an upstream calendar check. Adjusted price inputs should include completed sessions and reliable corporate-action adjustments.

### Kenneth French daily series

Download a daily **Industry Portfolios** CSV ZIP and a daily **Fama/French 3 Factors** or **5 Factors** CSV ZIP. The importer takes the value-weighted industry table, removes the library’s missing-value sentinels, converts percentage returns to decimals, and reconstructs `MARKET = (Mkt-RF) + RF`. It retains additional factor columns in the normalised data. These reports simulate synthetic portfolio and hedge exposures using the published research series. [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html).

```powershell
python -m app.cli import-french --industries 10_Industry_Portfolios_daily_CSV.zip --factors F-F_Research_Data_Factors_daily_CSV.zip --download-date 2026-12-07
python -m app.cli list
```

French returns are reconstructed and can be revised. The lag below models execution on a return-only series. Claims about contemporaneous availability require an independently sourced archive that captures publication dates and revisions. Save the raw vintage alongside each set of French experiment results.

### Optional Yahoo Finance downloader

Use the downloader where your use of Yahoo Finance data is permitted. Install the optional dependencies and set `WORKBENCH_ENABLE_YAHOO=true` in the project’s `.env`. The downloader requests adjusted daily OHLC, saves the returned adjusted open and close for each symbol, and records the yfinance version and retrieval date. The user-specified end date is inclusive. Missing or failed instruments fail the import. [yfinance project and data usage notes](https://github.com/ranaroussi/yfinance).

```powershell
python -m pip install -r requirements-yahoo.txt
python -m app.cli download --symbols SPY QQQ DIA IWM --start 2005-01-01 --end 2025-12-31
```

## Inference backends

**Local rules** runs deterministic reviews and hedge selection. It is the default in the UI and sample batch configuration.

**Ollama** uses the upstream Qwen2.5 0.5B Base checkpoint quantised to Q4_K_M. The adapter verifies the full upstream manifest SHA-256 `24c564a74dea9d1925af145aaf8c5947b74de74a8c53c5125214351b97c7e05a`. The checkpoint carries Qwen’s general language pretraining. The application sends a stateless raw JSON-generation request directly to the loopback daemon using the current evidence and instructions. This direct path runs independently of MCP, prior microgrid sessions, adapters, and chat templates. [Official Ollama model tags](https://ollama.com/library/qwen2.5/tags) · [Qwen2.5 0.5B Base checkpoint](https://huggingface.co/Qwen/Qwen2.5-0.5B).

```powershell
ollama pull qwen2.5:0.5b-base-q4_K_M
ollama list
```

Start Ollama if it is not already listening. Select the Ollama backend in Agent Workspace or Evaluation. `WORKBENCH_OLLAMA_URL` sets the local daemon address when using a different port. Model temperature is zero and the study seed is recorded. Ollama’s response schema fixes the required citations and constrains the action to the hedge grid. The backend validates both providers’ outputs and shows the selected candidate’s calculated risk and costs alongside the model explanation. The small Base checkpoint can return weak or incomplete reasoning. Each invalid or unavailable decision uses the deterministic candidate policy, with a recorded fallback reason.

**Configured API** accepts an OpenAI-compatible Chat Completions endpoint with JSON mode, `seed`, `temperature`, and `max_completion_tokens`. Copy `.env.example` to `.env` and set `WORKBENCH_API_BASE` (including the provider’s `/v1` prefix), `WORKBENCH_API_MODEL` and `WORKBENCH_API_KEY`. When this backend is selected, the review sends the current evidence and any unmasked question to that endpoint. The optional API backend uses the same local decision validation.

Batch evaluation masks calendar dates and ticker identities by default. Its masked prompt uses anonymous asset labels and excludes free-text questions, real dates, and dataset names. Distinctive patterns may still identify a historical event. Each completed response is cached by the provider/model identity, prompt evidence, schema, seed, and generation options. **LLM cache only** reuses these records and uses deterministic fallbacks for cache misses. Preserve `models/llm/` with an experiment’s replay artifacts if exact model outputs are needed. Treat local model caches as trusted local files.

## Experimental protocol

### Timing and forecasts

| Data | Decision and execution | Forecast target |
| --- | --- | --- |
| Adjusted ETF/equity prices | Decide after session `t` closes. Execute at the next adjusted open (`t+1`). Mark daily at adjusted opens. | Five open-to-open return intervals beginning at the entry open and ending at the open of `t+6`. |
| French daily returns | Decide using the observation dated `t`. Execute at the following session’s close (`t+1`). The return dated `t+1` is excluded from the new hedge. | Five close-to-close intervals with returns dated `t+2` through `t+6`. |

Rebalance every five observed trading sessions anchored to the first eligible test decision. This is a trading-week convention, so holiday weeks can move the weekday. A test subrange uses the same anchored schedule and only includes holds whose decision and last mark both fit inside the requested range. Each experiment starts with an endowed long sleeve and a flat overlay.

The common baseline features use trailing daily and multi-session portfolio/benchmark returns, moving-average gaps, volatility, RSI, momentum, correlation and beta. The benchmark targets are the compounded simple return and `sqrt(sum(r_i²))` over the five execution intervals. Historical mean uses the training-label means. EWMA projects a 20-session span over 60 observed execution returns. Random Forest and XGBoost each train a return regressor and a volatility regressor with fixed CPU seeds.

Default partitions are 2005–2015 training, 2016–2018 validation, and 2019–2025 testing. When these periods cannot supply the required observations, the application uses a recorded chronological 60/20/20 split or accepts explicit ordered boundaries. The engine purges targets ending beyond each partition. It uses the earlier validation block to select tree hyperparameters by training-scale-normalised MAE and a later validation block to estimate 90% empirical absolute-error bands. The selection/calibration boundary also purges overlapping labels. Tree models use the training rows, causal features, and no fitted feature scaling. The test set stays held out. Predictions and test outcomes are joined after policy inference and simulation.

### Hedge policies and accounting

| Strategy | Decision rule |
| --- | --- |
| No hedge | Hold the equal-weight long control. |
| Fixed ratio | Set the configured target ratio each rebalance. |
| Rolling minimum variance | Choose the grid point closest to the portfolio’s trailing 60-session beta. |
| Forecast + rules | Maximise estimated mean net return less volatility and 0.25 times positive CVaR. |
| LLM without forecast | Give the selected agent the same historical evidence and historical candidate scenarios, with forecast fields omitted. |
| Forecast-informed agent | Give the selected agent the same forecast, forecast-conditioned candidate method, and grid as the rules policy. |

Candidates are in `[0, 1]` and capped by the configured gross exposure. The candidate risk window is 60 known execution returns. Five-session historical scenarios come from overlapping windows in that sample. In forecast-informed scenarios the standardised historical market returns are rescaled to the predicted five-session volatility and shifted to the predicted return. The long portfolio’s beta and historical residuals map those scenarios to portfolio returns. Candidate costs approximate turnover using the previous target, the observed long turnover, and the proposed holding-period carry. Each policy accumulates its own realised state and costs.

At each rebalance the long sleeve starts at 100% of pre-cost NAV and short notional is `h × NAV`. The short position keeps constant benchmark shares until the next rebalance. The long sleeve is marked at the same time and reset to equal weights each session. In the absence of costs the resulting holding-period return is exactly the long sleeve’s compounded return less `h` times the benchmark’s compounded return. The simulator charges these costs and records them separately.

- **Transaction costs** apply to dollars traded. The default short-overlay cost is 5 bp per traded dollar and the default long cost is zero. Long turnover includes drift rebalancing and resizing the sleeve at a hedge reset. The initial long allocation is endowed and the initial short trade incurs its configured cost.
- **Borrowing** defaults to 30 annual bp on daily marked short notional. Funding is a configurable annual net financing rate applied to collateral. Annual carry uses 252 sessions.
- **Dividends** are included in adjusted ETF and French total returns, so the short overlay bears their economics through its marked price. An additional annual dividend surcharge is zero by default and can be used for a separately specified sensitivity case.
- **Gross exposure** at rebalance is `1 + h` before charges, and can drift with prices during the hold. The collateral fraction defaults to 1× the short notional and sets the financing charge base. The prototype assumes available borrow and collateral, excludes margin calls and taxes, and stops an experiment if NAV reaches zero. The last position is marked at the terminal session without a separate liquidation trade.

Portfolio Apply runs a standalone hold from a flat overlay and preserves its decision in the local audit log. Realised results appear only when the archive contains all five marks. The prospective estimates above the comparison use loaded historical and forecast evidence.

### Metrics and test cohorts

Forecast metrics include MAE and RMSE for return and volatility, return directional accuracy, and empirical interval coverage. Financial metrics include compounded/annualised return, annualised sample volatility, Sharpe, Sortino, peak-to-trough drawdown, empirical 95% historical VaR and CVaR in loss units, portfolio/hedge turnover, and itemised fees. Hedging effectiveness is `1 − Var(policy returns) / Var(paired unhedged returns)`. The daily risk-free rate comes from the configured annual rate. Cost totals are in units of starting NAV.

Agent metrics include the rate of decisions accepted before fallback, evidence-ID consistency for available responses, fallback frequency, cache hits, and mean live inference latency. Evidence consistency measures citation linkage against the supplied evidence. Semantic quality of free-form explanations is a separate research question.

Presets cover the COVID-19 market crisis window (19 February–29 May 2020) and the 2022 calendar-year downturn. Other realised sessions are grouped by trailing 20-session annualised market volatility, with 25% as the fixed threshold. Condition rows use realised mark dates and can stitch noncontiguous periods. Forecast observations carry the condition of their label end. Synthetic fixtures use explicitly synthetic volatility groups. Observed policy rankings depend on the historical sample and the specified costs and execution model.

## Batch runs and exports

Use an imported dataset ID in the sample configuration or supply it via `--dataset`. The examples assume a dataset with the prescribed coverage.

```powershell
python -m app.cli train --config experiments/configs/research.json --dataset YOUR_DATASET_ID
python -m app.cli evaluate --config experiments/configs/research.json --dataset YOUR_DATASET_ID
python -m app.cli evaluate --config experiments/configs/research.json --dataset YOUR_DATASET_ID --start 2020-02-19 --end 2020-05-29 --backend ollama
python -m app.cli evaluate --config experiments/configs/research.json --dataset YOUR_DATASET_ID --start 2022-01-01 --end 2022-12-31 --backend ollama
```

Results land in `experiments/results/<id>/`. The JSON contains all tables and the run manifest. The CSV bundle includes configuration, raw data provenance, daily marks, forecast observations and scores, strategy/condition results, decisions, and tool-call records. `WORKBENCH_HOME` relocates raw data, normalised inputs, logs, caches, and results. Review audit entries are in `logs/audit.jsonl`.

For a replication, pin the source revision and raw input hashes, retain the exact configuration and software versions from `report.json`, and preserve the local LLM response cache where used. The software manifest records the app source hash, Python and numerical package versions. The training cache is keyed by the dataset, basket, planned partitions, model, seed and software manifest.

## Test

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Tests cover adjusted returns and factor import, hedge timing and costs, risk metrics, purged chronological splits, future-data perturbations, constrained agent responses and cache replay, paired backtests, API endpoints, and exports. Test datasets are explicitly simulated.
