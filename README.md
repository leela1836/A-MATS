# A-MATS — Autonomous Multi-Agent Trading System

A-MATS is an open-source, paper-trading research system for Indian (NSE) stocks.
Specialised agents analyse market data, reason about trade ideas, apply risk
checks, journal every decision, and track a virtual paper portfolio — on a
schedule, without a human in the loop.

> **Paper trading only.** A-MATS does not place real orders and is not
> financial advice. It is a research and learning project. Past paper
> performance does not predict real returns.

## What it does

- **Scheduled market scans** via GitHub Actions on NSE trading days:
  pre-open, mid-session, and post-close screen sweeps, plus a light
  position-management loop every 10 minutes during the session
  (`.github/workflows/scan.yml`).
- **Multi-agent analysis**: a LangGraph state machine orchestrates market,
  news, knowledge, and memory agents, followed by reasoning, evaluation,
  risk, and decision engines (`docs/architecture.md`).
- **Deterministic first, LLM second**: screening runs deterministically by
  default; an LLM reasons only on the strongest picks, so quota use is
  deliberate and bounded.
- **Decision journal**: every scan, decision, and outcome is journaled, so the
  track record is auditable after the fact.
- **Paper account**: a persistent virtual portfolio with positions, P&L, and
  an equity curve, restored and saved across scheduled runs.
- **Learning loop**: post-market, a trade validator retrains on the system's
  own closed paper trades and the strategy roster is promoted/demoted on
  results.
- **Dashboard**: a status site (GitHub Pages, `docs/`) and a Next.js frontend
  (`frontend/`) show activity, positions, and performance.

## Architecture

```
GitHub Actions (scheduled scans) ─┐
                                  ├─► LangGraph agent graph
FastAPI backend (app/main.py) ────┘        │
                                           ├─ Market / News / Knowledge / Memory agents
                                           ├─ Reasoning → Evaluation → Risk → Decision
                                           └─ Paper execution → Journal → Reflection/Learning

Next.js dashboard (frontend/) ──► FastAPI REST endpoints
Status site (docs/, GitHub Pages) ◄── generated from journal + paper account
```

Key modules:

| Path | Purpose |
|---|---|
| `app/agents/` | Specialised analysis agents |
| `app/workflows/` | LangGraph orchestration and cycle runner |
| `app/execution/` | Paper broker, realtime runner, accounting |
| `app/journal/` | Decision journal and scan/screen sweeps |
| `app/backtester/` | Deterministic strategy backtesting |
| `app/ml/` | Trade validator training |
| `app/strategies/` | Strategy library and roster |
| `app/collectors/` | Market data collection and indicators |
| `configs/` | Market, risk, agent, and trading configuration |
| `frontend/` | Next.js dashboard |
| `docs/` | Architecture doc and generated status site |

## Run locally

Requirements: Python 3.12.

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in your own keys; never commit .env
uvicorn app.main:app --reload
```

Then open `http://localhost:8000/health`. Useful endpoints:

- `POST /scan` — one autonomous watchlist sweep, journaled
- `POST /screen` — screen the configured universe, pipeline on top picks
- `POST /run/{symbol}` — one trading cycle for a symbol (e.g. `NTPCGREEN.NS`)
- `POST /backtest/{symbol}` — deterministic backtest, no LLM calls
- `GET /journal/decisions`, `GET /journal/equity` — journal and track record
- `GET /paper/account`, `GET /portfolio`, `GET /trades` — paper account

Frontend:

```bash
cd frontend
npm install
npm run dev
```

Tests:

```bash
pytest
```

## Configuration

YAML configuration lives in `configs/` (market, risk, agent, trading).
Secrets (market-data and LLM API keys) are read from environment variables /
GitHub Actions secrets — see `.env.example` for names. No keys are stored in
this repository.

## Disclaimer

A-MATS is experimental research software. It trades only a virtual paper
account, makes no real orders, and its output is not investment advice,
a recommendation, or a solicitation. Markets carry risk; do your own
research before making any financial decision.

## Licence

MIT — see [LICENSE](LICENSE).
