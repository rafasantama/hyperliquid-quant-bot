# Hyperliquid Quant Bot

An open-source, volatility-adjusted algorithmic trading bot for the [Hyperliquid](https://hyperliquid.xyz) decentralized exchange. Built with Python, async-first architecture, and real-time Telegram monitoring.

**Status:** Actively running on Hyperliquid testnet. Validated with live order placement, cancellation, and risk management.

---

## What Does It Do?

This bot implements a **Dynamic Dollar-Cost Averaging (DCA)** strategy that is smarter than basic grid bots:

- **Volatility-scaled entries** -- buys more aggressively during high-volatility dips and less during calm markets
- **SMA-guided grid** -- places limit buy orders at statistical levels (sigma bands) below the 200-period moving average
- **Euphoria detection** -- pauses accumulation when price is overextended above the mean
- **Automatic distribution** -- takes profits when price pushes 3 standard deviations above the long-term average
- **Multi-asset** -- runs independent grids for ETH, BTC, or any Hyperliquid-listed perp

All controlled from your phone via **Telegram commands**.

## Architecture

```
main.py                    CLI entry point (test / collect / run / metrics)
  |
  +-- core/
  |     client.py           Async wrapper over Hyperliquid SDK (orders, queries)
  |     config.py           Pydantic settings from .env + TOML
  |     logger.py           Structured JSON logging (structlog)
  |     telegram.py         Telegram bot: alerts, commands (/status /report /orders)
  |
  +-- strategies/
  |     base.py             Abstract strategy interface, order/tick dataclasses
  |     dynamic_dca.py      Volatility-adjusted geometric DCA strategy
  |
  +-- risk/
  |     manager.py          Position limits, drawdown breaker, dead man's switch
  |
  +-- data/
  |     store.py            Parquet read/write with date partitioning
  |     collector.py        WebSocket market data ingestion
  |     metrics.py          Sharpe, Sortino, Max DD, Win Rate, Profit Factor
  |
  +-- tests/                36 unit tests (pytest + pytest-asyncio)
  +-- config/
        settings.toml       Strategy params, risk limits, fee config
        .env.example         Template for secrets
```

## Key Features

### Trading
- **Geometric DCA grid** with configurable sigma levels (0.25x, 0.5x, 1.0x, etc.)
- **Hyperliquid-native** price rounding (5 significant figures) and size precision
- **Order lifecycle** management with client order IDs (cloid) for reliable tracking
- **Stale order cleanup** on every startup -- no orphaned orders

### Risk Management
- **Max position limit** -- caps exposure as a percentage of equity
- **Drawdown circuit breaker** -- halts all trading if equity drops past threshold
- **Dead man's switch** -- uses Hyperliquid's `scheduleCancel` to auto-cancel all orders if the bot crashes
- **Unified account support** -- correctly reads equity from Hyperliquid's unified spot/perp collateral model

### Monitoring (Telegram)
- **Real-time alerts** for order placement, fills, risk events, and errors
- **Interactive commands:**

| Command    | Description                                           |
|------------|-------------------------------------------------------|
| `/status`  | Portfolio snapshot: equity, drawdown, positions, uPnL |
| `/report`  | Full performance report with trade metrics            |
| `/orders`  | Open order grid with distance from market price       |
| `/help`    | List available commands                               |

- **Scheduled reports** -- hourly status + daily digest at midnight UTC
- **Persistent fill tracking** -- all fills saved to Parquet, metrics survive restarts

### Data & Backtesting
- **WebSocket data collection** for trades, L2 book depth, and mid prices
- **Parquet storage** with date partitioning for efficient historical analysis
- **Performance metrics** -- Sharpe Ratio, Sortino Ratio, Max Drawdown, Win Rate, Profit Factor

## Quick Start

### Prerequisites

- Python 3.11+ (3.12 works too)
- A Hyperliquid account ([app.hyperliquid.xyz](https://app.hyperliquid.xyz))
- Testnet USDC from the [faucet](https://app.hyperliquid-testnet.xyz/drip)
- A Telegram bot token (from [@BotFather](https://t.me/BotFather)) -- optional but recommended

### Setup

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/hyperliquid-quant-bot.git
cd hyperliquid-quant-bot

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate     # Windows
# source .venv/bin/activate  # macOS/Linux

# Install dependencies
pip install -r requirements.txt

# Configure credentials
cp config/.env.example .env
```

Edit `.env` with your keys:

```env
HL_SECRET_KEY=0x_your_private_key_here
HL_ACCOUNT_ADDRESS=0x_your_wallet_address_here
HL_ENVIRONMENT=testnet

TELEGRAM_ENABLED=true
TELEGRAM_BOT_TOKEN=your_bot_token_from_botfather
TELEGRAM_CHAT_ID=your_telegram_chat_id
TELEGRAM_STATUS_INTERVAL_MINUTES=60
```

> **How to get your Telegram chat ID:** Send any message to [@userinfobot](https://t.me/userinfobot) on Telegram.

### Run

```bash
# 1. Verify connectivity -- places and cancels a test order
python main.py test

# 2. Start the DCA strategy with risk management + Telegram
python main.py run

# 3. (Optional) Collect raw market data
python main.py collect

# 4. (Optional) View performance metrics
python main.py metrics
```

## Configuration

All strategy and risk parameters live in `config/settings.toml`:

```toml
[general]
log_level = "INFO"
tracked_assets = ["ETH", "BTC"]

[strategy.dynamic_dca]
enabled = true
base_size_usd = 10.0         # Base order size in USD
interval_hours = 1            # Min time between grid refreshes
sma_period = 200              # Long-term SMA lookback (hours)
sma_short_period = 50         # Short-term SMA for euphoria detection
sigma_levels = [0.25, 0.5, 1.0]  # Grid levels as multiples of standard deviation
pause_sigma_threshold = 2.0   # Pause buying above this many sigma
vol_lookback_hours = 168      # Volatility calculation window

[risk]
max_position_pct = 0.50       # Max 50% of equity in any single asset
max_drawdown_pct = 0.05       # Halt trading at 5% drawdown from peak
kill_switch_heartbeat_sec = 60
kill_switch_deadline_sec = 300
```

### How the Grid Works

The bot calculates a 200-period Simple Moving Average (SMA) and standard deviation (sigma) from hourly candles. It then places buy orders at:

```
Order 1: SMA - 0.25 * sigma    (closest to market, ~1-2% below)
Order 2: SMA - 0.50 * sigma    (moderate dip, ~3-5% below)
Order 3: SMA - 1.00 * sigma    (significant dip, ~5-7% below)
```

Order sizes scale logarithmically with distance from the mean, and linearly with current volatility. When volatility spikes, the bot deploys more capital at wider levels -- buying the dip harder when it matters most.

## Running Tests

```bash
# Run all 36 tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=core --cov=strategies --cov=risk -v
```

Tests cover:
- Client order ID generation and parsing
- DCA signal logic (SMA, volatility, grid generation, pause/distribution conditions)
- Risk manager (position limits, drawdown breaker, size reduction)

## Roadmap

This is an MVP designed to validate the core strategy before scaling. Future milestones:

- [ ] **Fill detection via WebSocket** -- currently uses REST polling; WS would catch fills instantly
- [ ] **Spot-Perp Arbitrage strategy** -- harvest funding rates with delta-neutral positions ($10K+ capital)
- [ ] **Maker-Rebate Market Making** -- Avellaneda-Stoikov model for spread capture ($50K+ capital)
- [ ] **Shadow Loop CI/CD** -- champion-challenger model: auto-test parameter variations on testnet, promote winners to mainnet
- [ ] **QuestDB integration** -- replace Parquet with time-series DB for ASOF JOIN backtesting
- [ ] **Docker deployment** -- containerized with health checks and auto-restart
- [ ] **Web dashboard** -- real-time equity curve, order visualization, strategy controls

## Contributing

This project is open for collaboration. Here's how to get involved:

1. **Fork** the repo and create a feature branch
2. **Write tests** for any new functionality
3. Follow the existing code style: type hints, async/await, Pydantic models, structlog
4. Submit a **pull request** with a clear description of what and why

### Good First Issues

- Add more Telegram commands (e.g., `/pause`, `/resume`, `/cancel_all`)
- Implement fill detection via WebSocket subscription instead of REST polling
- Add a `/pnl` command showing daily/weekly/monthly P&L breakdown
- Create a simple web dashboard using FastAPI + HTMX
- Add support for more strategies (mean reversion, momentum, etc.)

## Tech Stack

| Component | Technology | Why |
|-----------|-----------|-----|
| Language | Python 3.11+ | Native asyncio, rich ecosystem |
| Exchange SDK | [hyperliquid-python-sdk](https://pypi.org/project/hyperliquid-python-sdk/) | Official, handles EIP-712 signing |
| Data | Polars + Parquet | 10x faster than Pandas, zero-copy reads |
| Config | Pydantic + TOML | Validated settings, type-safe |
| Logging | structlog (JSON) | Machine-parseable, ELK-compatible |
| Monitoring | Telegram Bot API | Free, instant, works from phone |
| Testing | pytest + pytest-asyncio | Async-native, mocked dependencies |

## Security Notes

- **Never commit `.env`** -- it's in `.gitignore` by default
- The bot uses Hyperliquid's **agent wallet** pattern -- your trading key cannot withdraw funds
- All secrets are loaded via environment variables, never hardcoded
- The dead man's switch ensures orders are cancelled even if the bot dies unexpectedly

## License

MIT License -- use it, fork it, improve it, share it.

---

Built with late nights, testnet USDC, and a belief that quantitative trading shouldn't require a Bloomberg terminal.
