"""Frozen constants, candidate grid and pass/fail gates.

Fixed before any result exists. Do not change them to improve results.
"""

from dataclasses import dataclass
from itertools import product
from pathlib import Path

# Data
CACHE_DIR = Path(__file__).resolve().parents[1] / "data" / "cache"
KLINES_DIR = CACHE_DIR / "binance" / "1d"
QUOTE_ASSET = "USDT"
DATA_START = "2019-01-01"   # bars before EVAL_START are indicator warm-up
EVAL_START = "2020-01-01"
DATA_END = "2026-11-30"
SEGMENT_GAP_DAYS = 7        # this many missing days starts a new coin
REDENOMINATION_TOLERANCE = 0.01  # open after a shorter gap this close to 10^k x the last close

# Universe, rebuilt on the first day of each month from earlier data only
UNIVERSE_SIZE = 500
UNIVERSE_LOOKBACK_DAYS = 30             # median daily quote volume
UNIVERSE_MIN_QUOTE_VOLUME = 1_000_000.0
UNIVERSE_MIN_BARS = 100

# Exits, never tuned: low <= stop, then close < EMA
ATR_PERIOD = 14
STOP_ATR_MULTIPLIER = 2.0
EXIT_EMA_PERIOD = 20

# Portfolio: long only, weight 1 / max(open positions, MIN_SLOTS)
MIN_SLOTS = 20
MAX_DRAWDOWN_LIMIT = 0.20   # reported, not a gate

# Costs per side (all orders are taker)
TAKER_FEE = 0.001
MAKER_FEE = 0.001           # stated, unused
SLIPPAGE = 0.001
STRESS_SLIPPAGE = 2 * SLIPPAGE
DELIST_SLIPPAGE = 0.05
FUNDING = 0.0               # spot

# Fills: the primary mode first
FILL_MODES = ("close", "next_open")

# Candidate grid
ALL_SETUPS = frozenset({"breakout", "trend_pullback", "volume_surge", "momentum_continuation"})
SETUP_CHOICES = (
    ALL_SETUPS,
    frozenset({"breakout", "momentum_continuation"}),
    frozenset({"breakout"}),
)
SURGE_MIN_CHOICES = (0.10, 0.20, 0.30)
CONSOL_DAYS_CHOICES = (5, 10)
RVOL_CHOICES = (1.2, 1.5, 2.0)     # classic breakout and trend pullback


@dataclass(frozen=True)
class Candidate:
    setups: frozenset[str]
    surge_min: float
    consol_days: int
    rvol: float


GRID: list[Candidate] = [
    Candidate(*values)
    for values in product(SETUP_CHOICES, SURGE_MIN_CHOICES, CONSOL_DAYS_CHOICES, RVOL_CHOICES)
]
N_TRIALS = len(GRID)        # trial count for DSR

# Selection and cross-validation
EMBARGO_DAYS = 120
WF_ANCHOR = "2022-01-01"
WF_TRAIN_DAYS = 730
WF_STEP_DAYS = 90
CPCV_BLOCKS = 10
CPCV_TEST_BLOCKS = 2
FOLDS = 5
BAGS = 20
BAG_BLOCK_DAYS = 20
MIN_TRADES = 30
PBO_BLOCKS = 16
PROFIT_FACTOR_CAP = 10.0

# Permutation tests: permutation i uses np.random.default_rng([SEED, i])
SEED = 20261222
N_PERMUTATIONS = 1000

# PASS needs all of these.
#   at least:  psr, dsr
#   at most:   pbo
#   below:     is_mcpt_p, wf_mcpt_p
#   above:     cpcv_median_pf, wf_net_pf (with both fill modes)
GATES: dict[str, float] = {
    "psr": 0.95,            # benchmark Sharpe 0
    "dsr": 0.95,
    "pbo": 0.20,
    "is_mcpt_p": 0.01,
    "wf_mcpt_p": 0.01,
    "cpcv_median_pf": 1.0,
    "wf_net_pf": 1.0,
}
