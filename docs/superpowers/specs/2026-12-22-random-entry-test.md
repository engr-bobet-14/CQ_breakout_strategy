# Random-entry test of the classic breakout

Written and committed before any result of this test was computed.

## Why

Shuffling price bars breaks up the quiet runs that the classic breakout needs, so it trades 70 to 83% less on shuffled prices. The two permutation tests therefore say little about this setup alone. This test keeps the real prices and shuffles the entries instead.

**Question:** does entering on the breakout signal beat entering similar coins on a random day of the same month?

## What is fixed

- **Rules:** the `config.json` values, not the best of the 54 candidates: prior surge at least 10%, at least 5 quiet days, relative volume above 1.2. One set, nothing tuned.
- **Exits, costs, weights and period:** as in the main validation (stop at entry - 2 x ATR, then a close below EMA20; 0.2% per side; 1/max(open positions, 20); from 2020-01-01).
- **Score:** net profit factor of the daily portfolio returns, as in the other permutation tests.
- **Draws:** 1,000. Draw i uses `default_rng([SEED, i, 2])`.
- **p-value:** (1 + draws at least as good as the real score) / (1 + draws).
- **Main result:** the matched test with the close fill, against the same limit as the other permutation tests, p < 0.01.

## How a random draw is made

The 151 real trades start on 94 days, up to 11 on one day. Trades that start together tend to win or lose together, so they are moved together. Spreading them out would make the random scores too similar to each other and the p-value too small.

For each real signal day, in date order:

1. Pick a random day of the same calendar month. All of that day's trades move to it.
2. Give each trade a random coin from the similar coins on that day.
3. No coin may be held twice at once, as in the engine. On a clash, draw again.

**Similar coin (matched test):** in the universe, up 10% or more over 63 days (and not above the strategy's maximum), close above EMA20, and in the same third of ATR / close as the real trade. The thirds are cut over all such coins and days of that month.

What is left to test is the trigger: the quiet phase, the new 20-day high and the volume. If a month has no day with enough matches, the volatility third is dropped, then the surge and EMA20 conditions. The report counts how often.

**Also reported, not decisive:** the next-open fill, and a loose test with any coin of the universe in the same month.

## Limits stated in advance

- The data has been seen: the validation already showed a net profit factor above 1 for this setup. A low p-value here is a clue, not proof.
- The month is taken as given, so skill at trading in the right months is not credited.
- Signals on neighbouring days are moved independently, although they may be related.
- With 94 separate days, only a large edge can be detected. The report shows the profit factor that would have been needed.

## Added after the first result

The first run gave p = 0.58 for the main version. It also showed a flaw in the design: a month that contains breakouts is usually a month in which prices rose, so random entries made before the breakout profit from hindsight. Two versions without this were added. They do not replace the main result:

- **After the signal:** each signal day moves to a random day among the 30 days from it on.
- **Same day:** the day stays, only the coins are random.
