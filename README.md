# WC Super-Sub Critique — Layer 3

Independent critique of the Players-Goals experiment path claiming substitutes score ~2× per minute vs starters in every World Cup since 1970.

**Verdict: RED** — The per-minute rate-ratio pattern is real and fully reproducible, but two critical flaws prevent the claim from being promoted as stated.

## Critical Findings

1. **WC-1970 fails the null when ET goals are properly excluded**: WC-1970's rate_ratio drops from 1.197× to **0.776×** (below 1.0) when extra-time goals are excluded but sub-minutes remain capped at 90. The "every tournament" claim depends on counting ET goals without counting ET minutes.

2. **Scoreline confound**: Substitutes score 29.6 minutes later on average than starters (mean 77 vs 48 min, p<10⁻⁵⁰). 67% of sub goals occur in minutes 75–90 vs only 20% of starter goals. Subs are deployed in trailing/chasing game states — the rate advantage measures deployment context, not scoring ability.

3. **WC-2022 gap**: The dataset skips WC-2022 entirely. "Every tournament since 1970" is literally untestable for 1 of 14 purported tournaments.

4. **Early-era n too small**: WC-1970 and WC-1974 (k=5 sub goals each) are not individually statistically significant (p=0.41 and p=0.31).

## Reproduce

```bash
cd src
python3 critique_independent.py   # full test suite
python3 critique_chart.py          # generate hero chart
```

Requires: `pandas numpy matplotlib scipy` and the original datasets symlinked or available in `../data/`.
