# Judge Bias Report

## Position Bias

*Total cases:* 10
*A wins when first (run1):* 6/10 (60.0%)
*B wins when first (run1):* 4/10 (40.0%)
*Ties when first (run1):* 0/10 (0.0%)

A perfectly unbiased judge would win roughly 50% of the time regardless of position. A significant deviation (>55%) suggests position bias.

## Length Bias

*Longer answer chosen:* 6/10 (60.0%)
*Cases considered:* 10

If the longer answer wins disproportionately often, the judge may have a length bias. The rubric emphasises content quality over verbosity to mitigate this.

## Swap Consistency & Win Rates

*Swap consistency rate:* 50.0%
*A win rate after swap:* 50.0%
*B win rate after swap:* 30.0%
*Tie rate after swap:* 20.0%

## Mitigation Recommendations
- **Position bias**: Always perform swap‑and‑average on pairwise evaluations. This neutralises ordering effects.
- **Length bias**: Instruct the judge to ignore length and style explicitly (already done in the prompt). Consider normalising answers (strip markdown, trim whitespace) before judging.
- **Self‑enhancement & style biases**: Use a judge model different from the answer generator and remove stylistic cues.