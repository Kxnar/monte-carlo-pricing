# Does the command deliver the error you ask for?

`mcpricing asian --error 0.0001` prices an Asian put to a requested standard error. It runs a pilot of 4,096 paths, computes the number of paths from it, and prices from fresh paths. This study asks whether the answers are as good as requested.

**Mostly yes. Over 6,961 calls on 14 Heston contracts, the root mean square error is at or below the target in 49 of the 50 cells that gave an answer. The exception is the contract whose variance is carried by rare paths.**

| Contract | Target | Calls | Refused | Error / target | Largest reported error / target | Paths, median | CPU seconds, median |
|---|---:|---:|---:|---:|---:|---:|---:|
| A, at the money | 0.0001 | 200 | 0 | 0.53 | 1.00 | 4,096 | 0.09 |
| A, at the money | 0.00001 | 70 | 0 | 0.99 | 1.20 | 136,272 | 0.74 |
| B, strike 80 | 0.0001 | 200 | 0 | 0.81 | 1.30 | 38,612 | 0.31 |
| C, strike 80 | 0.0001 | 59 | 0 | 0.87 | 1.95 | 141,562 | 0.81 |
| C, strike 80 | 0.00001 | 200 | 192 | 1.31 | 1.96 | 3,466,731 | 17 |
| D, ten years, at the money | 0.001 | 23 | 0 | 0.78 | 1.35 | 24,367 | 3.0 |
| D, ten years, at the money | 0.0001 | 10 | 2 | 0.85 | 0.98 | 2,868,180 | 154 |

[All 51 cells](table.md). The error is the price minus [the recorded reference](../heston-reference-v1/FINDINGS.md), so it includes the time-stepping bias. For the one-year contracts a target of 0.0001 takes 0.08 to 0.8 CPU seconds.

## Where it falls short

- **The pilot can be fooled.** In case C at strike 80 a few paths carry most of the variance. A pilot that misses them asks for too few paths, and the reported standard error is then up to 1.96 times the target. The command prints a warning above 1.25 times.
- **Refusals select the lucky pilots.** A call that needs more than 2^22 paths is refused here (2^24 in the command). In that same contract at 0.00001, 192 of 200 calls were refused. The eight that went through are those whose pilot looked calm, and they give the one cell above its target, 1.31.
- **Ten years is hard.** At 0.0001, strike 60 was refused 200 times out of 200 and strike 80 182 times.
- **Loose targets give overconfident intervals.** At targets of 0.01 and 0.001, case C at strike 80 uses 4,096 paths, the minimum. The reported 95% intervals then hold the reference in 85% and 86% of the calls. The error is still far below the target.
- **Below 0.00001 there is no simulation.** Such requests go to the deterministic recursion at its default settings, which are not part of this study. In case C they are off by 0.000001 in price, so asking for less than that does not give it. The recorded references use finer settings.

## How it was run

The grid was fixed first: every Heston contract of [split-v1](../split-v1/FINDINGS.md) at targets 0.01, 0.001 and 0.0001, and 0.00001 for the one-year ones. Each cell has 10 to 200 calls, set beforehand from the time of one discarded call. With ten calls the root mean square error is itself uncertain by about 22%.

Windows 11, Intel Core i9-10900K, one thread, NumPy without the compiled code. Other studies were running at the same time, so the CPU times are rough.

```sh
python benchmarks/target_study.py run --output results/target-error-v1
python benchmarks/target_study.py report --output results/target-error-v1
```
