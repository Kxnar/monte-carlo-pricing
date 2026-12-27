# Quiet timing repeat, fixed before timing

Replay **64 pairs** on every one of the 80 v2 contracts, all five methods,
including all misses. The primary comparison is still the rule versus the
fitted Sobol control on the original 24 new puts. Take the budgets, rule,
slopes, pass flags and seeds from v2. Never reselect or rescore. Use the
source at 2c8e4ab, checked against the hashes in the v2 record. Separately
compare that revision with main at 0b91b5b on **N01, N07, N13 and N19**
(every sixth ID from the first), 64 alternating pairs for all five methods.

* Use the exclusive benchmark lock. Start after 120 seconds of one-minute
  load below 1 on mains, sampled every second. Pin one thread to logical CPU
  14 on core 7. Record the governor and load. Pause above 2.5. No other
  work by this runner during timing.
* Discard one warm-up per method. Use v2's method order on even trials
  and reverse it on odd trials. Run repeat prices first with setup reused.
  In a second pass per contract measure fresh setup plus the first price,
  holding the published slope fixed. Also time the original slope fit at
  the selected budget separately and show the cost of including it.
  No budget search or process startup in any ratio.
* For the separate revision check, alternate which revision goes first
  within each method. Measure preparation and repeat pricing separately.
* Use medians of paired wall time ratios (control divided by split).
  Summarise comparable cases by median and minimum. Keep raw times and
  flag noncomparable rows. Give 95% percentile intervals from 10,000
  bootstrap draws resampling adjacent forward/reverse trial pairs within
  each contract (seed 20261227). Hold contracts fixed. These intervals
  measure timing variation, not generalisation to other contracts.
* Compare the new panel with the published counts and ratios, naming any
  reversals. Update the README sentence only if the repeat ratio rounded
  to one decimal changes.
