# UFCSim

UFCSim estimates win, finish-method and finish-round probabilities for three- and five-round matchups between two UFC fighters in the same weight class.

## Run locally

Serve the included model and open http://127.0.0.1:8000.

```sh
python -m http.server 8000 --bind 127.0.0.1 --directory public
```

To recreate and test the snapshot with Python 3.12 or later and Node:

```sh
python -m pip install -r requirements.txt
python scripts/train.py --fetch
python scripts/audit_history.py
python scripts/benchmark.py --fetch
python tests/history.py
node tests/stress.mjs
```

## Coverage and evaluation

- The December 12, 2026 snapshot starts from 9,075 source rows. Compatible three- and five-round results serve as training or career history. Catchweight, open-weight and BMF bouts can update career features without changing a fighter's listed division. The picker covers 797 recent competitors across 11 divisions, based on their most recent identified weight class and a 730-day activity window.
- Features draw on earlier bout dates. Winner training also gives more weight to recent bouts across the dataset and shrinks coefficients to reduce overfitting. The conditional model blends fighter-specific decision and finish distributions with weight-class base rates.
- The historical and market replays share one data path. For each test year, both models fit on earlier dates, fighter ID mapping uses bouts dated before January 1, and the replay excludes the modern profile file. Each card uses performance records strictly earlier than its fight date. Winner calibration estimates a probability scale over the preceding 365 days using coefficients trained before that window. Live matchup weights are fitted separately through the latest snapshot. The 2025–2026 evaluation dates have been used in previous checkpoints.
- Across 1,026 replayed bouts, winner accuracy was 64.4% and log loss was 0.654, versus 62.7% and 0.657 for the previous winner fitting settings on the same inputs. The 95% paired interval for the winner log loss change was −0.0072 to +0.0011. Three-round conditional log loss went from 1.472 to 1.465 and five-round loss from 1.943 to 1.846. Joint winner, method and round log loss fell from 2.172 to 2.157 with the same winner probabilities (paired 95% interval for the change of −0.025 to −0.006). The bootstrap resamples entire event dates.
- Across 597 matched bouts through March 28, 2026, the model scored 65.1% accuracy and 0.641 log loss. The quote benchmark scored 69.6% and 0.576. The paired 95% interval for the model-minus-benchmark log loss difference was +0.039 to +0.091. Quote timestamps are unknown. Both scores give exact 50/50 picks half credit. Quotes enter evaluation only.
- The historical audit matched 8,375 of 8,690 usable bouts against two copies of UFCStats. Every matched result agreed on winner, method, ending round and clock. Of 8,374 bouts with comparable stats, 3,244 had control-clock differences of up to six seconds and two bouts had larger or non-clock differences documented in the audit. The remaining 315 bouts were outside the cross-check. The benchmark also verifies that the model and replay use identical source files. This is a cross-check of snapshots, whose corrections may postdate the actual events.

The pinned inputs are the [Greco1899 UFCStats snapshot](https://github.com/Greco1899/scrape_ufc_stats/tree/32a944381ee622963a979cc40fa6a9c12d401f4e), the [mma-ai identity crosswalk](https://github.com/DanMcInerney/mma-ai/tree/ddb426b4d34a048a1d452aa775e46fe82fea8720) and the [Ultimate UFC Dataset market quotes](https://github.com/shortlikeafox/ultimate_ufc_dataset/tree/31d2941509506c9f20e02a5f1de9c253c5289f9c). The raw files stay under the ignored `.data` directory.

## Deployment

`public/` is the static output directory for Cloudflare hosting. The accuracy target and upstream data permissions are still open for public release.
