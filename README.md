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
python scripts/benchmark.py --fetch
python tests/history.py
node tests/stress.mjs
```

## Coverage and evaluation

- The December 12, 2026 snapshot starts from 9,075 source rows. Compatible three- and five-round results serve as training or career history. Catchweight, open-weight and BMF bouts can update career features without changing a fighter's listed division. The picker covers 797 recent competitors across 11 divisions, based on their most recent identified weight class and a 730-day activity window.
- Features draw on earlier bout dates and give more weight to recent performances. Calibrated logistic regression estimates the winner symmetrically. Conditional estimates then distribute those win probabilities across decision, KO/TKO and submission outcomes. Five-round method estimates use division base rates selected on the validation set.
- The winner backtest refits for each calendar year using only the preceding years, calibrating its probability scale on the preceding year. On 1,026 bouts scored this way starting in January 2025, it picked 65.0% of winners with a log loss of 0.637, compared with 0.684 for an Elo-only baseline. The released artifact from this branch uses a fresh winner refit through the data snapshot. Method model selection uses 2024 validation data.
- On 597 matched held-out bouts through March 28, 2026, the model scored 67.5% accuracy and 0.615 log loss. The public market quotes scored 70.0% and 0.576. The paired 95% interval for the model-minus-market log loss difference was +0.017 to +0.062. Quote timestamps are unknown. Market quotes are used only for evaluation.

The pinned inputs are the [Greco1899 UFCStats snapshot](https://github.com/Greco1899/scrape_ufc_stats/tree/32a944381ee622963a979cc40fa6a9c12d401f4e), the [mma-ai identity crosswalk](https://github.com/DanMcInerney/mma-ai/tree/ddb426b4d34a048a1d452aa775e46fe82fea8720) and the [Ultimate UFC Dataset market quotes](https://github.com/shortlikeafox/ultimate_ufc_dataset/tree/31d2941509506c9f20e02a5f1de9c253c5289f9c). The raw files stay under the ignored `.data` directory.

## Deployment

`public/` is the static output directory for Cloudflare hosting. The accuracy target and upstream data permissions are still open for public release.
