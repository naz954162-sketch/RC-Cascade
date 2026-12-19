# RC-Cascade: risk-controlled edge–cloud Arabic grammatical error correction

Code that produces every number, table and figure of the manuscript
"Risk-Controlled Edge–Cloud Cascading for Arabic Grammatical Error Correction with Calibrated On-Device Edit Tagging".

## Data (not redistributed)
The QALB-2014/2015 corpora (release 0.9.1) are licensed for research use and may not be redistributed. Obtain the official
shared-task files (https://camel.abudhabi.nyu.edu/qalb-shared-task-2015, or the copy distributed with
https://github.com/CAMeL-Lab/arabic-gec under `data/gec/QALB-0.9.1-Dec03-2021-SharedTasks/data`) and set
`QALB_DIR` to that folder. The official splits are used unchanged: QALB-2014 train (training), QALB-2014 dev (design and
calibration, partitioned by document with seed 2026 into F/C1/C2 = 50/25/25 %), and QALB-2014 test, QALB-2015 L1 test and
QALB-2015 L2 test (evaluation only). No QALB text, and no system output on QALB text, is included here.

## Server tier
The SWEET pipeline of Alhafni & Habash (ACL 2025) is used unchanged as the server: the released checkpoints
`CAMeL-Lab/text-editing-qalb14-nopnx` (two passes) and `CAMeL-Lab/text-editing-qalb14-pnx` (one pass), MIT licence.
`code/sweet_server.py` re-implements its sub-word edit application and detokenization (it does not execute the authors'
repository code) and reproduces an M2 F0.5 of 80.1 on QALB-2014 test (80.5 reported).

## Scorer
`code/m2py3/` is a Python 3 port of the NUS M2 scorer (Dahlmeier & Ng 2012), GPL-3 (licence file kept).

## Reproduce
```
pip install -r requirements.txt
export QALB_DIR=/path/to/QALB-0.9.1-Dec03-2021-SharedTasks/data
make reproduce     # prepare -> train (7 device models, ~1 h each on 2 CPU cores) -> SWEET predictions -> experiments -> latency -> paper
make paper         # figure data, tables, macros and PDF from exp_off/*.csv only
make test          # unit tests for alignment, tags, scorer and CRC
make extended      # recall-privacy trade-off, calibration-size and end-to-end experiments
```
Hardware used: 2-core Intel Xeon @ 2.30 GHz, 8 GB RAM, no GPU (see `exp_off/env.json`). Latency must be measured on an
otherwise idle machine (`make latency`).

## Device benchmark on ARM boards and phones
`code/bench_device_arm.py` is the stand-alone device runtime (ONNX Runtime + the `tokenizers` WordPiece model; no PyTorch).
Copy it with `dev_bigru_s0_int8.onnx`, the encoder's `vocab.txt` and a text file of segments (one per line) to a Raspberry Pi,
Jetson or an Android phone (Termux), then run
```
pip install onnxruntime tokenizers numpy
python3 bench_device_arm.py --model dev_bigru_s0_int8.onnx --vocab vocab.txt --segments segments.txt --threads 1
```
It prints cold start, resident and peak memory and p50/p95 latency; measure energy with an external USB power meter
(Pi) or `adb shell dumpsys batterystats` (Android). `make footprint` gives the x86 reference values (`exp_off/footprint.csv`).

## Device confidences
Device confidences are computed one segment at a time, exactly as on the device (`code/repredict_bs1.py`): batched
inference pads the word sequence, and the BiGRU head reads the padding, so a batched confidence would depend on the
other segments in the batch. `code/run_all_bs1.py A` and `code/run_all_bs1.py B` re-run every experiment on two workers.

## Recall--privacy trade-off and calibration size
`code/experiments_rev.py`: edit-type-aware gate, learned deferral ranking and byte budgets (`exp_tradeoff`,
`exp_tradeoff_validity`), and heuristic vs CRC vs RCPS-HB gates at 25--255 calibration documents (`exp_calsize`).
`code/make_tables_rev.py . paper` writes the corresponding tables, figure data and macros.

## Edge--cloud deployment
`code/edge/` holds the HTTPS correction service, the edge client (full pipeline: tagging, deferral, TLS offload, gate),
the artifact exporter and the end-to-end benchmark; see `code/edge/README.md` for Raspberry Pi, Jetson and Android runs,
including energy measurement.

## Layout
- `code/` data preparation, tagger and training, SWEET server, risk control, all experiments, table and figure generators
- `exp_off/` every experiment CSV behind the manuscript (results ledger sources); `logs/` training log
- `data/` split statistics, oracle bound and tag-inventory metadata (no text)
- `audit/` dataset licences, published values used in the related-work table, macro ledger
- `paper/` LaTeX source; `paper/generated/` and `paper/figures/data/` are written by the generators, never by hand

## Licence
Code: MIT (except `code/m2py3`, GPL-3). Data: QALB licence (not included). Figure style: figures4papers (CC BY-NC 4.0, Chen Liu).
