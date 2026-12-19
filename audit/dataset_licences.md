# Dataset licences (Dataset Policy record)

## QALB-2014 / QALB-2015 (Qatar Arabic Language Bank shared-task releases), release 0.9.1
- Official source: https://camel.abudhabi.nyu.edu/qalb-shared-task-2015 (data via a request form).
- Copy used in this build: `data/gec/QALB-0.9.1-Dec03-2021-SharedTasks` inside the CAMeL-Lab/arabic-gec repository
  (https://github.com/CAMeL-Lab/arabic-gec, repository code under MIT), i.e. the official files with the official
  train / dev / test splits (QALB-2014 train, dev, test; QALB-2015 L1 test; QALB-2015 L2 test).
- Papers to cite: Mohit et al. 2014 (doi:10.3115/v1/W14-3605); Rozovskaya et al. 2015 (doi:10.18653/v1/W15-3204).
- Licence: QALB Shared Task Data Release licence -- research and evaluation use; no redistribution; citation of the QALB papers required.
- Verdict under the 1st-round Dataset Policy: **REJECTED by default** (form-gated, no redistribution).
- Override: the user stated they hold licensed copies and chose QALB (AskUserQuestion answer, 2026-12-03), and on 2026-12-06
  explicitly asked for the official QALB splits and the M2 scorer. The data are therefore used, but **not redistributed**:
  the code release contains scripts and document-index files only, and the Data Availability statement says so.
- The earlier pooled third-party Hugging Face copies are no longer used for any reported number.

## Pretrained models
- asafaya/bert-mini-arabic (Safaya et al. 2020): Hugging Face model card; used for fine-tuning the device taggers.
- CAMeL-Lab/text-editing-qalb14-nopnx and CAMeL-Lab/text-editing-qalb14-pnx (SWEET, Alhafni and Habash, ACL 2025):
  released checkpoints, MIT licence (per the arabic-gec repository); used unchanged as the server tier.

## Scorer
- NUS M2 scorer (Dahlmeier and Ng 2012), GPL-3; ported to Python 3 in `code/m2py3/` with its licence file kept.
