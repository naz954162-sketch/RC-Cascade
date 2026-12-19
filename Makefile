# Every target runs from the repository root; scripts expect the code under ./code and write results to ./exp_off.
# RC_WORKDIR is the scratch folder for caches (models, predictions); QALB_DIR points to the licensed QALB 0.9.1 data folder.
PY ?= python3
export RC_WORKDIR ?= $(CURDIR)
SEEDS = [0,1,2,3,4]
reproduce: prepare train sweet experiments latency footprint paper
prepare:     ; $(PY) code/prepare_official.py
train:       ; $(PY) -c "NAMES=['dev_bigru_s%d'%s for s in range(5)]+['dev_linear_s0','gector_mini_s0']; exec(open('code/run_train_off.py').read())"
sweet:       ; $(PY) -c "exec(open('code/sweet_server.py').read()); run()"
experiments: ; $(PY) -c "exec(open('code/experiments_off.py').read()); exp_main_off($(SEEDS), gector_seeds=(), tag='_s01234'); exp_gector_off(0)" && \
               $(PY) -c "exec(open('code/run_rest_off.py').read())" && \
               $(PY) -c "exec(open('code/experiments_off.py').read()); exp_m2_extra($(SEEDS), cfgs=((0.20,0.5),(0.10,0.5))); exp_grid_off($(SEEDS))"
latency:     ; $(PY) -c "exec(open('code/run_latency_off.py').read())"
footprint:   ; $(PY) -c "exec(open('code/run_footprint_off.py').read())"
paper:       ; $(PY) code/make_figures_off.py exp_off paper/figures/data && $(PY) code/make_tables_off.py . paper && cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
extended:    ; $(PY) code/repredict_bs1.py && $(PY) code/repredict_bs1.py --fp32 && \
               $(PY) -c "exec(open('code/experiments_rev.py').read()); exp_tradeoff($(SEEDS)); exp_tradeoff_validity($(SEEDS)); exp_calsize($(SEEDS))" && \
               $(PY) code/edge/export_artifact.py --out $(RC_WORKDIR)/.cache/deploy && $(PY) code/edge/run_e2e_local.py && $(PY) code/make_tables_rev.py . paper
test:        ; $(PY) -m pytest -q tests
