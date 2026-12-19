"""Re-run every official-split experiment with device confidences computed one segment at a time (as deployed).
Usage: python code/run_all_bs1.py A|B   (two workers; B waits for A's main runs before the shared steps).
Before: run code/repredict_bs1.py and code/repredict_bs1.py --fp32."""
import sys, os, time, glob, pathlib
os.chdir(pathlib.Path(__file__).resolve().parents[1])
worker = sys.argv[1]; S5 = [0, 1, 2, 3, 4]; t0 = time.time()
def log(m): print(f'[{worker} {round(time.time() - t0)}s] {m}', flush=True)
def wait_for(*files):
    while not all(os.path.exists(f) for f in files): time.sleep(30)
exec(open('code/experiments_off.py').read())
if worker == 'A':
    exp_main_off([0, 3], tag='_s03'); log('main 03'); open('exp_off/.done_main03', 'w').close()
    exp_main_off([2], gector_seeds=(), tag='_s2'); log('main 2'); open('exp_off/.done_main2', 'w').close()
    wait_for('exp_off/.done_main14', 'exp_off/.done_gector')
    exec(open('code/run_rest_off.py').read()); log('rest'); open('exp_off/.done_rest', 'w').close()
    exec(open('code/experiments_rev.py').read())
    exp_tradeoff([0, 1, 2], tag='_s012'); log('tradeoff 012')
    wait_for('exp_off/.done_tradeoff34')
    exp_tradeoff_validity(S5); log('tradeoff validity'); open('exp_off/.done_A', 'w').close()
else:
    exp_main_off([1, 4], gector_seeds=(), tag='_s14'); log('main 14'); open('exp_off/.done_main14', 'w').close()
    exp_gector_off(); log('gector'); open('exp_off/.done_gector', 'w').close()
    exp_m2_extra(S5); log('m2 extra')
    exp_grid_off(S5); log('grid')
    exec(open('code/experiments_rev.py').read())
    exp_tradeoff([3, 4], tag='_s34'); log('tradeoff 34'); open('exp_off/.done_tradeoff34', 'w').close()
    exp_calsize(S5); log('calsize'); open('exp_off/.done_B', 'w').close()
