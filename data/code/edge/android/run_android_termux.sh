#!/data/data/com.termux/files/usr/bin/bash
# RC-Cascade edge client on an Android phone (Termux), with energy from the battery fuel gauge.
# One-time setup (Termux from F-Droid, plus the Termux:API app):
#   pkg install -y python proot-distro termux-api git && proot-distro install ubuntu
#   proot-distro login ubuntu -- bash -c "apt update && apt install -y python3-pip python3-venv && \
#       python3 -m venv /root/v && /root/v/bin/pip install numpy==2.5.3 onnxruntime==1.29.0 tokenizers==0.23.3"
# Copy rc-cascade/ (with models/), test_docs.jsonl and vocab.txt to ~/rc. Unplug the charger, close other apps,
# screen on at fixed brightness, then:  bash run_android_termux.sh https://SERVER:8443 [shared|ld_tg] [cert.pem]
set -e
SERVER=$1; CFG=${2:-shared}; CA=${3:-}; ART=models/artifact.json; [ "$CFG" = "ld_tg" ] && ART=models/artifact_ld_tg.json
cd ~/rc; OUT=run_android_$(date +%s); mkdir -p $OUT
sample() { while true; do echo "$(date +%s.%N) $(termux-battery-status | tr -d '\n ')"; sleep 1; done; }
echo "idle 120 s"; sample > $OUT/power_idle.log & P=$!; sleep 120; kill $P
proot-distro login ubuntu --bind ~/rc:/rc -- /root/v/bin/python /rc/code/edge/rtt_probe.py $SERVER 100 ${CA:+/rc/$CA} > $OUT/rtt.txt
sample > $OUT/power_run.log & P=$!
proot-distro login ubuntu --bind ~/rc:/rc -- /root/v/bin/python /rc/code/edge/edge_client.py --model /rc/models/dev_bigru_s0_int8.onnx \
  --vocab /rc/vocab.txt --artifact /rc/$ART --docs /rc/test_docs.jsonl --server $SERVER ${CA:+--cafile /rc/$CA} --threads 1 --out /rc/$OUT
kill $P; getprop ro.product.model > $OUT/device.txt; getprop ro.soc.model >> $OUT/device.txt
python3 - "$OUT" <<'PY'
import json, sys, statistics as st
o = sys.argv[1]
def watts(f):   # termux-battery-status 'current' is in microamperes on most phones (milliamperes on some); sign varies
    cur, vol = [], []
    for l in open(f):
        try: d = json.loads(l.split(' ', 1)[1])
        except Exception: continue
        cur.append(abs(d.get('current', 0))); vol.append(d.get('voltage', 0))
    scale = 1e6 if st.median(cur) > 20000 else 1e3
    v = st.median(vol) if vol and st.median(vol) > 0 else 0
    volts = v / 1e3 if v > 100 else (v if v > 0 else 3.85)      # mV or V; nominal 3.85 V if the phone does not report it
    return st.mean(c / scale for c in cur) * volts
w0, w1 = watts(f'{o}/power_idle.log'), watts(f'{o}/power_run.log')
json.dump(dict(idle_w=w0, run_w=w1), open(f'{o}/power.json', 'w')); print('idle W', round(w0, 3), 'run W', round(w1, 3))
PY
python3 -c "import shutil,sys; shutil.make_archive('/sdcard/Download/'+sys.argv[1], 'zip', '.', sys.argv[1])" $OUT
echo "Results saved to Download/$OUT.zip - send this file."
echo "done: $OUT  ->  python3 code/edge/summarize_run.py --run $OUT --name android --ping $OUT/rtt.txt --idle_w <idle_w> --run_w <run_w>"
