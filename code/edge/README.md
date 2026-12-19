# RC-Cascade edge–cloud deployment kit

Complete pipeline of the paper over a real HTTPS link: the INT8 device tagger and the risk-controlled
deferral and gate run on the edge device; deferred segments go to the SWEET correction service.

| File | Runs on | Needs |
|---|---|---|
| `edge_client.py` | edge device (Raspberry Pi 4/5, Jetson, Android/Termux, laptop) | `numpy onnxruntime tokenizers` |
| `server_https.py` | server (any Linux host with 4 GB RAM; a GPU is optional) | `torch transformers` + `code/sweet_server.py` |
| `export_artifact.py` | where the experiments ran | the experiment cache (licensed QALB data) |
| `bench_device_arm.py` (in `code/`) | edge device | device-only latency and memory |

## 1. Export the deployment files (experiment machine)
```
python3 code/edge/export_artifact.py --seed 0 --alpha 0.20 --beta 0.20 --out deploy/
```
`deploy/artifact.json` holds tau, lambda, the targets, the SHA-256 of the ONNX model and the tag inventory.
`deploy/test_docs.jsonl` holds the QALB-2014 test documents as segments: keep it local (QALB licence).
Copy `dev_bigru_s0_int8.onnx` and the encoder's `vocab.txt` (asafaya/bert-mini-arabic) next to it.

## 2. Start the correction service (server)
```
openssl req -x509 -newkey rsa:2048 -nodes -days 30 -keyout key.pem -out cert.pem -subj "/CN=rc-cascade"
python3 code/edge/server_https.py --cert cert.pem --key key.pem --port 8443 --threads 2
```

## 3. Run the full pipeline on the edge device
```
pip install numpy onnxruntime tokenizers
python3 edge_client.py --model dev_bigru_s0_int8.onnx --vocab vocab.txt --artifact artifact.json \
    --docs test_docs.jsonl --server https://SERVER_IP:8443 --cafile cert.pem --threads 1 --out run_pi_wifi
```
Run once over Wi-Fi and once over a cellular link (phone hotspot) if possible. Record the link RTT with
`ping -c 100 SERVER_IP` before each run.

## 4. Energy
* Raspberry Pi / Jetson: USB-C power meter (e.g. a logging USB tester or a Monsoon monitor) between supply and board.
  Log power for 60 s idle (Wi-Fi on), then during the run. Energy per segment =
  (mean power during run − idle power) × `wall_s` / `n_segments`.
* Android: `adb shell dumpsys batterystats --reset`, run, then `adb shell dumpsys batterystats` and read the
  app's estimated mAh, or read `/sys/class/power_supply/battery/current_now` and `voltage_now` every 100 ms
  from a second Termux session.

## 4b. Recommended configuration
Export `python3 code/edge/export_artifact.py --seed 0 --alpha 0.20 --beta 0.30 --config ld_tg --out deploy/` and pass
`--artifact deploy/artifact_ld_tg.json` to the client: it then ranks segments with the exported trees and applies the
edit-type-aware gate (learned ranking, 30% byte budget).

## 5. Add the run to the paper
```
python3 code/edge/summarize_run.py --run run_pi_wifi --name pi --ping ping_pi.txt --idle_w <W> --run_w <W> \
    --reference deploy/test_offline_reference.json
python3 code/make_tables_rev.py . paper          # rebuilds the end-to-end table (Table 4)
```
Use `--name android` for the phone. `run_e2e_local.py` produces the x86 loopback row the same way.
`outputs.jsonl` can be compared with the offline reference (`test_offline_reference.json`) to confirm identical outputs.

## 6. Real Arm64 hardware over the internet, without owning a board (GitHub Actions)
`.github/workflows/edge-arm64.yml` runs the client on a GitHub-hosted Arm64 runner (`ubuntu-24.04-arm`, Arm Neoverse
cores, free for public repositories) and the correction service on an x86 runner, connected through a Cloudflare quick
tunnel over the public internet. Add the repository secret `QALB_TEST_DOCS_URL` (a private download link of
`test_docs.jsonl`; `QALB_TEST_DOCS_TOKEN` if the link needs a bearer token), then Actions -> edge-arm64 -> Run workflow.
Download the artifact `edge-arm64-results` and run
`python3 code/edge/summarize_run.py --run run_1 --name arm64_cloud --ping rtt.txt --reference deploy/test_offline_reference.json`.
Cloud VMs expose no power sensor, so energy comes from the Raspberry Pi or the phone.

## 7. Android phone (Termux)
`code/edge/android/run_android_termux.sh` installs nothing on the phone outside Termux: it runs the same Python client in
an Ubuntu userland (proot-distro), measures the round trip, and samples the battery fuel gauge (Termux:API) at 1 Hz during
an idle window and during the run; `power.json` gives `--idle_w` and `--run_w` for summarize_run.py.

## 8. ARM build check under emulation
`code/edge/run_e2e_qemu_arm.py` runs the AArch64 build of the client under QEMU user-mode emulation (no ARM hardware
needed) and checks that its outputs and deferral decisions equal the x86 ones. Emulated times are not ARM latencies.
Pass the emulated core as the second argument (`cortex-a76`, the Raspberry Pi 5 core, or `neoverse-n2`, the core of
cloud Arm runners). Do not use QEMU's default `max` CPU: it enables experimental extensions under which ONNX Runtime's
optimized INT8 kernels give wrong logits in emulation, while every real core model we tested (Cortex-A72/A76/A710,
Neoverse N1/N2/V1) agrees with x86.
