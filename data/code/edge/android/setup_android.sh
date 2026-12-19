#!/data/data/com.termux/files/usr/bin/bash
# One-time setup of the RC-Cascade edge client on an Android phone (Termux). Run inside Termux:
#   curl -sL https://raw.githubusercontent.com/naz954162-sketch/RC-Cascade/main/code/edge/android/setup_android.sh | bash
set -e
echo ">> installing Termux packages"
termux-setup-storage || true
pkg update -y && pkg install -y python git openssl-tool proot-distro termux-api curl
echo ">> installing Ubuntu (a few minutes)"
proot-distro list 2>/dev/null | grep -q "ubuntu.*installed" || proot-distro install ubuntu || true
proot-distro login ubuntu -- bash -c "apt-get update -y && apt-get install -y python3-venv python3-pip && \
  python3 -m venv /root/v && /root/v/bin/pip install --upgrade pip && \
  /root/v/bin/pip install numpy==2.5.3 onnxruntime==1.29.0 tokenizers==0.23.3"
echo ">> downloading RC-Cascade"
rm -rf ~/rc && git clone --depth 1 https://github.com/naz954162-sketch/RC-Cascade ~/rc
curl -sL -o ~/rc/vocab.txt https://huggingface.co/asafaya/bert-mini-arabic/resolve/main/vocab.txt
F=$(ls ~/rc/data/eval_bundle.tgz.enc ~/rc/eval_bundle.tgz.enc ~/rc/.github/workflows/eval_bundle.tgz.enc 2>/dev/null | head -1)
read -r -p "Password (DOCS_KEY): " KEY < /dev/tty
openssl enc -d -aes-256-cbc -pbkdf2 -iter 200000 -in "$F" -pass pass:"$KEY" | tar xzf - -C ~/rc
ls -l ~/rc/test_docs.jsonl
termux-battery-status
echo ">> setup finished. Next: bash ~/rc/code/edge/android/run_android_termux.sh https://YOUR-ADDRESS.trycloudflare.com"
