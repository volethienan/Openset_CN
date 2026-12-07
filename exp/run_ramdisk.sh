#!/usr/bin/env bash
# Run the complete IEEE Access revision suite entirely from /dev/shm RAMDisk
# (zero disk read/write stalls on shared /workspace HDD), auto-syncing new results
# back to persistent disk every 3 minutes and locking strictly <= 28 CPU cores + GPU 0.
set -eo pipefail

SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FAST="/dev/shm/${USER}_ernp_fast"
# Reuse /dev/shm/anvlt_fast if already partially populated so nothing is copied twice
if [ -d "/dev/shm/anvlt_fast" ]; then
  FAST="/dev/shm/anvlt_fast"
fi

mkdir -p "$FAST/Openset_CN/mock/streams" "$FAST/Openset_CN/exp/results" "$FAST/Openset_CN/exp/logs"
find "$SRC/exp/results" -maxdepth 1 -name "*.json" -size 0 -delete 2>/dev/null || true

echo "=== [RAMDisk] Kiem tra dung luong /dev/shm ==="
df -h /dev/shm

echo "=== [1/4] Dong bo code & danh dau skip cac job da xong (giu nguyen phan da chep) ==="
rsync -a --info=progress2 --exclude='.git' --exclude='results' --exclude='logs' --exclude='reports'     "$SRC/exp" "$SRC/sota" "$SRC/tables_figures" "$SRC/LICENSE" "$SRC/requirements.txt" "$FAST/Openset_CN/"
(
  cd "$SRC/exp/results"
  for f in *.json; do
    [ -e "$FAST/Openset_CN/exp/results/$f" ] || touch "$FAST/Openset_CN/exp/results/$f"
  done
)
rsync -a --info=progress2 "$SRC/exp/results/"*__ernp_K5A__* "$SRC/exp/results/"*__ernp_B25_K5A__*     "$FAST/Openset_CN/exp/results/" 2>/dev/null || true

echo "=== [2/4] Tiep tuc chep cac file .parquet con thieu len RAM ==="
rsync -a --info=progress2 --exclude='*_r3_*' --exclude='*_r7_*' --exclude='*_r14_*' --exclude='_raw_cache*'     "$SRC/mock/streams/"*.parquet "$FAST/Openset_CN/mock/streams/"

echo "=== [3/4] Kiem tra / cai moi truong Python tren RAM ==="
FAST_PY="$FAST/ernp_env/bin/python"
if ! ( [ -x "$FAST_PY" ] && "$FAST_PY" -c "import torch, sklearn, pyarrow, psutil, mlxtend, yaml, matplotlib, sympy, tqdm" >/dev/null 2>&1 ); then
  rm -rf "$FAST/ernp_env"
  if command -v conda >/dev/null 2>&1; then
    conda create -p "$FAST/ernp_env" python=3.12.7 -y
  else
    python3 -m venv "$FAST/ernp_env"
  fi
  "$FAST/ernp_env/bin/pip" install --upgrade pip
  "$FAST/ernp_env/bin/pip" install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
  grep -v "^torch==" "$SRC/requirements.txt" > /tmp/req_no_torch_$$.txt
  "$FAST/ernp_env/bin/pip" install -r /tmp/req_no_torch_$$.txt pytest sympy
  rm -f /tmp/req_no_torch_$$.txt
fi
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 "$FAST_PY" -c     "import torch, sklearn, pyarrow; assert torch.cuda.is_available(); print('RAM ENV OK -> GPU 0:', torch.cuda.get_device_name(0))"

echo "=== [4/4] Bat dong bo ngam moi 3 phut ve $SRC & Khoa 28 cores + Card 0 ==="
(
  while true; do
    sleep 180
    rsync -a --min-size=1 "$FAST/Openset_CN/exp/results/" "$SRC/exp/results/" || true
    rsync -a "$FAST/Openset_CN/exp/logs/" "$SRC/exp/logs/" || true
  done
) &
SYNC_PID=$!

cleanup_sync() {
  kill "$SYNC_PID" 2>/dev/null || true
  rsync -a --min-size=1 "$FAST/Openset_CN/exp/results/" "$SRC/exp/results/" || true
  rsync -a "$FAST/Openset_CN/exp/reports/" "$SRC/exp/reports/" 2>/dev/null || true
  rsync -a "$FAST/Openset_CN/exp/logs/" "$SRC/exp/logs/" || true
}
trap cleanup_sync EXIT

CORES=$("$FAST_PY" -c '
import time
def rd():
    return {int(l.split()[0][3:]): list(map(int, l.split()[1:9]))
            for l in open("/proc/stat") if l.startswith("cpu") and l.split()[0][3:].isdigit()}
a = rd(); time.sleep(1.0); b = rd()
idle = lambda k: ((b[k][3]+b[k][4]) - (a[k][3]+a[k][4])) / max(1, sum(b[k]) - sum(a[k]))
print(",".join(map(str, sorted(sorted(a, key=idle, reverse=True)[:28]))))
')
echo "28 cores ranh nhat duoc khoa: $CORES"

cd "$FAST/Openset_CN"
export PYTHONUNBUFFERED=1
export PATH="$FAST/ernp_env/bin:$PATH"

taskset -c "$CORES" bash -c "
  set -eo pipefail
  echo '--- Starting run_jobs.py on RAMDisk ---'
  MAX_GPU_PROCS=4 "$FAST_PY" exp/run_jobs.py       rev_p1_core+rev_p3_realism_poison+rev_p2_cal_mech+rev_p4_sens_fill       --seeds 0 1 2 3 4 --gpu 4 --cpu 6 --gpu-ids 0 --threads 4
  rsync -a --min-size=1 "$FAST/Openset_CN/exp/results/" "$SRC/exp/results/"
  echo '--- Starting isolated benchmark_all.py ---'
  "$FAST_PY" exp/benchmark_all.py --seeds 0 --threads 4 --gpu-id 0
  echo '--- Generating all 23 revision report tables ---'
  EXP_RESULTS="$SRC/exp/results/" "$FAST_PY" exp/access_rev_report.py --seeds 0 1 2 3 4
  rsync -a "$FAST/Openset_CN/exp/reports/" "$SRC/exp/reports/"
  echo '=== ALL REVISION EXPERIMENTS & REPORTS COMPLETED ==='
" 2>&1 | tee -a "$FAST/Openset_CN/exp/logs/master_revision.log"
