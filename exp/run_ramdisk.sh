#!/usr/bin/env bash
# Zero-HDD-Seek RAMDisk Launcher for IEEE Access Revision Suite
# Avoids ALL stat()/git/rsync scans over the 5,050 files on congested /workspace HDD.
set -eo pipefail

SRC="/workspace/anvlt/Openset_CN"
if [ ! -d "$SRC" ]; then
  SRC="$(pwd)"
fi
FAST="/dev/shm/anvlt_fast"
GH_RAW="https://raw.githubusercontent.com/volethienan/Openset_CN/improve-ernp"

echo "=== [0/4] Khoi tao RAMDisk tai $FAST (0 dung cham git tren /workspace) ==="
mkdir -p "$FAST/Openset_CN/mock/streams" "$FAST/Openset_CN/exp/results" "$FAST/Openset_CN/exp/logs"          "$FAST/Openset_CN/exp/baselines" "$FAST/Openset_CN/exp/data" "$FAST/Openset_CN/exp/tests"
df -h /dev/shm

# Clean any temp partial files left by interrupted rsync
rm -f "$FAST/Openset_CN/mock/streams/"*.parquet.* "$FAST/Openset_CN/mock/streams/".*.parquet* 2>/dev/null || true

echo "=== [1/4] Tai code moi nhat thang tu GitHub vao RAM (< 3 giay) ==="
# Copy sota/ once if not yet in RAM (only 82 files)
if [ ! -d "$FAST/Openset_CN/sota/OWAD" ]; then
  echo "  -> Chep thu muc sota/ (82 files)..."
  cp -a "$SRC/sota" "$FAST/Openset_CN/"
fi
for rel in   exp/common.py exp/ernp.py exp/ernp_rev.py exp/evaluate.py exp/inference.py   exp/run_jobs.py exp/benchmark_all.py exp/access_rev_report.py   exp/baselines/classic.py exp/baselines/cade_port.py exp/baselines/sota.py   exp/baselines/density_al.py exp/baselines/slad.py exp/baselines/validate_sota.py   exp/data/prepare.py exp/data/prepare_ctx.py exp/data/prepare_cic.py exp/data/prepare_real.py   exp/data/inject.py exp/data/inject_valid.py exp/data/inject_camo.py exp/data/build_revision_streams.py   requirements.txt LICENSE
do
  curl -fsSL "$GH_RAW/$rel" -o "$FAST/Openset_CN/$rel"
done
echo "  -> Da cap nhat 100% file code moi nhat vao RAM!"

echo "=== [1b/4] Danh dau skip cac job cu bang os.listdir (0.05 giay, khong quet inode) ==="
python3 - "$SRC" "$FAST" << 'PYEOF'
import os, shutil, sys
src_res = os.path.join(sys.argv[1], "exp", "results")
dst_res = os.path.join(sys.argv[2], "Openset_CN", "exp", "results")
for fn in list(os.listdir(dst_res)):
    if fn.endswith(".json") and os.path.getsize(os.path.join(dst_res, fn)) == 0 and os.path.exists(os.path.join(dst_res, fn[:-5] + ".npz")):
        os.remove(os.path.join(dst_res, fn))  # remove interrupted mid-dump 0-byte json while keeping valid old 0-byte markers
existing_dst = set(os.listdir(dst_res))
names = os.listdir(src_res)  # single getdents64() read, zero stat() calls!
n_mark = 0
replay_copy = []
for fn in names:
    if fn.endswith(".json") and fn not in existing_dst:
        open(os.path.join(dst_res, fn), "a").close()
        n_mark += 1
    if ("__ernp_K5A__" in fn or "__ernp_B25_K5A__" in fn):
        p_dst = os.path.join(dst_res, fn)
        if fn not in existing_dst or os.path.getsize(p_dst) == 0:
            replay_copy.append(fn)
print(f"  -> Da danh dau skip {len([x for x in names if x.endswith('.json')])} job cu (tao moi {n_mark} marker).")
if replay_copy:
    print(f"  -> Chep {len(replay_copy)} file goc phuc vu --replay ...")
    for fn in sorted(replay_copy):
        shutil.copy2(os.path.join(src_res, fn), os.path.join(dst_res, fn))
print("  -> Xong buoc 1b!")
PYEOF

echo "=== [2/4] Chep not cac file .parquet con thieu len RAM (hien thi tung file) ==="
python3 - "$SRC" "$FAST" << 'PYEOF'
import os, shutil, sys, time
src_s = os.path.join(sys.argv[1], "mock", "streams")
dst_s = os.path.join(sys.argv[2], "Openset_CN", "mock", "streams")
have = {f for f in os.listdir(dst_s) if f.endswith(".parquet") and os.path.getsize(os.path.join(dst_s, f)) > 0}
need = sorted([
    f for f in os.listdir(src_s)
    if f.endswith(".parquet") and not any(x in f for x in ("_r3_", "_r7_", "_r14_")) and f not in have
])
print(f"  -> Da co san {len(have)} file .parquet trong RAM; con can chep {len(need)} file:")
for i, f in enumerate(need, 1):
    t0 = time.time()
    tmp = os.path.join(dst_s, f + ".part")
    shutil.copyfile(os.path.join(src_s, f), tmp)
    os.replace(tmp, os.path.join(dst_s, f))
    mb = os.path.getsize(os.path.join(dst_s, f)) / (2 ** 20)
    print(f"     [{i:2d}/{len(need)}] {f:32s} ({mb:6.1f} MB in {time.time()-t0:4.1f}s)", flush=True)
print("  -> Da nap du 100% du lieu .parquet len RAM!")
PYEOF

echo "=== [3/4] Kiem tra / cai moi truong Python thang tren RAM ==="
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
  grep -v "^torch==" "$FAST/Openset_CN/requirements.txt" > /tmp/req_no_torch_$$.txt
  "$FAST/ernp_env/bin/pip" install -r /tmp/req_no_torch_$$.txt pytest sympy
  rm -f /tmp/req_no_torch_$$.txt
fi
FIRST_GPU="${ERNP_GPU_IDS:-0}"; FIRST_GPU="${FIRST_GPU%%,*}"
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$FIRST_GPU" "$FAST_PY" -c     "import torch, sklearn, pyarrow; assert torch.cuda.is_available(); print('  -> RAM ENV OK -> GPU 0:', torch.cuda.get_device_name(0))"

echo "=== [4/4] Bat luu ngam file moi ve $SRC (khong quet 5050 file cu) & Chay 28 cores + Card 0 ==="
python3 - "$FAST" "$SRC" << 'PYEOF' &
import os, shutil, sys, time
fast_r = os.path.join(sys.argv[1], "Openset_CN", "exp", "results")
src_r = os.path.join(sys.argv[2], "exp", "results")
fast_l = os.path.join(sys.argv[1], "Openset_CN", "exp", "logs", "master_revision.log")
src_l = os.path.join(sys.argv[2], "exp", "logs", "master_revision.log")
os.makedirs(os.path.dirname(src_l), exist_ok=True)
synced = set()
while True:
    time.sleep(180)
    try:
        for fn in os.listdir(fast_r):
            if fn in synced or not fn.endswith(".json"):
                continue
            pj = os.path.join(fast_r, fn)
            pn = os.path.join(fast_r, fn[:-5] + ".npz")
            if os.path.getsize(pj) > 0 and os.path.exists(pn):
                shutil.copy2(pn, os.path.join(src_r, fn[:-5] + ".npz"))
                shutil.copy2(pj, os.path.join(src_r, fn))
                synced.add(fn)
        if os.path.exists(fast_l):
            shutil.copy2(fast_l, src_l)
    except Exception:
        pass
PYEOF
SYNC_PID=$!

flush_new_results() {
  python3 - "$FAST" "$SRC" << 'PYEOF' || true
import os, shutil, sys
fast_r = os.path.join(sys.argv[1], "Openset_CN", "exp", "results")
src_r = os.path.join(sys.argv[2], "exp", "results")
for fn in os.listdir(fast_r):
    if fn.endswith(".json"):
        pj = os.path.join(fast_r, fn)
        pn = os.path.join(fast_r, fn[:-5] + ".npz")
        if os.path.getsize(pj) > 0 and os.path.exists(pn):
            shutil.copy2(pn, os.path.join(src_r, fn[:-5] + ".npz"))
            shutil.copy2(pj, os.path.join(src_r, fn))
fast_rep = os.path.join(sys.argv[1], "Openset_CN", "exp", "reports")
src_rep = os.path.join(sys.argv[2], "exp", "reports")
if os.path.isdir(fast_rep):
    shutil.copytree(fast_rep, src_rep, dirs_exist_ok=True)
fast_l = os.path.join(sys.argv[1], "Openset_CN", "exp", "logs", "master_revision.log")
src_l = os.path.join(sys.argv[2], "exp", "logs", "master_revision.log")
if os.path.exists(fast_l):
    os.makedirs(os.path.dirname(src_l), exist_ok=True)
    shutil.copy2(fast_l, src_l)
PYEOF
}

trap 'kill "$SYNC_PID" 2>/dev/null || true; flush_new_results' EXIT

CORES=$("$FAST_PY" -c '
import time
def rd():
    return {int(l.split()[0][3:]): list(map(int, l.split()[1:9]))
            for l in open("/proc/stat") if l.startswith("cpu") and l.split()[0][3:].isdigit()}
a = rd(); time.sleep(1.0); b = rd()
idle = lambda k: ((b[k][3]+b[k][4]) - (a[k][3]+a[k][4])) / max(1, sum(b[k]) - sum(a[k]))
print(",".join(map(str, sorted(sorted(a, key=idle, reverse=True)[:28]))))
')
echo "  -> 28 cores ranh nhat duoc khoa: $CORES"

cd "$FAST/Openset_CN"
export PYTHONUNBUFFERED=1
export PATH="$FAST/ernp_env/bin:$PATH"
GPU_W="${ERNP_GPU:-4}"
CPU_W="${ERNP_CPU:-6}"
TH_W="${ERNP_THREADS:-4}"
GIDS_W="${ERNP_GPU_IDS:-0}"
echo "  -> Cau hinh worker: --gpu-ids $GIDS_W --gpu $GPU_W --cpu $CPU_W --threads $TH_W (MAX_GPU_PROCS=$GPU_W)"

taskset -c "$CORES" bash -c "
  set -eo pipefail
  echo '=== [RUN] Starting run_jobs.py on RAMDisk (28 cores + GPUs: '$GIDS_W') ==='
  MAX_GPU_PROCS=$GPU_W "$FAST_PY" exp/run_jobs.py       rev_p1_core+rev_p3_realism_poison+rev_p2_cal_mech+rev_p4_sens_fill       --seeds 0 1 2 3 4 --gpu $GPU_W --cpu $CPU_W --gpu-ids $GIDS_W --threads $TH_W
  echo '=== [BENCH] Starting isolated benchmark_all.py ==='
  "$FAST_PY" exp/benchmark_all.py --seeds 0 --threads 4 --gpu-id "${GIDS_W%%,*}"
  echo '=== [SYNC] Flushing all new results before building report tables ==='
" 2>&1 | tee -a "$FAST/Openset_CN/exp/logs/master_revision.log"

flush_new_results
EXP_RESULTS="$SRC/exp/results/" "$FAST_PY" "$FAST/Openset_CN/exp/access_rev_report.py" --seeds 0 1 2 3 4     2>&1 | tee -a "$FAST/Openset_CN/exp/logs/master_revision.log"
flush_new_results
echo "=== ALL REVISION EXPERIMENTS & REPORTS COMPLETED ==="
