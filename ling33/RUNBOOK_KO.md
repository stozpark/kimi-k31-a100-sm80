# Ling 3.3 Flash · A100 80GB × 16 구동 및 검증

두 대의 Linux 서버에 각각 A100 80GB 8장, 노드 내부 TP8, 노드 사이 PP2, MoE EP를 사용한다. 텍스트 단일 요청(C1), eager, chunked prefill 기준이다. GPU 실측 전의 실험 절차다. 기존 Kimi 바이너리, 모델, PP4 환경변수, 그래프·spec 옵션은 사용하지 않는다. 두 노드를 전용으로 확보하고 같은 사용자 경로에서 실행한다. 각 단계 오류 시 멈추고 로그를 확인한다.

## 1. 양쪽 노드 준비

예시는 Ubuntu, Python 3.12, CUDA 13.0 개발 툴킷(nvcc 포함), 호환 드라이버, uv 기준이다. nvidia-smi의 CUDA 표시는 드라이버 지원 범위다. 실제 툴킷은 nvcc로 확인한다. 홈 디렉터리가 공유되면 아래 ROOT는 노드별 로컬 디스크의 동일 절대 경로로 바꾼다. 모델은 공유 스토리지 또는 각 노드 로컬 NVMe에 같은 경로로 둔다. 모델에 약 600GB 이상 여유를 잡고 빌드 및 캐시 공간도 별도로 확보한다.

~~~bash
sudo apt-get update
sudo apt-get install -y git git-lfs curl build-essential ninja-build cmake pkg-config libnuma-dev
nvidia-smi
nvidia-smi topo -m
ip -br addr
df -h /dev/shm "$HOME"
free -h
command -v uv || python3 -m pip install --user uv
export PATH="$HOME/.local/bin:$PATH"
uv --version
~~~

각 노드의 로그인 셸에서 다음 파일을 만든다. **HEAD_IP와 VLLM_HOST_IP를 실제 사설 IP로 수정**한다. 워커의 VLLM_HOST_IP에는 워커 자신의 IP를 쓴다. Ray와 NCCL이 양방향으로 통신할 수 있는 격리망을 쓴다. 멀티 NIC면 노드마다 해당 망의 인터페이스를 지정한다.

~~~bash
cat > "$HOME/ling-env.sh" <<'ENV'
export ROOT="$HOME/ling-a100"
export SRC="$ROOT/vllm" MODEL=/models/Ling-3.3-flash
export APP="$ROOT/repo/ling33" RUN="$ROOT/results"
export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$ROOT/venv/bin:$HOME/.local/bin:$CUDA_HOME/bin:$PATH"
export VIRTUAL_ENV="$ROOT/venv"
export HEAD_IP=10.0.0.11
export VLLM_HOST_IP=10.0.0.11
# export NCCL_SOCKET_IFNAME=ens5
export VLLM_PP_LAYER_PARTITION=38,34 VLLM_USE_DEEP_GEMM=0
export LING_PORT=8300 LING_CUSTOM_AR=0
export TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=8
mkdir -p "$RUN"
ENV
source "$HOME/ling-env.sh"
nvcc --version
nvidia-smi --query-gpu=index,name,memory.total --format=csv
git clone --single-branch --branch ling33-sm80 https://github.com/stozpark/kimi-k31-a100-sm80.git "$ROOT/repo"
cd "$APP"
git rev-parse HEAD | tee "$RUN/repo.sha"
git merge-base --is-ancestor eb3f9551d7675abe9bc52019f22ff7eb2e7c3d40 HEAD
test -f bench.py
~~~

비공개 저장소는 접근 가능한 Git 계정으로 인증한다. 두 노드의 repo.sha가 같아야 한다. 다르면 워커에서 헤드의 SHA를 fetch한 후 detached checkout한다. 이후 새 터미널마다 다음 두 줄을 실행한다.

~~~bash
source "$HOME/ling-env.sh"
cd "$APP"
~~~

## 2. 양쪽에서 vLLM 병합 및 소스 빌드

[고정 main](https://github.com/vllm-project/vllm/commit/e48a6315fb225a65fdf0c48f84c0754207944c97)에 [#77379](https://github.com/vllm-project/vllm/pull/77379)가 포함됐는지 확인하고 [#68633](https://github.com/vllm-project/vllm/pull/68633)의 f73692fd를 병합한다. prepare.sh가 예상 충돌을 해결하고 결과 트리를 검사한 뒤 Ling SM80과 인덱스 보호 패치를 적용한다. SRC는 아직 없는 경로여야 한다.

~~~bash
set -o pipefail
export GIT_AUTHOR_NAME="Ling local build" GIT_AUTHOR_EMAIL="build@localhost"
export GIT_COMMITTER_NAME="$GIT_AUTHOR_NAME" GIT_COMMITTER_EMAIL="$GIT_AUTHOR_EMAIL"
bash prepare.sh "$SRC" 2>&1 | tee "$RUN/prepare.log"
git -C "$SRC" rev-parse 'HEAD^{tree}' | tee "$RUN/tree.sha"
uv venv --python 3.12 "$VIRTUAL_ENV"
source "$VIRTUAL_ENV/bin/activate"
uv pip install --torch-backend=cu130 -e "$SRC" 'ray[default]' pytest 2>&1 | tee "$RUN/build.log"
uv pip check
uv pip freeze | sort > "$RUN/packages.txt"
python - <<'PY'
import torch, ray, vllm, triton, os
print(torch.__version__, torch.version.cuda, ray.__version__, vllm.__file__, triton.__version__)
assert os.path.realpath(vllm.__file__).startswith(os.environ["SRC"] + "/")
assert torch.cuda.device_count() == 8
assert all(torch.cuda.get_device_capability(i) == (8,0) for i in range(8))
PY
~~~

양쪽 tree.sha와 패키지 버전을 대조한다. 로컬 커밋 시각 때문에 HEAD 해시는 달라도 된다. 빌드 중 호스트 RAM 부족 시 MAX_JOBS=2로 낮춘다. PR SHA fetch가 불가능하면 **새 경로**에 고정 main을 checkout하고 이 디렉터리의 68633.patch → ling.patch → guards.patch → csa_sm80.patch → decode.patch → low_m.patch를 순서대로 git apply --index로 적용한다. git write-tree로 양쪽 결과를 대조한다. [vLLM 설치 문서](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/)도 참고한다.

## 3. 체크포인트 고정 및 사전 검사

[공식 저장소](https://huggingface.co/inclusionAI/Ling-3.3-flash)의 코드와 revision을 검토한다. serve.sh는 trust-remote-code를 사용한다. MODEL은 쓰기 가능한 새 경로로 준비한다. 헤드에서 한 번만 revision을 정하고 로컬 디스크 구성이라면 워커에도 같은 model.sha를 복사한다.

~~~bash
python -c 'from huggingface_hub import model_info; print(model_info("inclusionAI/Ling-3.3-flash").sha)' | tee "$RUN/model.sha"
~~~

공유 디스크는 한 번, 로컬 디스크는 양쪽에서 다운로드한다. 다운로드가 끝난 후 각 노드에서 헤더를 검사한다.

~~~bash
mkdir -p "$MODEL"
hf download inclusionAI/Ling-3.3-flash --revision "$(cat "$RUN/model.sha")" --local-dir "$MODEL"
du -sh "$MODEL"
python checkpoint.py "$MODEL"
~~~

68개 MoE 층 × 512개 expert의 gate/up/down과 역스케일 이름·형상을 검사한다. 텐서 값과 CUDA Marlin 재패킹은 실기동 때 추가 확인한다. 불일치하면 모델 버전과 fused/separate 형식을 먼저 확인한다.

한 노드에서 CPU 회귀를 실행한다. 아래 명령은 각각 성공해야 한다.

~~~bash
(
set -e
python test_serve.py
python test_bench.py
python test_checkpoint.py
python audit.py "$SRC"
python policy_cpu.py "$SRC"
python check.py "$SRC"
TRITON_INTERPRET=1 python check.py "$SRC" --interpret
for f in kda_cpu.py remap_cpu.py; do
  python "$f" "$SRC"
  TRITON_INTERPRET=1 python "$f" "$SRC"
done
OMP_NUM_THREADS=1 python distributed_cpu.py "$SRC" --shared
)
~~~

기존 CPU 결과와 격리 테스트의 한계는 [README](README.md)에 있다. GPU 빌드의 Triton 버전에서 인터프리터 동작이 다를 수 있다. 양쪽에서 Ray 시작 전에 단일 GPU 커널을 확인한다.

~~~bash
CUDA_VISIBLE_DEVICES=0 python gpu_check.py
~~~

## 4. Ray 구성

기존 클러스터와 포트 충돌이 없는지 확인한다. Ray는 신뢰된 사설망 내부에서만 실행한다. 헤드에서 먼저 실행한다.

~~~bash
ray start --head --node-ip-address="$HEAD_IP" --port=6379 --num-gpus=8 --include-dashboard=false
~~~

워커에서 실행한다.

~~~bash
test "$VLLM_HOST_IP" != "$HEAD_IP" && ray start --address="$HEAD_IP:6379" --node-ip-address="$VLLM_HOST_IP" --num-gpus=8
~~~

헤드에서 검증한다. 이후 서버 기동과 요청은 헤드에서만 한다.

~~~bash
ray status
python - <<'PY'
import ray
ray.init(address="auto")
nodes = [(n["NodeManagerAddress"], n["Resources"].get("GPU",0)) for n in ray.nodes() if n["Alive"]]
print(nodes, ray.available_resources())
assert len(nodes)==2 and all(g==8 for _,g in nodes)
assert ray.available_resources().get("GPU",0)==16
PY
~~~

## 5. 서버 기동과 실가중치 검증

헤드 터미널 A에서 실행 함수를 만든다. 각 실험은 포그라운드로 실행한다. 다음 실험 전 Ctrl+C로 서버를 종료하고 ray status에서 16장 반환을 확인한다. 로그를 보존하려면 재실행마다 태그를 바꾼다.

~~~bash
cat > "$ROOT/start.sh" <<'SH'
#!/usr/bin/env bash
set -euo pipefail
source "$HOME/ling-env.sh"
cd "$APP"
tag=$1
export LING_MAX_LEN=$2 LING_BATCHED_TOKENS=$3 LING_PREFIX=$4
shift 4
export RAY_ADDRESS="$HEAD_IP:6379"
bash serve.sh "$MODEL" --host 127.0.0.1 "$@" 2>&1 | tee "$RUN/$tag.log"
SH
bash "$ROOT/start.sh" dummy 8192 2048 0 --load-format dummy
~~~

헤드 터미널 B에서 환경 파일을 불러오고 아래를 실행한다. 서버 준비 전에는 health가 실패할 수 있다.

~~~bash
source "$HOME/ling-env.sh"
cd "$APP"
export URL="http://127.0.0.1:$LING_PORT"
curl -fsS "$URL/health" && curl -fsS "$URL/v1/models"
curl -fsS "$URL/v1/completions" -H 'Content-Type: application/json' \
  -d '{"model":"ling33","prompt":"Hello","max_tokens":2,"temperature":0}'
~~~

dummy는 분산 초기화와 forward 확인용이다. 응답 품질은 평가하지 않는다. A에서 종료 후 다음 명령으로 **실제 가중치**를 로드한다.

~~~bash
bash "$ROOT/start.sh" real 8192 2048 0
~~~

B에서 실행한다.

~~~bash
curl -fsS "$URL/health" && curl -fsS "$URL/v1/models"
grep -Ei 'rank|marlin|kda|triton_mla_sparse|loading weights|cache size|maximum concurrency|available kv' "$RUN/real.log" | tail -80
curl -fsS "$URL/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"ling33","messages":[{"role":"user","content":"한국어로 서울의 위치를 한 문장으로 설명해 줘."}],"temperature":0,"max_tokens":256}' | python -m json.tool
python smoke.py
~~~

- TP 그룹당 8개 rank가 같은 호스트에 있고 PP가 두 노드를 잇는지 Ray worker 로그와 양쪽 nvidia-smi로 대조한다. PP 38/34는 routed 층을 34/34로 맞춘다. FP8 routed 가중치만 GPU당 약 31.875 GiB다.
- FP8 W8A16 Marlin linear/MoE, EP, Triton KDA prefill/decode, sparse 층의 TRITON_MLA_SPARSE 선택을 확인한다. 로그가 부족하면 Ray 시작 전 양쪽에 VLLM_LOGGING_LEVEL=DEBUG를 설정해 재기동한다. 전역 attention backend를 강제하지 않는다.
- smoke.py는 512~8,160 입력과 2,048 전후 경계에서 16토큰 생성을 확인한다. 길이 통과 후에도 깨진 출력, 반복, NaN 여부와 신뢰 가능한 Ling 서버의 동일 입력 결과를 대조한다.

## 6. Prefix caching 검증

초기 smoke는 APC를 꺼서 로더·커널 오류와 KDA 상태 복원 문제를 분리한다. reuse 프로필은 APC를 켠다. 아래에서는 길이와 예산을 같게 두고 APC만 바꾼다. 긴 공통 시스템 프롬프트가 반복되는 서비스에 특히 유용하다.

1. A에서 기존 서버를 종료하고 아래 서버를 시작한다.

~~~bash
bash "$ROOT/start.sh" apc-off 32768 8192 0
~~~

2. B에서 준비 후 기준값을 저장한다. 기존 파일을 덮어쓰지 않으므로 매 실험마다 새 경로를 사용한다.

~~~bash
export BASELINE="$RUN/off-$(date +%s).json"
python prefix_probe.py record "$BASELINE"
~~~

3. A에서 종료 후 다음 서버를 시작한다.

~~~bash
bash "$ROOT/start.sh" apc-on 32768 8192 1
~~~

4. 같은 B에서 다른 트래픽 없이 실행한다.

~~~bash
curl -fsS "$URL/metrics" | grep -E 'prefix_cache|kv_cache_usage'
python prefix_probe.py compare "$BASELINE"
curl -fsS "$URL/metrics" | grep -E 'prefix_cache|kv_cache_usage'
~~~

공통 4,096토큰에 두 suffix를 붙인 A→B→A 요청에서 B의 hit 증가량이 양수이고, 세 요청 모두 OFF와 32개 greedy ID가 일치해야 한다. 두 번째 A만 빨라져도 B가 미적중이면 보류한다. 메트릭 반영 지연은 요청 후 다시 확인하고, 불일치는 OFF/OFF 반복으로 재현성을 먼저 확인한다. hit가 없으면 실제 APC 및 Mamba/KDA 캐시 모드, 블록 정렬, eviction을 확인한다. 실패 시 APC를 끈 채로 다음 실험을 진행한다. 이 검사는 장문·동시 요청의 정확성까지 보증하지 않는다.

## 7. Batched tokens 비교

max-num-batched-tokens는 스케줄러가 한 번에 처리할 전체 토큰 예산이다. max-model-len은 요청당 입력과 출력을 합한 상한이다. 기본 smoke의 2,048은 임시 메모리를 줄이고, reuse의 8,192는 긴 prefill을 덜 쪼개려는 시작값이다. Kimi 전용 엔진과 청크 처리 방식이 달라 최적값을 그대로 옮길 근거는 없다.

두 노드의 별도 터미널에서 측정 구간 동안 GPU별 샘플을 남긴다. 공유 경로를 쓰면 호스트명이 구분된다. 종료는 Ctrl+C다.

~~~bash
source "$HOME/ling-env.sh"
nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu,power.draw --format=csv -l 1 > "$RUN/gpu-$(hostname)-$(date +%s).csv"
~~~

아래 표의 각 행마다 **A에서 서버 재시작 → B에서 측정 완료 → A 종료**를 반복한다. 양쪽 터미널에서 b를 같은 값으로 바꾼다. APC는 항상 OFF로 둔다. 동일 프롬프트를 반복하므로 ON이면 두 번째부터 prefill 비용이 사라질 수 있다.

~~~bash
# A
b=2048
bash "$ROOT/start.sh" "budget-$b" 32768 "$b" 0
~~~

~~~bash
# B
set -o pipefail
b=2048
grep "context=32768 budget=$b prefix=0" "$RUN/budget-$b.log" &&
curl -fsS "$URL/health" &&
python bench.py "$RUN/b$b.csv" --prompt 24576 --output 128 --warmup 1 --repeat 5 | tee "$RUN/b$b.txt"
~~~

| b | prefill 최소 횟수 | int32 인덱스 2176개/토큰 | TTFT 중앙값·p95 (ms) | decode tok/s 중앙값 | E2E 중앙값 (s) | GPU별 최대 사용량 |
|---:|---:|---:|---|---|---|---|
| 2048 | 12 | 17 MiB | 미측정 | 미측정 | 미측정 | 미측정 |
| 4096 | 6 | 34 MiB | 미측정 | 미측정 | 미측정 | 미측정 |
| 8192 | 3 | 68 MiB | 미측정 | 미측정 | 미측정 | 미측정 |
| 16384 | 2 | 136 MiB | 미측정 | 미측정 | 미측정 | 미측정 |

횟수는 올림(24576/b)이고 인덱스는 버퍼 하나의 논리 크기다. 실제 메모리에는 추가 workspace와 KV 풀이 포함된다. 1초 샘플은 순간 피크를 놓칠 수 있으니 서버 로그의 사용 가능 KV 용량과 OOM도 확인한다.

- bench.py는 고정 길이 ID를 보내고 워밍업을 제외한다. 첫 생성 ID 수신까지 TTFT, 마지막 ID까지의 간격으로 TPOT와 decode tok/s, DONE까지 E2E를 기록한다. input_per_ttft는 클라이언트에서 본 근사치다. 토큰 수·완료 사유·스트림 종료를 검사한다.
- CSV의 output_sha256이 달라지면 동일 설정 재시도와 최초 불일치 비교 후 판단한다. 5회 p95는 최댓값이므로 최종 두 후보는 순서를 바꿔 20회 이상 재측정한다. CSV 파일명은 새로 지정한다.
- OOM이나 출력 이상이 없는 후보에서 TTFT와 E2E가 짧고 decode가 유지되는 값을 고른다. 차이가 작으면 KV 여유가 큰 쪽을 쓴다. C1 결과로 동시 처리량을 추정하지 않는다.
- APC 검증을 통과했다면 선정한 예산으로 6절을 다시 실행한다. 동일 조건의 재사용 성능은 별도 APC ON 서버에서 bench.py --warmup 0 --repeat 6으로 첫 요청과 이후 요청을 분리해 본다. 모두 동일 입력이므로 최대 재사용에 가까운 조건이다.

## 8. 1M 가능성 및 단계별 시험

[모델 설정](https://huggingface.co/inclusionAI/Ling-3.3-flash/blob/main/config.json)의 max_position_embeddings는 1,048,576이다. C1, APC OFF에서 시도할 가치는 있다. 1M 입력에 추가로 출력까지 붙일 수는 없다.

| PP 단계 | CSA / KDA 층 | 1M에서 GPU당 MLA + 압축 인덱스 논리 크기 |
|---|---:|---:|
| 0 | 4 / 34 | 4.63 GiB |
| 1 | 5 / 29 | 5.79 GiB |

BF16 MLA는 토큰·층당 (512+64)×2 B, 인덱스는 4토큰당 132 B로 잡았다. TP8에서 이를 다시 8로 나누지 않는다. KDA는 FP32 recurrent와 BF16 convolution 가정 시 상태 슬롯·층당 8×128×128×4 + 3×3072×2 = 542,720 B다. 저장 슬롯 수는 캐시 정책에 따라 달라진다. 이 표에는 KDA 체크포인트, hybrid cache 그룹의 패딩·풀 할당, 비전, 공유 expert, 활성화, NCCL, Marlin workspace가 빠져 있다. 사용률 0.85는 GPU당 명목상 약 68 GiB의 전체 엔진 예산이다. 최종 판단에는 가장 여유가 작은 rank의 실제 할당량을 사용한다.

특히 [CSA 구현](https://github.com/vllm-project/vllm/blob/e48a6315fb225a65fdf0c48f84c0754207944c97/vllm/models/bailing_v3/nvidia/ops/csa.py)의 SM80 fallback은 후보 블록 점수를 계산하고 stable argsort로 선택한다. 1M 끝에서는 후보가 약 262,144개이며 32헤드 기준 타일이 한 행까지 줄어든다. sparse attention에 들어가는 토큰 수가 작아도 선택 비용은 계속 커진다. 예산을 키워도 이 병목은 남는다.

32K 검증 후 아래 순서로 **한 단계씩** 진행한다. 각 단계에서 A와 B에 같은 n을 넣는다. 예산 8,192가 불안정하면 4,096으로 낮추고 기록한다.

| n | 입력 n−4096 | 출력 | 목적 |
|---:|---:|---:|---|
| 131072 | 126976 | 128 | 첫 장문 기준 |
| 262144 | 258048 | 128 | TTFT 증가율 확인 |
| 524288 | 520192 | 128 | KV 용량과 시간 재평가 |
| 1048576 | 1044480 | 128 | 1M 설정의 근접 부하 |

~~~bash
# A
n=131072
bash "$ROOT/start.sh" "long-$n" "$n" 8192 0
~~~

~~~bash
# B
n=131072
grep -Ei 'cache size|maximum concurrency|available kv' "$RUN/long-$n.log"
curl -fsS "$URL/health" &&
python bench.py "$RUN/long-$n.csv" --prompt "$((n-4096))" --output 128 --warmup 0 --repeat 1 --timeout 14400
~~~

서버 초기화가 성공하고 해당 길이 1요청 이상이 수용되며 실제 생성이 완료돼야 다음 단계로 간다. timeout은 소켓 읽기 대기 한도다. TTFT가 서비스 허용 시간을 넘거나 OOM, 반복 preemption, NCCL timeout이 생기면 직전 단계로 돌아간다. 1M 근접 통과 후 정확히 상한까지 시험하려면 같은 서버에서 입력 1,048,448과 출력 128로 새 CSV를 만든다. 반복 문장 부하는 의미 검증을 대신할 수 없다. 실제 문서의 앞·중간·끝에 서로 다른 임의 코드를 넣고 위치별로 회수되는지 확인한다. 이후 APC ON도 해당 길이에서 별도로 검증한다.

## 9. 운영 후보와 종료

첫 운영 후보는 32K, C1, eager, 예산 8,192다. 6절을 통과한 경우에만 아래처럼 APC를 켠다. 7절 실측값이 있으면 예산을 교체한다.

~~~bash
bash "$ROOT/start.sh" candidate 32768 8192 1
~~~

- 로딩 OOM은 실제 PP 배치, 다른 프로세스, FP8 경로와 재패킹 피크부터 확인한다. prefill OOM은 예산을 낮춘다. KV 용량 부족은 최대 길이를 줄이고 APC OFF와 비교한다.
- Ray 대기나 NCCL 정지는 양쪽 IP, NIC, 방화벽, GPU 반환, 버전과 rank 배치를 확인한다. 필요하면 양쪽 Ray 시작 전 NCCL_DEBUG=INFO를 설정한다.
- 종료는 A에서 Ctrl+C 후 전용 클러스터인 경우에만 워커와 헤드 순으로 ray stop을 실행한다. 두 노드에서 nvidia-smi로 반환을 확인한다. 공유 Ray는 종료하지 않는다.

## 10. SM80 CSA prefill

1M용 실험 옵션이다. 8절의 기존 경로와 설정을 맞춰 비교한다. 기본값은 off다. **처음 설치할 때는 위 2절에서 새 prepare.sh를 사용하면 패치가 포함된다.** 기존 28c8721 설치는 양쪽에서 서버와 전용 Ray를 내리고 다음을 실행한다. editable 설치 기준이며 wheel 설치는 패치 후 재빌드한다.

~~~bash
source "$HOME/ling-env.sh"
cd "$APP"
git pull --ff-only origin ling33-sm80
git -C "$SRC" apply --check "$APP/csa_sm80.patch" &&
git -C "$SRC" apply "$APP/csa_sm80.patch"
~~~

양쪽에서 동일 파일을 확인하고 CPU 및 단일 GPU 검사를 한다. GPU 검사는 실가중치 없이 1M 끝부분 33개 행도 검사한다.

~~~bash
sha256sum "$SRC"/vllm/models/bailing_v3/nvidia/ops/csa{,_sm80}.py
python csa_sm80_check.py "$SRC"
TRITON_INTERPRET=1 python csa_sm80_check.py "$SRC"
CUDA_VISIBLE_DEVICES=0 python csa_sm80_check.py "$SRC" --gpu
~~~

4절대로 Ray를 다시 시작한다. 5절의 start.sh를 사용한다. 헤드 A에서 한 번에 하나만 실행하고 B에서 검사한 뒤 종료한다.

~~~bash
LING_CSA_SM80=off bash "$ROOT/start.sh" csa-off 32768 8192 0
# B 검사 후 Ctrl+C
LING_CSA_SM80=shadow bash "$ROOT/start.sh" csa-shadow 32768 8192 0
# shadow 통과 후 Ctrl+C
LING_CSA_SM80=on bash "$ROOT/start.sh" csa-on 32768 8192 0
~~~

B에서 현재 서버에 맞게 mode를 변경한다. shadow는 양쪽을 계산하고 기존 인덱스를 사용한다. 실제 요청의 2,051개 슬롯 중 하나라도 다르면 요청 번호와 최초 불일치 행을 보고하고 예외를 발생시킨다. 진단용 전용 서버에서만 사용한다.

~~~bash
mode=off
python smoke.py
if [ "$mode" = shadow ]; then
  python bench.py "$RUN/csa-shadow.csv" --warmup 0 --repeat 1
else
  python bench.py "$RUN/csa-$mode.csv" --warmup 1 --repeat 5
fi
grep -E 'Ling SM80 CSA active|SM80 CSA mismatch' "$RUN/csa-$mode.log" || true
~~~

shadow/on에서는 실제 활성화 로그를 서버 또는 Ray worker 로그에서 확인한다. 출력이 없으면 검증 보류다. off/on 완료 후 아래를 실행한다.

~~~bash
python - <<'PY'
import csv, os, pathlib, statistics
root = pathlib.Path(os.environ["RUN"])
def read(mode):
    with (root / f"csa-{mode}.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==5
    assert all((r["prompt"], r["output"]) == ("24576","128") for r in rows)
    print(mode, {k:statistics.median(float(r[k]) for r in rows)
                 for k in ("ttft_ms","decode_tps","e2e_s")})
    return {r["output_sha256"] for r in rows}
assert len(read("off") | read("on")) == 1, "Check OFF/OFF and shadow before rollout"
PY
~~~

불일치나 메모리 부족이 발생하면 off로 재시작한다. 통과하면 6절 APC 시험을 같은 모드에서 반복한 뒤 8절의 n을 늘린다. 긴 입력도 동일 길이의 off/on을 비교할 수 있는 범위에서 측정한다. shadow 시간은 성능 집계에서 제외한다. 1M에 가까운 길이는 끝 구간까지 실제로 생성돼야 통과다.

### 구현과 한계

- SM80 eager 또는 FULL_DECODE_ONLY, 비투기 실행, 32헤드·128차원·압축비 4·예산 2048 전용이다. 한 요청의 2행 이상, 완성 블록 513~262144개에서 동작한다. decode와 명시적 reference는 기존 경로를 유지한다.
- Kimi의 [키 재사용과 비교 시험](https://github.com/stozpark/kimi-k31-a100-sm80/blob/rc/sm80-prefix-fallback/tests/gpu_sm80_prefill_shard.py)을 참고했다. 요청 청크 내 FP8 키를 FP16으로 한 번 변환하고 두 쿼리가 같은 키 타일을 공유한다. 요청 간 상태를 저장하지 않는다. TP 행 분할, Markov, Marlin QDQ는 도입하지 않았다.
- Triton MMA의 FP32 누산, ReLU, 헤드 가중합, 스케일 및 순위 키 생성을 합쳤다. FP32 비트 순위와 작은 블록 ID 우선 규칙을 int64에 담고 torch.topk 후 선택한 512개만 시간순으로 정렬한다. 같은 점수의 동률은 결정적이다. 연산 순서로 인한 점수 차이는 shadow에서 검증한다.
- 1M 끝에서 파이썬 루프 단위는 기존 1행에서 최대 32행이다. int64 순위 버퍼는 최대 64 MiB다. 키, 쿼리, topk 내부 임시 메모리는 별도다. 모든 후보를 채점하므로 장문 전체 연산량은 여전히 길이의 제곱에 비례한다. 처리 속도와 메모리 절감은 실측 전이다.
- 검토 시점의 [main](https://github.com/vllm-project/vllm/blob/2db85e2172048a5dcba05531a445a87329cad59a/vllm/models/bailing_v3/nvidia/ops/csa.py)은 고정 버전과 같은 CSA 소스였다. [공식 레시피](https://github.com/vllm-project/vllm/pull/77850)는 H200/B300 대상이다. [SM80 백엔드 이슈](https://github.com/vllm-project/vllm/issues/66960), [SM80 PR](https://github.com/vllm-project/vllm/pull/68633), [별도 sparse MLA scatter 오프셋 PR](https://github.com/vllm-project/vllm/pull/78762)을 확인했다. 새 순위 버퍼는 int64 행 오프셋을 사용한다. 별도 scatter PR은 병합하지 않았다.

## 11. 실행 중인 8K 서버의 greedy A/A 및 decode 속도 진단

클라이언트만 사용한다. 서버, Ray, 빌드, 설치된 vLLM을 변경하지 않는다. 기존 Kimi의 scripts/decode_delta.py와 stock_delta.py에서 응답 검증 및 동일 history 최초 분기 분석을 가져왔다. bench.py의 스트리밍 측정도 공유한다. 헤드에서 다른 요청이 없을 때 실행한다. Python 3.12 표준 라이브러리만 필요하다.

폐쇄망이면 WSL의 최신 ling33-sm80 체크아웃 루트에서 아래 두 줄을 실행하고 생성된 pyz 한 개만 헤드로 옮긴다. 기존 결과와 패키지를 덮어쓰지 않는다.

~~~bash
python3 ling33/test_greedy_diag.py
python3 ling33/pack_diag.py ling-greedy.pyz
~~~

헤드에서 pyz가 있는 디렉터리로 이동한 뒤 실행한다. 포트는 현재 서버와 동일하게 맞춘다. 기본값은 8200이다. 설치 시 8300을 사용했다면 환경 파일의 LING_PORT=8300을 확인한다. 전체 저장소를 최신 버전으로 받은 경우 pyz 대신 python "$APP/greedy_diag.py"를 사용할 수 있다.

~~~bash
source /local_scratch/ling33/ling-env.sh
curl -fsS "http://127.0.0.1:${LING_PORT:-8200}/v1/models"
out="/local_scratch/ling33/results/aa-$(date +%Y%m%d-%H%M%S)"
python ling-greedy.pyz "$out" --plan all
cat "$out/summary.json"
~~~

| --plan | 고정 입력 및 반복 | 용도 |
|---|---|---|
| core (기본) | 7680→128, stream 5회, plain 5회, lp 10회 | 기존 결과 재현, 스트리밍과 로그확률 영향 분리 |
| speed | 512/2047/2048/2049/2052/4096/7680→64, stream 각 5회 | 입력 길이별 TTFT, TPOT, decode tok/s |
| sweep | speed + 같은 길이 lp 각 5회 + 한국어/코딩/수학 각 5회 | 경계와 실제 문장 확인 |
| all | core + sweep | 전체 105회 및 별도 워밍업 8회 |

- stream은 기존 벤치와 같은 SSE이며 따로 1회 워밍업 후 중앙값을 낸다. plain은 비스트리밍, lp는 비스트리밍 top-10이다. 모두 temperature 0, 고정 ID, seed 미지정이다. 합성 입력은 EOS를 무시하고 자연어는 일반 종료를 허용하는 raw completion이다. lp 소요 시간은 속도 비교에서 제외한다.
- 선택적으로 --server-log 실제로그경로 를 붙이면 진단 전후 활성화, Marlin/EP, AR, preemption, NaN 관련 정규식에 맞는 줄 번호를 남긴다. 일치한 줄을 직접 확인한다. 로그 미출력은 기능 비활성의 증거가 아니다.
- 각 조건 폴더에 input.json과 trial별 ID, SHA256, 종료 사유를 저장한다. lp에는 매 단계 후보별 logprob도 포함된다. summary.json의 first_token_agree와 sequence_agree는 전체 pairs 중 일치 쌍 개수다. first_diff_0based에서 0은 첫 생성 토큰이다. 그룹마다 결과가 저장된다.
- baseline-lp/pairs.json에는 45쌍의 최초 분기, 양측 선택 ID와 개별 토큰 디코딩, margin, 교차 점수, 후보 순위 및 교집합 크기가 있다. 개별 디코딩이 실패하거나 바이트 조각인 경우 ID를 기준으로 삼는다. 점수 동점의 표시 순위는 ID 오름차순이다. MISSING_ANCHOR는 후보가 빠진 경우이며 차이를 0으로 대체하지 않는다. stream과 plain은 점수가 없어 MISSING_LOGPROBS가 정상이다.
- 첫 불일치 이후는 비교하지 않는다. 쌍들은 독립 표본이 아니다. 길이 2048 전후에는 prefill 청크와 sparse 전환이 모두 영향을 줄 수 있다. 커널 원인을 단정하지 않는다. 속도는 동일 입력과 출력 길이에서 비교한다. 짧은 입력부터 느리면 eager 호출 및 TP 통신을 먼저 프로파일링한다.

### 미실시 pytest

현재 서버를 내릴 필요는 없다. GPU 시험은 전용 유휴 GPU 또는 정기 재시작 시간에 2절의 패치 적용 소스와 동일한 환경에서 수행한다. 이전 실행이 자동 차단됐다면 승인된 실행 환경에서 진행한다. 실행 명령은 [README](README.md)의 Build and qualify 절을 참고한다. PASS와 skip, 의존성 문제로 인한 수집 실패를 구분한다.

1. test_triton_mla_sparse.py에서 SM80 백엔드 선택, FP8 소프트웨어 변환, sparse MLA 수치 및 CUDA Graph 캡처·재생을 확인한다. decode 그래프 도입 전에 우선한다.
2. test_csa.py에서 링 경계, 동점, causal tail 및 긴 decode 선택을 확인한다. 별도 csa_sm80_check.py와 shadow도 필요하다.
3. test_sparse_mla_kv_cache_layout.py에서 패치가 추가한 TRITON_MLA_SPARSE의 물리적 배치와 warmup 주소 일치를 확인한다. 장문 확대 전에 수행한다. APC 상태 복원은 별도의 6절로 검증한다.

## 12. C1 decode

**현재 실행 중인 greedy 진단이 끝난 뒤에만 적용한다.** 이번 변경은 기본값을 유지한다. 서버를 내리기 전에 11절의 결과와 로그를 보존한다. 최신 prepare.sh는 13절까지 패치 6개를 적용한다. 기존 e48a6315 + 4개 패치 환경에서는 새 ling33 디렉터리를 양쪽 노드의 별도 위치로 옮기고, 전용 Ray와 서버가 종료된 뒤 아래 작업을 수행한다. 최신 serve.sh를 start.sh가 실제로 읽는 APP에 배치한다.

~~~bash
source /local_scratch/ling33/ling-env.sh
cd "$APP"
git -C "$SRC" apply --check "$APP/decode.patch" &&
git -C "$SRC" apply "$APP/decode.patch"
sha256sum "$SRC/vllm/models/bailing_v3/nvidia/ops/csa.py" \
  "$SRC/vllm/distributed/device_communicators/cuda_communicator.py" serve.sh
python -c 'import vllm; print(vllm.__file__)'
~~~

노드별 해시가 같고 실행 환경이 수정한 소스를 참조하는지 확인한다. 소스 직접 사용 시 이번 패치는 Python만 바뀐다. 설치된 wheel이 별도 복사본을 쓰면 그 복사본에도 변경을 반영해야 한다. tarball도 git apply를 쓸 수 있다. 새 설치에서는 중복 적용하지 않는다.

### CPU 확인

~~~bash
python test_decode_modes.py
python test_serve.py
python decode_policy.py "$SRC"
python decode_check.py "$SRC"
TRITON_INTERPRET=1 python decode_check.py "$SRC"
TRITON_INTERPRET=1 python decode_skip.py "$SRC"
~~~

decode_policy는 실제 소스의 분기와 모의 장치를 사용한다. decode_check는 기본 실행에서 SM80 오프라인 컴파일, 인터프리터에서 동일 점수에 대한 fused 선택과 stable sort 비교를 수행한다. decode_skip은 채점 생략 구간을 NaN으로 채워서 실제 paged score와 선택을 연결한다. CPU 결과는 [decode.log](decode.log)에 있다.

### GPU 사전 확인

두 노드 각각에서 8장이 모두 유휴 상태일 때 진행한다. README의 세 pytest도 이때 수행한다. 1장 selector 검사는 그래프 입력을 바꿔 세 번 재생한다. TP8 스크립트는 Kimi의 tests/gpu_sm80_tp_ar.py를 Ling에 맞춰 수정한 것으로 노드 내부 통신만 검사한다. PP2는 이후 실제 서빙으로 확인한다.

~~~bash
CUDA_VISIBLE_DEVICES=0 python decode_check.py "$SRC" --gpu
nvidia-smi topo -m
LING_CUSTOM_AR=0 torchrun --standalone --nproc-per-node=8 tp8_check.py
LING_CUSTOM_AR=tp8 torchrun --standalone --nproc-per-node=8 tp8_check.py
~~~

TP8 시험은 BF16 [1~5 또는 8, 4096]의 합과 입력 변경 후 그래프 재생 결과를 확인하고 rank별 중앙값 중 최댓값을 µs로 출력한다. tp8 시험에서 custom 경로가 선택되지 않으면 실패한다. NVLink/P2P 미충족 시 강제하지 말고 0으로 진행한다.

### 서버 비교 순서

4절대로 Ray를 재시작한다. 5절의 start.sh가 있는 헤드에서 **한 번에 한 서버만** 기동한다. 8K, budget 2048, C1, APC OFF, prefill 최적화 OFF를 고정한다. 첫 행과 마지막 행에 같은 기준을 다시 측정해 시간 경과에 따른 변동도 확인한다.

~~~bash
export LING_CSA_SM80=off
launch_ling_decode() {
  LING_GRAPH="$2" LING_CUSTOM_AR="$3" LING_CSA_DECODE="$4" \
    bash "$ROOT/start.sh" "$1" 8192 2048 0
}
# 각 명령 사이에 B에서 검증 후 A에서 Ctrl+C, Ray 자원 반환 확인
launch_ling_decode stock eager 0 off
launch_ling_decode shadow eager 0 shadow
launch_ling_decode graph decode 0 off
launch_ling_decode ar eager tp8 off
launch_ling_decode selector eager 0 on
launch_ling_decode graph-ar decode tp8 off
launch_ling_decode combined decode tp8 on
launch_ling_decode stock-repeat eager 0 off
~~~

B에서는 실행 태그를 A와 맞춘다. smoke와 shadow가 실패하면 다음 조합으로 넘어가지 않는다. shadow 시간은 속도 집계에서 제외한다.

~~~bash
source /local_scratch/ling33/ling-env.sh
cd "$APP"
tag=stock
python smoke.py
grep -Ei 'FULL_DECODE_ONLY|captur|replay|Ling SM80 TP8|Ling SM80 CSA decode|all.reduce|graph.*fallback' "$RUN/$tag.log" | tail -60
if [ "$tag" != shadow ]; then
    python bench.py "$RUN/$tag-7680.csv" --prompt 7680 --output 128 --warmup 1 --repeat 5
fi
~~~

- **LING_GRAPH=decode**는 Kimi의 FULL_DECODE_ONLY 설정을 사용한다. 현재 C1 요청 크기 [1]만 지정한다. prefill graph는 사용하지 않는다. 실제 캡처 완료와 replay를 worker 로그나 프로파일러에서 확인한다. 모드 요청 문자열만으로는 판정하지 않는다.
- **LING_CUSTOM_AR=tp8**은 작은 BF16 2차원 입력(폭 4096, 1~8행)에서 vLLM 기본 CustomAllreduce를 먼저 시도한다. TP8·SM80·기본 topology 검사와 그래프 버퍼 등록을 유지한다. ETP, EP, PP는 우선 처리를 하지 않는다. 그 밖의 경우 vLLM 기본 순서로 복귀한다. 1은 기존 자동 선택, 0은 CustomAllreduce 비활성이다. 0도 다른 백엔드가 선택될 수 있다. 실제 우선 경로 로그는 Ling SM80 TP8 custom AR selected이다.
- **LING_CSA_DECODE=shadow**는 같은 점수에서 기존 정렬과 fused selector의 2051개 슬롯을 비교한다. 오류 시 해당 행에서 중단하고 shadow와 graph의 조합은 거부한다. **on**은 기존 Triton radix selector를 SM80에서 사용한다. 최대 후보 262144개까지 지원하도록 범위를 열었다. 완성 블록 512개 이하 또는 가시 범위 밖에서는 채점을 생략한다. 긴 문맥에서는 여러 번 순회하는 커널이 느릴 수 있어 8K 측정값을 1M에 외삽하지 않는다.
- 실제 선택 로그가 없으면 Ray worker 로그도 확인한다. A/A가 변동하는 환경에서는 11절의 동일 history 최초 분기와 후보 차이를 함께 검토한다. 최종 후보에는 11절 core와 speed, APC 시험을 반복한다. 숫자 이상, capture 실패, 통신 오류가 나면 해당 기능을 끄고 stock으로 재시작한다. 어느 설정도 GPU 통과 전에는 운영 기본값으로 올리지 않는다.

## 13. KDA / Marlin

기존 GPU 측정을 마친 뒤 적용한다. 12절의 조합과 구분하기 위해 기본값은 기존 KDA BV32와 Marlin 정렬 off다. KDA와 Marlin은 하나씩 비교한다.

### 설치와 검증

새 설치는 prepare.sh에 포함된다. 12절까지 적용했다면 전용 서버와 Ray 종료 후 양쪽 노드에서 최신 ling33 스크립트를 준비하고 여섯 번째 패치만 적용한다. 4개 패치 상태이면 먼저 12절의 decode.patch를 적용한다. 소스 직접 참조 환경에서는 이번 Python·Triton 변경에 C++ 재빌드가 필요 없다.

~~~bash
source /local_scratch/ling33/ling-env.sh
cd "$APP"
git -C "$SRC" apply --check "$APP/low_m.patch" &&
git -C "$SRC" apply "$APP/low_m.patch"
sha256sum "$SRC"/vllm/models/bailing_v3/common/{kda.py,ops/fused_recurrent.py} \
  "$SRC"/vllm/model_executor/layers/fused_moe/experts/{marlin_moe,ling_sm80_align}.py serve.sh
~~~

양쪽 해시를 대조한다. CPU 및 오프라인 컴파일은 한 곳에서 수행한다.

~~~bash
python test_low_m.py "$SRC"
python kda_cpu.py "$SRC"
TRITON_INTERPRET=1 python kda_cpu.py "$SRC"
python route_check.py "$SRC"
TRITON_INTERPRET=1 python route_check.py "$SRC"
~~~

각 노드의 유휴 A100 한 장에서 다음 두 명령을 실행한다. 모델 전체 체크포인트는 필요 없다.

~~~bash
CUDA_VISIBLE_DEVICES=0 python route_check.py "$SRC" --gpu
CUDA_VISIBLE_DEVICES=0 python low_m_gpu.py
~~~

첫 시험은 stock CUDA 정렬과 유효 입력의 라우트·패딩을 비교하고 graph replay 입력을 변경한다. 둘째는 KDA 그래프에서 16회 입력과 슬롯을 바꾸며 BV32 대비 BF16 출력과 FP32 상태를 정확히 비교한다. 이어서 합성 FP8 expert 64개를 실제로 Marlin 형식으로 repack하고, 로컬·혼합·원격 라우팅별 W13 → SiLU → W2 → 합산 출력을 비교한다. 시간은 200회 replay를 7번 측정한 회당 중앙값(µs)이다. 한 커널의 결과만으로 서버 tok/s를 예측하지 않는다. 일치 검사 실패 시 해당 설정은 보류한다.

### 서버 실험

Ray 재시작 후 5절 start.sh가 있는 헤드에서 실행한다. A에서 한 번에 한 서버를 실행하고 B에서 검증 후 종료한다. 공통 조건은 8192/2048, APC OFF, eager, C1이다. 그래프 조합은 별도 검증한 뒤 시도한다.

~~~bash
launch_ling_low_m() {
    LING_GRAPH=eager LING_CUSTOM_AR=0 LING_CSA_SM80=off LING_CSA_DECODE=off \
      LING_KDA_BV="$2" LING_MARLIN_ALIGN="$3" \
      bash "$ROOT/start.sh" "$1" 8192 2048 0
}
launch_ling_low_m low-stock 32 off
launch_ling_low_m kda16 16 off
launch_ling_low_m kda8 8 off
launch_ling_low_m align-check 32 shadow
launch_ling_low_m align-only 32 on
~~~

B에서 태그를 맞춘다. shadow는 GPU 동기화와 CPU 비교를 하므로 성능 측정에서 제외한다. 런처 출력과 실제 적용 로그를 구분한다.

~~~bash
source /local_scratch/ling33/ling-env.sh
cd "$APP"
tag=low-stock
python smoke.py
grep -Ei 'Ling SM80 packed KDA|Ling SM80 EP8 alignment|alignment mismatch' "$RUN/$tag.log" || true
if [ "$tag" != align-check ]; then
    python bench.py "$RUN/$tag.csv" --prompt 7680 --output 128 --warmup 1 --repeat 5
fi
~~~

- **LING_KDA_BV=32/16/8**은 packed recurrent 커널의 V축 타일 폭이다. SM80, 비투기, 1~8행, H=8, V=K=128, BF16 입력, FP32 상태에서만 변경한다. C1 작업 블록은 각각 32/64/128개다. 작은 타일은 병렬성을 높이지만 Q/K와 gate를 반복해서 읽는 비용이 늘어난다. 로그는 요청값이므로 실제 상태 dtype과 microbench를 함께 확인한다.
- **LING_MARLIN_ALIGN=off/shadow/on**은 일반 FP8 W8A16 Marlin MoE의 라우트 정렬만 제어한다. EP8, 512개 중 로컬 64개, top-8, 폭 4096, 1~8행, block M=8에서 활성 라우트만 정렬한다. 로컬 expert 매핑이 없거나 레이아웃이 맞지 않으면 기본 정렬을 사용한다. LoRA·post-GEMM hook·MXFP8 활성값 에뮬레이션·batch invariant에서는 우선 경로를 사용하지 않는다. shadow는 eager 전용이며 각 로컬 expert와 원래 라우트 ID, 패딩의 조합을 비교하고 stock 결과를 사용한다. 실제 활성 로그가 없다면 Ray worker 로그와 backend, expert_map 및 실제 행 수를 확인한다.
- 최종 후보는 기존 12절 최선 설정에 한 옵션씩 추가해 재측정한다. 같은 7680→128에서 TPOT와 decode tok/s를 확인하고 11절의 A/A 결과와 대조한다. 기존 출력이 흔들리므로 같은 이력의 최초 분기·margin도 확인한다. 실측 효과가 없으면 32/off로 되돌린다.

### Kimi 재사용 및 upstream 검토

[Kimi의 정렬 코드](https://github.com/stozpark/kimi-k31-a100-sm80/blob/rc/sm80-prefix-fallback/overlay/vllm/model_executor/layers/fused_moe/experts/sm80_marlin_align.py)는 TP 전용이었다. 전역 expert ID를 EP 로컬 ID로 매핑한 뒤 원래 라우트 순서를 보존하도록 확장했다. [Kimi QDQ](https://github.com/stozpark/kimi-k31-a100-sm80/blob/rc/sm80-prefix-fallback/docs/MARLIN_QDQ_50.md)는 MXFP4 가중치 모델의 MXFP8 활성값 에뮬레이션을 가속한다. Ling FP8 W8A16에 추가 반올림을 도입하지 않았다.

검토한 [main](https://github.com/vllm-project/vllm/tree/99fde6e349349f6ee023f3c9d2ee8ce22fa9ffed)은 고정 버전과 packed recurrent 및 Marlin expert 파일이 동일했다. [#74483](https://github.com/vllm-project/vllm/pull/74483)은 Ling 3.0, [#76304](https://github.com/vllm-project/vllm/issues/76304)는 Kimi의 gate stride 관련이다. [#77897](https://github.com/vllm-project/vllm/pull/77897)은 FP8 로딩 피크를 다룬다. [#64949](https://github.com/vllm-project/vllm/pull/64949)는 Marlin 공유 메모리 동기화 관련 미병합 변경이다. 해당 PR의 H100 GPTQ/MXFP8 결과만으로 현재 SM80 FP8의 greedy 변동 원인을 특정할 수 없다. 네 건 모두 이 패치에 병합하지 않았다.

## 14. FP8 Marlin 반복 출력 조사와 선택적 동기화 패치

**기존 서버에서는 11절의 동일 이력 A/A 진단부터 실행한다.** 아래 실험은 별도 유휴 SM80 한 장을 사용한다. 서버에 패치를 적용하거나 GPU를 공유하면 기존 벤치와 비교하기 어렵다.

### 코드에서 확인한 범위

- [#64949](https://github.com/vllm-project/vllm/pull/64949)의 [e8ffdcb](https://github.com/vllm-project/vllm/pull/64949/commits/e8ffdcb461401fab9267322a656eebbeaabc4acd) 변경을 별도 파일로 보관했다. [고정 헤더](https://github.com/vllm-project/vllm/blob/e48a6315fb225a65fdf0c48f84c0754207944c97/csrc/moe/marlin_moe_wna16/marlin_template.h#L1584)와 [조사 시점 main](https://github.com/vllm-project/vllm/blob/26546a74cb5b85f8fc1a685f957d7b15ffe044d5/csrc/moe/marlin_moe_wna16/marlin_template.h)은 동일했다. sh_b와 sh_red가 저장 공간을 공유한다. 마지막 비동기 복사 대기 뒤 블록 전체를 동기화해 다른 warp가 가중치를 읽는 동안 reduction이 덮어쓰는 일을 방지한다. PR의 H100 GPTQ 재생 결과에서 Marlin racecheck 보고는 72,192건에서 0건으로 줄었지만 출력과 workspace 바이트는 같았다. 버려지는 선행 읽기에서 발생한 경합이므로 Ling의 greedy 분기를 설명하는 증거는 약하다.
- [#48032](https://github.com/vllm-project/vllm/pull/48032)와 [정렬 코드](https://github.com/vllm-project/vllm/blob/e48a6315fb225a65fdf0c48f84c0754207944c97/csrc/moe/moe_align_sum_kernels.cu#L360)를 함께 확인했다. 전역 512 experts 경로에는 atomicAdd가 있다. 한 토큰의 top-8이 서로 다르면 동일 expert 안에서 순서가 바뀔 여지가 없다. 2048행 prefill에서는 여러 토큰이 같은 expert로 갈 수 있다. 13절의 저배치 옵션은 이 구간에 적용되지 않는다. 정렬 순서가 달라도 출력이 같을 수 있다.
- [#73774](https://github.com/vllm-project/vllm/pull/73774)의 split-K atomic 누산은 우선순위가 낮다. 고정 버전의 MoE W13과 W2 모두 use_atomic_add=False다. 정렬 단계의 atomic 연산과 구분한다.

### CPU와 오프라인 컴파일

A 소스에서 실행한다. CUDA 13.0 nvcc와 ptxas, torch 헤더, Jinja2, git이 필요하다. 컴파일은 임시 디렉터리에서 수행한다.

~~~bash
python "$APP/test_marlin_probe.py" -v
python "$APP/marlin_build_check.py" "$SRC"
~~~

[실행 기록](marlin_64949.log)에서 BF16 입력, FP8 가중치, group 128, M 타일 8인 SM80 커널 세 종류의 PTX와 cubin을 A/B 모두 생성했다. 각 커널의 PTX 동기화 명령이 하나씩 증가했다. 전체 확장 빌드, 실제 dispatch, 런타임 경합, 속도는 여기서 검증되지 않는다.

### 유휴 A100에서 먼저 A만 측정

A는 기존 빌드다. 같은 GPU와 패키지에서 실행하고 결과 파일명은 매번 새로 지정한다. 모델 파일이나 Ray는 필요 없다.

~~~bash
mkdir -p "$RUN"
python "$APP/marlin_probe.py" "$RUN/A.json" --repeat 10
# 선택 사항. racecheck는 오래 걸릴 수 있다. 86이면 로그에서 커널과 위치를 확인한다.
compute-sanitizer --tool racecheck --racecheck-report all --print-level info \
  --error-exitcode 86 --log-file "$RUN/A-race.log" \
  python "$APP/marlin_probe.py" "$RUN/A-race.json" --rows 1 --align fixed --repeat 1
~~~

합성 경로는 1/8/2048행, 전역 512개 중 로컬 64개, 토큰당 로컬 한 곳과 원격 일곱 곳이다. 동일 로컬 expert로 집중시킨다. W13과 W2는 서로 독립적인 고정 입력으로 호출하고 원래 라우트 위치에서 유효한 로컬 결과만 해시한다. fixed는 같은 순서, reverse는 expert 안에서 역순, native는 매회 기본 정렬이다. 이 검사는 실제 모델의 expert 분포나 TP 통신을 재현하지 않는다.

- fixed에서 outputs가 2 이상이면 정렬을 고정해도 결과가 흔들린다. 해당 행 수와 GEMM의 racecheck, memcheck, synccheck를 각각 확인한다.
- native에서 orders만 늘고 출력이 fixed와 같으면 해당 입력에서 정렬 차이는 출력에 전파되지 않았다. reverse도 첫 fixed 결과와 비교한다.
- 모두 같으면 전체 서버의 최초 분기 위치와 logprob 차이를 먼저 본다. 합성 입력 한 종류로 다른 경로까지 배제할 수 없다.

### B가 필요할 때만 별도 빌드

A와 동일한 패치 조합의 깨끗한 소스를 별도 경로 SRC_B에 준비한다. 아래는 B 소스에서만 실행한다. prepare.sh는 이 변경을 자동 적용하지 않는다.

~~~bash
test -n "${SRC_B:?}" && test "$(realpath "$SRC_B")" != "$(realpath "$SRC")" && \
  git -C "$SRC_B" apply --check "$APP/marlin_64949.patch" && \
  git -C "$SRC_B" apply "$APP/marlin_64949.patch"
~~~

적용 성공 후 앞 절의 소스 빌드를 별도 환경에서 반복해 _moe_C를 다시 컴파일한다. A와 B에서 아래 첫 명령으로 확장 경로와 해시를 기록한다. B에서는 같은 인자로 racecheck도 반복하되 출력 이름을 B로 변경한다.

~~~bash
python -c 'import vllm._moe_C as m,hashlib,pathlib; p=pathlib.Path(m.__file__); print(p,hashlib.sha256(p.read_bytes()).hexdigest())'
python "$APP/marlin_probe.py" "$RUN/B.json" --repeat 10
python "$APP/marlin_probe.py" --compare "$RUN/A.json" "$RUN/B.json"
~~~

가중치·입력·고정 순서가 다르면 비교를 거부한다. 같은 조건의 반복과 빌드 간 출력이 하나로 일치하지 않으면 종료 코드 1이다. A가 흔들리고 B가 안정되더라도 실제 판단은 양 노드에 같은 빌드를 배치한 뒤 기존 eager, APC OFF, 2048 batched tokens, 7680→128에서 A/A와 B/B의 최초 분기 및 TPOT를 비교해 내린다. 이때 CUDA Graph, 통신, KDA, CSA, 저배치 정렬 옵션을 동시에 바꾸지 않는다.
