# SM80 진단과 KDA 통합 실험

모든 노드에 같은 커밋의 overlay를 설치한다. 기존 운영 환경과 포트는 유지한다.
두 실험은 실행 모드가 다르다. 첫 번째 진단에서 필요한 정보를 얻은 뒤에만
두 번째 실험을 진행한다.

## 1. P7 단일 기동 진단

기존 spec4 Marlin QDQ 기동 인수에서 graph 값을 eager로 바꾸고 아래 옵션을
모든 노드에 동일하게 전달한다. C1 텍스트, TP8 PP4, 순차 요청, prefix 캐시
비활성화가 필요하다. 두 디렉터리는 비어 있는 공유 경로를 사용한다.
아래 예시는 별도 서버의 포트가 8422인 경우다.

```bash
--graph eager --seqs 1 --text-only \
--prefill-shard guarded-rows --prefill-key-reuse \
--topk-probe /shared/private/p7-control \
--diagnose-dir /shared/private/p7-trace --diagnose-kernels \
--pp-profile-limit 16 --pp-profile-every 1
```

```bash
python scripts/topk_probe.py --root /shared/private/p7-control \
  --url http://127.0.0.1:8422/v1/completions --model kimi-k31 \
  --ids p7_ids.json --position 15
python scripts/diagnose_sm80.py /shared/private/p7-trace > summary.json
python scripts/diagnose_sm80.py /shared/private/p7-trace --compare 1 2 > diff.json
```

기존 [Top-K 실험 가이드](TOPK_PROBE.md)의 C/E 자동 중단 조건과 추가 A/B/D
옵션을 그대로 쓴다. summary의 trials 값과 클라이언트 JSONL의 trial을 대조해
실제 요청 번호를 선택한다. 번호는 워커가 관찰한 신규 요청 순서이며 1부터
시작한다. 먼저 C/C, 그다음 E/E를 비교한다. C/E는 정렬 자체의 효과를 본다.
자동 중단되면 같은 서버에서 --arms CE 로 교차 검증할 수 있다.

- request별 prefill 및 decode 각각 최대 16개 scheduler step을 수집한다.
  --pp-profile-context MIN MAX 로 관심 구간을 제한할 수 있다. 긴 요청의
  마지막 구간을 보려면 범위를 조정한다. 기본값은 최초 구간에 집중한다.
- 각 지점에서 8행 이하는 전부, 그보다 크면 첫 행과 마지막 행을 복사한다.
  샘플의 dtype과 shape, SHA-256을 저장한다. ID에는 행별 정렬 후 해시도 남긴다.
  원본 가중치, activation 전체, KV 데이터는 저장하지 않는다.
- prefill_raw와 prefill_published는 정렬 전후 논리 ID다. decode_ids는
  target indexer의 decode 결과다. sparse_mla는 Triton MQA 결과,
  moe_ids와 moe_weights는 Marlin 일반 apply 경로에서 본 라우팅이다.
  다른 backend, dense attention, 우회된 모듈은 항목이 없을 수 있다.
- missing_ranks, incomplete_hooks, trace_counts, unmatched_step, unaligned_trace를
  먼저 확인한다. matched_rank_steps=0 또는 필수 항목 누락은 판정 불가다.
  first.any는 첫 관측 차이, first.non_order는 순서 차이를 제외한 첫 차이다.
  order_only는 ID 다중집합 일치, multiset_changed는 중복 포함 ID 변경을 뜻한다.
  단계별 context_before와 레이어 번호 순으로 비교한다. 서로 다른 spec 단계나
  이미 생성 결과가 갈린 이후의 차이는 원인으로 해석하지 않는다. 비교기는
  스케줄 형태를 검사하며 동일 토큰 prefix는 클라이언트 로그에서 확인해야 한다.
- stage_median_ms는 해당 stage의 수집 rank 및 step 중앙값이다. slow_layers와
  layers의 attention_ms, indexer_ms, mlp_ms는 중첩될 수 있다. null은 미측정이다.
  --diagnose-kernels는 각 PP stage의 TP0에서 phase별 첫 표본에 한해
  torch.profiler CUDA로 커널별 누적 시간을 수집한다. CUPTI가 필요하다.
  kernel_samples의 top이 비어 있으면 미측정이다. 합산 시간은 동시 실행을 포함한다.
  CUPTI가 없는 환경에서는 이 옵션을 생략한다. 보조 스트림, 해시 수집, 파일 I/O,
  초기 컴파일과 profiler 자체가 시간에 영향을 준다. 운영 TTFT 비교에 쓰지 않는다.

CUDA Graph 재생 시 Python 훅은 다시 실행되지 않는다. 이 진단은 eager 전용이며
graph decode에서만 생기는 문제는 배제하지 못한다. 진단 없이 속도를 측정하려면
--diagnose-dir, --diagnose-kernels, --topk-probe를 뺀다.

## 2. 기존 최적 조합에서 KDA 검증

기존 graph decode 기동 인수에 아래 두 옵션만 추가한다. 다른 진단 옵션은 끈다.

```bash
--kda-integrated --kda-prefill-plan metadata
```

TP8 PP3/4 C1 SM80, Kimi 93층, guarded-rows와 key reuse, FULL_DECODE_ONLY가
필요하다. prefix caching과 static PP는 끈다. 통합 플래그를 생략하면 기존
KDA 실험의 eager 격리 조건이 적용된다. 순수 단일 prefill에서만 plan을 생성하며
decode, 혼합 배치, spec 검증 단계에는 기존 경로를 쓴다. 서버 로그에서
`SM80 KDA C1 prefill plan dispatched`를 확인한다. 없으면 효과를 판정하지 않는다.

먼저 동일 입력의 off 대비 metadata 결과와 TPOT, TTFT를 확인한다.
metadata-store는 별도 기동 후보이며 Akk 전체 쓰기의 실GPU 검증이 필요하다.
기존 대조군과 비교할 때 입력 토큰, batch 토큰, 그래프 설정과 prefix 조건을 고정한다.
어느 쪽도 GPU 동등성이나 성능이 검증된 상태가 아니다.

## Boot B 재분석 (trace schema 2)

이전 추적기는 KimiDecoderLayer를 keyword argument로 호출하는 실제
forward의 입력을 누락했다. 또한 Attention Residual이 활성화된 모델에서
`block_residual = hidden_states.new_empty(...)`의 미기록 미래 블록까지
`output2` 해시에 포함했다. 원본의 `attn_res` 커널은 현재 유효 블록만
읽고 경계 레이어에서 다음 블록을 기록하므로 미기록 영역 차이는 모델
연산 차이의 증거가 아니다.

기존 Boot B JSONL이 있다면 모델을 올리지 않고 새 분석기만 실행한다.

```bash
python scripts/diagnose_sm80.py /path/to/boot-b-trace --compare 1 2
```

`legacy_unmasked_residual_skipped`는 구버전의 3D residual 해시를
보수적으로 제외한 횟수다. 기존 해시에서 유효 블록만 복원할 수는 없다.
요청 번호는 P7의 실제 비교 대상에 맞춘다. 새 자료에서는
`attn_res_live_blocks`가 레이어별 입력/출력 유효 블록 수를 기록한다.
빈 객체이면 Attention Residual 경로가 활성화되지 않았다. 기존
2D residual은 그대로 기록한다. 새 자료에서는 keyword 입력과
layer 0의 attention 입출력, o_proj 입출력, RMSNorm 및 MLP 경계도 기록한다.
Attention Residual 경로의 함수형 norm은 RMSNorm 모듈 훅을 우회할 수
있으므로 attention/MLP 입력을 함께 확인한다.

trace schema가 다른 기록은 직접 비교하지 않는다. 정상 모델 연산과
미사용 버퍼 구분을 위한 진단 변경이며 모델의 버퍼를 초기화하거나
커널, 추론 수식, 기본 기동 설정을 변경하지 않는다. 추론 결과 변동
자체는 별도 조사 대상이다.
