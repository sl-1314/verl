#!/usr/bin/env bash
set -euo pipefail

# Qwen4-35B-A3B-FP8 DAPO-Math RL Launcher (SGLang + NeMo-AutoModel + verl V1 PPOTrainerSync)
# Default target: 4 nodes x 8 H20-3e (32 GPUs), 2K prompt + 64K response (66K).

PRECISION="${PRECISION:-fp8}" # fp8 | bf16
if [[ "${PRECISION}" == "fp8" ]]; then
  DEFAULT_MODEL="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-xt-ai-search/ai-search/wangshulin02/models/Qwen4-35B-A3B-FP8"
elif [[ "${PRECISION}" == "bf16" ]]; then
  DEFAULT_MODEL="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-xt-ai-search/ai-search/deepsearch_files_xtssd/LLMbasemodels/huggingface.co/Qwen/Qwen4-35B-A3B"
else
  echo "ERROR: PRECISION must be fp8 or bf16, got '${PRECISION}'" >&2
  exit 2
fi

MODEL_PATH="${MODEL_PATH:-${DEFAULT_MODEL}}"
TRAIN_FILE="${TRAIN_FILE:-/mnt/dolphinfs/ssd_pool/docker/user/hadoop-xt-ai-search/ai-search/wangshulin02/qwen35_bi/data/dapo/dapo-math-17k-uniq.parquet}"
VAL_FILE="${VAL_FILE:-/mnt/dolphinfs/ssd_pool/docker/user/hadoop-xt-ai-search/ai-search/wangshulin02/qwen4_dapo/data/aime-2024-30uniq.parquet}"

NNODES="${NNODES:-4}"
NGPUS_PER_NODE="${NGPUS_PER_NODE:-8}"

# Sequence & Batch knobs (default 2K + 64K = 66K)
PROMPT_LEN="${PROMPT_LEN:-2048}"
RESP_LEN="${RESP_LEN:-65536}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-$((PROMPT_LEN + RESP_LEN + 2048))}"

if [[ -z "${CP_SIZE:-}" ]]; then
  if [[ "${RESP_LEN}" -le 16384 ]]; then
    CP_SIZE=1
  else
    CP_SIZE=4
  fi
fi
EP_SIZE="${EP_SIZE:-8}"
DP_REPLICATE="${DP_REPLICATE:-1}"
DISPATCHER="${DISPATCHER:-deepep}"
if [[ "${EP_SIZE}" == "1" ]]; then
  DISPATCHER="torch"
fi
ATTN_BACKEND="${ATTN_BACKEND:-fa4}"
HYBRID_ENGINE="${HYBRID_ENGINE:-true}"
if [[ -z "${PARAM_OFFLOAD:-}" ]]; then
  if [[ "${HYBRID_ENGINE}" == "true" ]]; then
    PARAM_OFFLOAD="true"
  else
    PARAM_OFFLOAD="false"
  fi
fi
OPTIMIZER_OFFLOAD="${OPTIMIZER_OFFLOAD:-true}"

# Keep <=21504 under CP=4+FA4 to stay safely under fa4_qsa int32 mask limit (M <= 23,152)
if [[ -z "${MAX_TOK_PER_GPU:-}" ]]; then
  if [[ "${CP_SIZE}" -eq 4 && "${RESP_LEN}" -ge 65536 ]]; then
    MAX_TOK_PER_GPU=21504
  else
    MAX_TOK_PER_GPU="$(( (PROMPT_LEN + RESP_LEN + 2048 + CP_SIZE - 1) / CP_SIZE ))"
    if [[ "${MAX_TOK_PER_GPU}" -lt 17408 ]]; then
      MAX_TOK_PER_GPU=17408
    fi
  fi
fi

TRAIN_BS="${TRAIN_BS:-32}"
MINI_BS="${MINI_BS:-32}"
ROLLOUT_N="${ROLLOUT_N:-8}"
ROLLOUT_TP="${ROLLOUT_TP:-8}"
ROLLOUT_EP="${ROLLOUT_EP:-1}"
ROLLOUT_GPU_MEM="${ROLLOUT_GPU_MEM:-0.65}"
ROLLOUT_MAX_REQS="${ROLLOUT_MAX_REQS:-64}"
ROLLOUT_CHUNK="${ROLLOUT_CHUNK:-8192}"
ENTROPY_CHUNKING="${ENTROPY_CHUNKING:-true}"

TOTAL_STEPS="${TOTAL_STEPS:-5}"
VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-false}"
TEST_FREQ="${TEST_FREQ:--1}"
SAVE_FREQ="${SAVE_FREQ:--1}"
SAVE_HF_MODEL="${SAVE_HF_MODEL:-false}"
SAVE_CONTENTS="${SAVE_CONTENTS:-}"
FILTER_GROUPS="${FILTER_GROUPS:-true}"
ROUTER_REPLAY_MODE="${ROUTER_REPLAY_MODE:-R3}"
ENABLE_ROLLOUT_R3="false"
if [[ "${ROUTER_REPLAY_MODE}" == "R3" ]]; then
  ENABLE_ROLLOUT_R3="true"
fi
GATE_PRECISION="${GATE_PRECISION:-float32}"
AUX_LOSS_COEFF="${AUX_LOSS_COEFF:-0.0}"

FP8_DISPATCH="${FP8_DISPATCH:-true}"
STORE_REMAINDERS="${STORE_REMAINDERS:-true}"
SGLANG_FP8_GEMM_BACKEND="${SGLANG_FP8_GEMM_BACKEND:-deep_gemm}"
SGLANG_MOE_BACKEND="${SGLANG_MOE_BACKEND:-triton}"
ENABLE_MTP="${ENABLE_MTP:-false}"
ENABLE_MTP_TRAIN="${ENABLE_MTP_TRAIN:-false}"
LOAD_MTP="${LOAD_MTP:-false}"
MTP_DETACH_ENCODER="${MTP_DETACH_ENCODER:-false}"
MTP_LOSS_SCALING_FACTOR="${MTP_LOSS_SCALING_FACTOR:-0.1}"
MTP_STEPS="${MTP_STEPS:-2}"
MTP_TOPK="${MTP_TOPK:-1}"
MTP_DRAFT_TOKENS="${MTP_DRAFT_TOKENS:-3}"

if [[ "${PRECISION}" == "fp8" ]]; then
  EXPERTS_BACKEND="deep_gemm"
  FP8_NATIVE="true"
  FP8_KEEP_MASTER="true"
  export QWEN4_FAST_REFIT="${QWEN4_FAST_REFIT:-1}"
else
  EXPERTS_BACKEND="torch_mm"
  FP8_NATIVE="false"
  FP8_KEEP_MASTER="false"
  FP8_DISPATCH="false"
fi

if [[ "${PARAM_OFFLOAD}" == "true" ]]; then
  export QWEN4_COLOCATE_CHAIN_OFFLOAD="${QWEN4_COLOCATE_CHAIN_OFFLOAD:-1}"
  export QWEN4_PINNED_OFFLOAD="${QWEN4_PINNED_OFFLOAD:-1}"
fi
# Keep expandable_segments=True for 64K variable lengths; set =1 only for 8K short-seq runs
export QWEN4_DISABLE_EXPANDABLE_SEGMENTS="${QWEN4_DISABLE_EXPANDABLE_SEGMENTS:-0}"

EXP_NAME="${EXP_NAME:-qwen4_${PRECISION}_cp${CP_SIZE}_ep${EP_SIZE}_dpr${DP_REPLICATE}_${ATTN_BACKEND}_disp${FP8_DISPATCH}}"
PROJECT_NAME="${PROJECT_NAME:-qwen4_35b_fp8_rl}"
CKPT_DIR="${CKPT_DIR:-/mnt/dolphinfs/ssd_pool/docker/user/hadoop-xt-ai-search/ai-search/wangshulin02/qwen4_fp8_rl/checkpoints/${EXP_NAME}}"

OVERLONG_LEN="${OVERLONG_LEN:-4096}"
if [[ "${OVERLONG_LEN}" -ge "${RESP_LEN}" ]]; then
  OVERLONG_LEN="$((RESP_LEN / 4))"
fi

CMD=(
  /usr/local/bin/python -P -u -m verl.trainer.main_ppo
  model_engine=automodel
  "data.train_files=${TRAIN_FILE}"
  "data.val_files=${VAL_FILE}"
  "data.train_batch_size=${TRAIN_BS}"
  "data.max_prompt_length=${PROMPT_LEN}"
  "data.max_response_length=${RESP_LEN}"
  data.filter_overlong_prompts=true
  data.truncation=error
  "actor_rollout_ref.model.path=${MODEL_PATH}"
  actor_rollout_ref.model.trust_remote_code=true
  actor_rollout_ref.model.use_remove_padding=true
  "actor_rollout_ref.hybrid_engine=${HYBRID_ENGINE}"
  actor_rollout_ref.actor.automodel.distributed_strategy=fsdp2
  "actor_rollout_ref.actor.automodel.ep_size=${EP_SIZE}"
  "actor_rollout_ref.actor.automodel.cp_size=${CP_SIZE}"
  "actor_rollout_ref.actor.automodel.dp_replicate_size=${DP_REPLICATE}"
  actor_rollout_ref.actor.automodel.activation_checkpointing=true
  actor_rollout_ref.actor.automodel.language_model_only=true
  actor_rollout_ref.actor.automodel.freeze_ple_embeddings=true
  "actor_rollout_ref.actor.automodel.router_replay.mode=${ROUTER_REPLAY_MODE}"
  "actor_rollout_ref.actor.automodel.param_offload=${PARAM_OFFLOAD}"
  "actor_rollout_ref.actor.automodel.optimizer_offload=${OPTIMIZER_OFFLOAD}"
  "actor_rollout_ref.actor.automodel.entropy_from_logits_with_chunking=${ENTROPY_CHUNKING}"
  "actor_rollout_ref.actor.automodel.entropy_checkpointing=${ENTROPY_CHUNKING}"
  actor_rollout_ref.actor.automodel.model_dtype=bf16
  actor_rollout_ref.actor.automodel.mp_reduce_dtype=bf16
  actor_rollout_ref.actor.automodel.mp_output_dtype=null
  "actor_rollout_ref.actor.automodel.backend_config.attn=${ATTN_BACKEND}"
  "actor_rollout_ref.actor.automodel.backend_config.dispatcher=${DISPATCHER}"
  "actor_rollout_ref.actor.automodel.backend_config.experts=${EXPERTS_BACKEND}"
  actor_rollout_ref.actor.automodel.backend_config.linear=torch
  actor_rollout_ref.actor.automodel.backend_config.rms_norm=torch_fp32
  actor_rollout_ref.actor.automodel.backend_config.rope_fusion=false
  "actor_rollout_ref.actor.automodel.backend_config.gate_precision=${GATE_PRECISION}"
  actor_rollout_ref.actor.automodel.backend_config.enable_hf_state_dict_adapter=true
  "+actor_rollout_ref.actor.automodel.backend_config.fp8_native=${FP8_NATIVE}"
  "+actor_rollout_ref.actor.automodel.backend_config.fp8_keep_master_weights=${FP8_KEEP_MASTER}"
  "+actor_rollout_ref.actor.automodel.backend_config.fp8_dispatch=${FP8_DISPATCH}"
  "actor_rollout_ref.actor.automodel.moe_overrides.aux_loss_coeff=${AUX_LOSS_COEFF}"
  actor_rollout_ref.actor.optim.optimizer=FusedAdam
  actor_rollout_ref.actor.optim.optimizer_impl=transformer_engine.pytorch.optimizers.fused_adam
  actor_rollout_ref.actor.optim.lr=1e-6
  actor_rollout_ref.actor.optim.lr_warmup_steps=0
  actor_rollout_ref.actor.optim.master_weights=true
  actor_rollout_ref.actor.optim.master_weight_dtype=fp32
  "actor_rollout_ref.actor.optim.store_param_remainders=${STORE_REMAINDERS}"
  actor_rollout_ref.actor.optim.exp_avg_dtype=fp32
  actor_rollout_ref.actor.optim.exp_avg_sq_dtype=fp32
  +actor_rollout_ref.actor.optim.override_optimizer_config.adam_w_mode=true
  "actor_rollout_ref.actor.ppo_mini_batch_size=${MINI_BS}"
  "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${MAX_TOK_PER_GPU}"
  actor_rollout_ref.actor.use_kl_loss=false
  actor_rollout_ref.actor.entropy_coeff=0.0
  actor_rollout_ref.actor.clip_ratio_low=0.2
  actor_rollout_ref.actor.clip_ratio_high=0.28
  actor_rollout_ref.actor.loss_agg_mode=token-mean
  actor_rollout_ref.rollout.name=sglang
  actor_rollout_ref.rollout.mode=async
  actor_rollout_ref.rollout.load_format=auto
  actor_rollout_ref.rollout.dtype=bfloat16
  "actor_rollout_ref.rollout.tensor_model_parallel_size=${ROLLOUT_TP}"
  actor_rollout_ref.rollout.data_parallel_size=1
  "actor_rollout_ref.rollout.expert_parallel_size=${ROLLOUT_EP}"
  "actor_rollout_ref.rollout.n=${ROLLOUT_N}"
  actor_rollout_ref.rollout.enforce_eager=false
  actor_rollout_ref.rollout.free_cache_engine=true
  "actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEM}"
  "actor_rollout_ref.rollout.max_model_len=${MAX_MODEL_LEN}"
  "actor_rollout_ref.rollout.prompt_length=${PROMPT_LEN}"
  "actor_rollout_ref.rollout.response_length=${RESP_LEN}"
  "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${MAX_TOK_PER_GPU}"
  "actor_rollout_ref.rollout.enable_rollout_routing_replay=${ENABLE_ROLLOUT_R3}"
  actor_rollout_ref.rollout.temperature=1.0
  actor_rollout_ref.rollout.checkpoint_engine.backend=naive
  actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=512
  +actor_rollout_ref.rollout.engine_kwargs.sglang.language_model_only=true
  +actor_rollout_ref.rollout.engine_kwargs.sglang.admin_api_key=qwen4-fp8-key
  "+actor_rollout_ref.rollout.engine_kwargs.sglang.chunked_prefill_size=${ROLLOUT_CHUNK}"
  "+actor_rollout_ref.rollout.engine_kwargs.sglang.max_running_requests=${ROLLOUT_MAX_REQS}"
  +actor_rollout_ref.rollout.engine_kwargs.sglang.watchdog_timeout=1800
  algorithm.adv_estimator=grpo
  algorithm.use_kl_in_reward=false
  "algorithm.filter_groups.enable=${FILTER_GROUPS}"
  algorithm.filter_groups.metric=reward
  reward.reward_manager.name=dapo
  "+reward.reward_kwargs.max_resp_len=${RESP_LEN}"
  +reward.reward_kwargs.overlong_buffer_cfg.enable=true
  "+reward.reward_kwargs.overlong_buffer_cfg.len=${OVERLONG_LEN}"
  +reward.reward_kwargs.overlong_buffer_cfg.penalty_factor=1.0
  +reward.reward_kwargs.overlong_buffer_cfg.log=false
  trainer.v1.trainer_mode=sync
  "trainer.logger=[console,tensorboard]"
  "trainer.project_name=${PROJECT_NAME}"
  "trainer.experiment_name=${EXP_NAME}"
  "trainer.n_gpus_per_node=${NGPUS_PER_NODE}"
  "trainer.nnodes=${NNODES}"
  trainer.total_epochs=1
  "trainer.total_training_steps=${TOTAL_STEPS}"
  "trainer.val_before_train=${VAL_BEFORE_TRAIN}"
  "trainer.test_freq=${TEST_FREQ}"
  "trainer.save_freq=${SAVE_FREQ}"
  "trainer.default_local_dir=${CKPT_DIR}"
)

if [[ -n "${SAVE_CONTENTS}" ]]; then
  CMD+=("actor_rollout_ref.actor.checkpoint.save_contents=${SAVE_CONTENTS}")
elif [[ "${SAVE_HF_MODEL}" == "true" ]]; then
  CMD+=("actor_rollout_ref.actor.checkpoint.save_contents=[model,optimizer,extra,hf_model]")
fi

if [[ "${PRECISION}" == "fp8" ]]; then
  CMD+=(
    "+actor_rollout_ref.rollout.engine_kwargs.sglang.fp8_gemm_runner_backend=${SGLANG_FP8_GEMM_BACKEND}"
    "+actor_rollout_ref.rollout.engine_kwargs.sglang.moe_runner_backend=${SGLANG_MOE_BACKEND}"
  )
fi

if [[ "${ENABLE_MTP}" == "true" || "${ENABLE_MTP_TRAIN}" == "true" || "${LOAD_MTP}" == "true" ]]; then
  CMD+=(
    "actor_rollout_ref.model.mtp.enable=true"
    "actor_rollout_ref.model.mtp.enable_rollout=${ENABLE_MTP}"
    "actor_rollout_ref.model.mtp.enable_train=${ENABLE_MTP_TRAIN}"
    "actor_rollout_ref.model.mtp.detach_encoder=${MTP_DETACH_ENCODER}"
    "actor_rollout_ref.model.mtp.mtp_loss_scaling_factor=${MTP_LOSS_SCALING_FACTOR}"
  )
  if [[ "${ENABLE_MTP}" == "true" ]]; then
    CMD+=(
      "actor_rollout_ref.model.mtp.speculative_algorithm=EAGLE"
      "actor_rollout_ref.model.mtp.speculative_num_steps=${MTP_STEPS}"
      "actor_rollout_ref.model.mtp.speculative_eagle_topk=${MTP_TOPK}"
      "actor_rollout_ref.model.mtp.speculative_num_draft_tokens=${MTP_DRAFT_TOKENS}"
    )
  fi
fi

CMD+=("$@")

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  printf '[DRY_RUN] Command:\n  %q' "${CMD[0]}"
  printf ' %q' "${CMD[@]:1}"
  printf '\n'
  exit 0
fi

"${CMD[@]}"
