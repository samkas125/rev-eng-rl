#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

BACKEND="verl"
SANITY_OVERFIT=false
DRY_RUN=false
PROBE_BUDGET=""
MAX_TURNS=""
SKIP_LOSS_MASK_CHECK=false

usage() {
  cat <<'EOF'
Usage: ./scripts/train_grpo.sh [OPTIONS]

Launch multi-turn (or static B=0) GRPO training for Bytecode Archaeology on 1x A100 80GB.

Options:
  --backend <verl|prime>   RL training backend (default: verl)
  --probe-budget <N>       Override per-episode dynamic probe budget (supports 0)
  --max-turns <N>          Override max interaction turns per episode (>= 1)
  --static-only            Run static-only baseline (--probe-budget 0 --max-turns 1)
  --sanity-overfit         Run 20-step 64-task Tier-0 overfit sanity check
  --skip-loss-mask-check   Skip pre-training scripts/verify_loss_mask.py gate
  --dry-run                Print resolved setup and command without executing
  -h, --help               Show this help message and exit
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --backend)
      if [[ $# -lt 2 ]]; then
        echo "Error: --backend requires an argument (verl|prime)" >&2
        exit 1
      fi
      BACKEND="$2"
      shift 2
      ;;
    --backend=*)
      BACKEND="${1#*=}"
      shift
      ;;
    --probe-budget)
      if [[ $# -lt 2 ]]; then
        echo "Error: --probe-budget requires a non-negative integer" >&2
        exit 1
      fi
      PROBE_BUDGET="$2"
      shift 2
      ;;
    --probe-budget=*)
      PROBE_BUDGET="${1#*=}"
      shift
      ;;
    --max-turns)
      if [[ $# -lt 2 ]]; then
        echo "Error: --max-turns requires an integer >= 1" >&2
        exit 1
      fi
      MAX_TURNS="$2"
      shift 2
      ;;
    --max-turns=*)
      MAX_TURNS="${1#*=}"
      shift
      ;;
    --static-only)
      PROBE_BUDGET="0"
      MAX_TURNS="1"
      shift
      ;;
    --sanity-overfit)
      SANITY_OVERFIT=true
      shift
      ;;
    --skip-loss-mask-check)
      SKIP_LOSS_MASK_CHECK=true
      shift
      ;;
    --dry-run)
      DRY_RUN=true
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Error: Unknown argument: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

if [[ "${BACKEND}" != "verl" && "${BACKEND}" != "prime" ]]; then
  echo "Error: Invalid --backend '${BACKEND}'. Expected 'verl' or 'prime'." >&2
  exit 1
fi

if [[ -n "${PROBE_BUDGET}" ]] && ! [[ "${PROBE_BUDGET}" =~ ^[0-9]+$ ]]; then
  echo "Error: Invalid --probe-budget '${PROBE_BUDGET}'. Expected a non-negative integer." >&2
  exit 1
fi

if [[ -n "${MAX_TURNS}" ]] && { ! [[ "${MAX_TURNS}" =~ ^[0-9]+$ ]] || [[ "${MAX_TURNS}" -lt 1 ]]; }; then
  echo "Error: Invalid --max-turns '${MAX_TURNS}'. Expected an integer >= 1." >&2
  exit 1
fi

if [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
  PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3)"
else
  PYTHON_BIN="$(command -v python)"
fi

if [[ -x "${REPO_ROOT}/.venv/bin/bytecode-build-datasets" ]]; then
  BUILD_DATASETS_CMD=("${REPO_ROOT}/.venv/bin/bytecode-build-datasets")
elif command -v bytecode-build-datasets >/dev/null 2>&1; then
  BUILD_DATASETS_CMD=("$(command -v bytecode-build-datasets)")
else
  BUILD_DATASETS_CMD=("${PYTHON_BIN}" "-m" "bytecode_arch.eval.build_datasets")
fi

IS_STATIC=false
if [[ "${PROBE_BUDGET}" == "0" && "${MAX_TURNS}" == "1" ]]; then
  IS_STATIC=true
fi

DATA_DIR="${REPO_ROOT}/data"
EVAL_FILE="${DATA_DIR}/eval_suite_400.jsonl"
VERL_TRAIN_CHECK="${DATA_DIR}/verl/train_easy.jsonl"
VERL_STATIC_EVAL_CHECK="${DATA_DIR}/verl_static/eval_suite_400.jsonl"

if [[ "${BACKEND}" == "verl" ]]; then
  if [[ "${IS_STATIC}" == true ]]; then
    OVERFIT_SRC="${DATA_DIR}/verl_static/train_easy.jsonl"
    OVERFIT_FILE="${DATA_DIR}/verl_static/train_tier0_overfit64.jsonl"
    OVERFIT_REL="data/verl_static/train_tier0_overfit64.jsonl"
  else
    OVERFIT_SRC="${DATA_DIR}/verl/train_easy.jsonl"
    OVERFIT_FILE="${DATA_DIR}/verl/train_tier0_overfit64.jsonl"
    OVERFIT_REL="data/verl/train_tier0_overfit64.jsonl"
  fi
else
  OVERFIT_SRC="${DATA_DIR}/train_easy.jsonl"
  OVERFIT_FILE="${DATA_DIR}/train_tier0_overfit64.jsonl"
  OVERFIT_REL="data/train_tier0_overfit64.jsonl"
fi

has_train_datasets() {
  shopt -s nullglob
  local files=("${DATA_DIR}"/train_*.jsonl)
  shopt -u nullglob
  [[ ${#files[@]} -gt 0 ]]
}

ensure_datasets() {
  local need_build=false
  if ! has_train_datasets || [[ ! -f "${EVAL_FILE}" ]] || [[ ! -f "${VERL_TRAIN_CHECK}" ]] || [[ ! -f "${VERL_STATIC_EVAL_CHECK}" ]]; then
    need_build=true
  fi

  if [[ "${need_build}" == true ]]; then
    local build_args=("--output-dir" "${DATA_DIR}")
    if [[ "${DRY_RUN}" == true ]]; then
      echo "[dry-run] Datasets missing in ${DATA_DIR}; would run:"
      printf '  %q' "${BUILD_DATASETS_CMD[@]}" "${build_args[@]}"
      printf '\n'
    else
      mkdir -p "${DATA_DIR}"
      echo "[train_grpo] Building datasets into ${DATA_DIR}..."
      if ! "${PYTHON_BIN}" -c "import bytecode_arch.eval.build_datasets" >/dev/null 2>&1; then
        echo "Error: bytecode_arch.eval.build_datasets is not available to build missing datasets in ${DATA_DIR}." >&2
        exit 1
      fi
      "${BUILD_DATASETS_CMD[@]}" "${build_args[@]}"
    fi
  fi

  if [[ "${SANITY_OVERFIT}" == true && ! -f "${OVERFIT_FILE}" ]]; then
    if [[ "${DRY_RUN}" == true ]]; then
      echo "[dry-run] Sanity overfit file missing; would slice 64 Tier-0 tasks:"
      echo "  head -n 64 ${OVERFIT_SRC} > ${OVERFIT_FILE}"
    else
      if [[ ! -f "${OVERFIT_SRC}" ]]; then
        echo "Error: Expected Tier-0 dataset at ${OVERFIT_SRC}." >&2
        exit 1
      fi
      mkdir -p "$(dirname "${OVERFIT_FILE}")"
      head -n 64 "${OVERFIT_SRC}" > "${OVERFIT_FILE}"
    fi
  fi
}

check_gpu() {
  if command -v nvidia-smi >/dev/null 2>&1; then
    if ! nvidia-smi -L >/dev/null 2>&1; then
      echo "Error: nvidia-smi failed to detect a CUDA GPU. Use --dry-run on CPU/macOS hosts." >&2
      exit 1
    fi
    return 0
  fi

  if ! "${PYTHON_BIN}" -c "import torch; assert torch.cuda.is_available()" >/dev/null 2>&1; then
    echo "Error: No CUDA GPU detected (neither nvidia-smi nor torch.cuda.is_available()). Use --dry-run to inspect the launch command." >&2
    exit 1
  fi
}

ensure_datasets

if [[ "${BACKEND}" == "verl" ]]; then
  if [[ "${IS_STATIC}" == true ]]; then
    CONFIG_NAME="grpo_qwen3_4b_verl_static"
    CONFIG_PATH="${REPO_ROOT}/configs/grpo_qwen3_4b_verl_static.yaml"
    SANITY_EXP_NAME="grpo_qwen3_4b_static_sanity_overfit64"
  else
    CONFIG_NAME="grpo_qwen3_4b_verl"
    CONFIG_PATH="${REPO_ROOT}/configs/grpo_qwen3_4b_verl.yaml"
    SANITY_EXP_NAME="grpo_qwen3_4b_sanity_overfit64"
  fi

  CMD=(
    "${PYTHON_BIN}" -m verl.trainer.main_ppo
    --config-path "${REPO_ROOT}/configs"
    --config-name "${CONFIG_NAME}"
  )

  if [[ "${IS_STATIC}" != true ]]; then
    if [[ -n "${PROBE_BUDGET}" ]]; then
      CMD+=("++actor_rollout_ref.rollout.multi_turn.interaction_kwargs.probe_budget_override=${PROBE_BUDGET}")
    fi
    if [[ -n "${MAX_TURNS}" ]]; then
      CMD+=(
        "actor_rollout_ref.rollout.multi_turn.max_turns=${MAX_TURNS}"
        "++actor_rollout_ref.rollout.multi_turn.interaction_kwargs.max_turns_override=${MAX_TURNS}"
      )
    fi
  fi

  if [[ "${SANITY_OVERFIT}" == true ]]; then
    CMD+=(
      "trainer.total_training_steps=20"
      "trainer.save_freq=10"
      "trainer.test_freq=5"
      "trainer.experiment_name=${SANITY_EXP_NAME}"
      "data.train_files=[\"${OVERFIT_REL}\"]"
      "curriculum.enabled=false"
    )
  fi
else
  CONFIG_PATH="${REPO_ROOT}/configs/grpo_qwen25_3b_prime.toml"
  if [[ -x "${REPO_ROOT}/.venv/bin/prime-rl" ]]; then
    PRIME_BIN="${REPO_ROOT}/.venv/bin/prime-rl"
  elif command -v prime-rl >/dev/null 2>&1; then
    PRIME_BIN="$(command -v prime-rl)"
  else
    PRIME_BIN="prime-rl"
  fi

  CMD=(
    "${PRIME_BIN}"
    --config "${CONFIG_PATH}"
  )

  if [[ -n "${PROBE_BUDGET}" ]]; then
    CMD+=(--env.kwargs.probe-budget-override "${PROBE_BUDGET}")
  fi
  if [[ -n "${MAX_TURNS}" ]]; then
    CMD+=(
      --env.kwargs.max-turns-override "${MAX_TURNS}"
      --env.max-turns "${MAX_TURNS}"
      --rollout.max-turns "${MAX_TURNS}"
    )
  fi

  if [[ "${SANITY_OVERFIT}" == true ]]; then
    CMD+=(
      --trainer.total-steps 20
      --trainer.eval-interval 5
      --trainer.save-interval 10
      --logging.experiment-name grpo_qwen25_3b_sanity_overfit64
      --data.train-files "${OVERFIT_REL}"
      --curriculum.sanity-overfit true
    )
  elif [[ "${IS_STATIC}" == true ]]; then
    CMD+=(--logging.experiment-name grpo_qwen25_3b_prime_static_b0)
  fi
fi

if [[ ! -f "${CONFIG_PATH}" ]]; then
  echo "Error: Missing config file: ${CONFIG_PATH}" >&2
  exit 1
fi

if [[ "${DRY_RUN}" == true ]]; then
  echo "[dry-run] backend=${BACKEND} sanity_overfit=${SANITY_OVERFIT} probe_budget=${PROBE_BUDGET:-default} max_turns=${MAX_TURNS:-default} skip_loss_mask_check=${SKIP_LOSS_MASK_CHECK}"
  echo "[dry-run] config=${CONFIG_PATH}"
  if [[ "${SKIP_LOSS_MASK_CHECK}" != true ]]; then
    echo "[dry-run] preflight: ${PYTHON_BIN} ${REPO_ROOT}/scripts/verify_loss_mask.py"
  fi
  echo "[dry-run] command:"
  printf '  %q' "${CMD[@]}"
  printf '\n'
  exit 0
fi

check_gpu

if [[ "${BACKEND}" == "verl" ]]; then
  if ! "${PYTHON_BIN}" -c "import verl" >/dev/null 2>&1; then
    echo "Error: 'verl' is not installed in ${PYTHON_BIN}." >&2
    exit 1
  fi
else
  if ! command -v "${PRIME_BIN}" >/dev/null 2>&1 && [[ ! -x "${PRIME_BIN}" ]]; then
    echo "Error: 'prime-rl' executable not found." >&2
    exit 1
  fi
fi

if [[ "${SKIP_LOSS_MASK_CHECK}" != true ]]; then
  echo "[train_grpo] Running pre-training loss-mask verification gate..."
  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/verify_loss_mask.py"
fi

echo "[train_grpo] Launching backend=${BACKEND} (sanity_overfit=${SANITY_OVERFIT}, static_only=${IS_STATIC})..."
exec "${CMD[@]}"
