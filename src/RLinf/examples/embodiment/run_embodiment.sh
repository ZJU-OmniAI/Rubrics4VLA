#! /bin/bash
# Modified for Rubrics4VLA; derived from RLinf. See UPSTREAM.md.

set -o pipefail
export EMBODIED_PATH="$( cd "$(dirname "${BASH_SOURCE[0]}" )" && pwd )"
export REPO_PATH="$(cd "$EMBODIED_PATH/../../../.." && pwd)"
export SRC_FILE="${EMBODIED_PATH}/train_embodied_agent.py"

export MUJOCO_GL="egl"
export PYOPENGL_PLATFORM="egl"
export ROBOTWIN_PATH=${ROBOTWIN_PATH:-"$REPO_PATH/src/RoboTwin"}
export PYTHONPATH="$REPO_PATH:$REPO_PATH/src/RLinf:$REPO_PATH/scripts:$REPO_PATH/src/libero:$ROBOTWIN_PATH:${PYTHONPATH:-}"

# Base path to the BEHAVIOR dataset, which is the BEHAVIOR-1k repo's dataset folder
# Only required when running the behavior experiment.
export OMNIGIBSON_DATA_PATH=$OMNIGIBSON_DATA_PATH
export OMNIGIBSON_DATASET_PATH=${OMNIGIBSON_DATASET_PATH:-$OMNIGIBSON_DATA_PATH/behavior-1k-assets/}
export OMNIGIBSON_KEY_PATH=${OMNIGIBSON_KEY_PATH:-$OMNIGIBSON_DATA_PATH/omnigibson.key}
export OMNIGIBSON_ASSET_PATH=${OMNIGIBSON_ASSET_PATH:-$OMNIGIBSON_DATA_PATH/omnigibson-robot-assets/}
export OMNIGIBSON_HEADLESS=${OMNIGIBSON_HEADLESS:-1}
# Base path to Isaac Sim, only required when running the behavior experiment.
export ISAAC_PATH=${ISAAC_PATH:-/path/to/isaac-sim}
export EXP_PATH=${EXP_PATH:-$ISAAC_PATH/apps}
export CARB_APP_PATH=${CARB_APP_PATH:-$ISAAC_PATH/kit}

if [ -z "$1" ]; then
    CONFIG_NAME="libero_goal_ppo_openpi_rubrics_evolving_full"
else
    CONFIG_NAME=$1
fi

# NOTE: Set the active robot platform (required for correct action dimension and normalization), supported platforms are LIBERO, ALOHA, BRIDGE, default is LIBERO
ROBOT_PLATFORM=${2:-${ROBOT_PLATFORM:-"LIBERO"}}
RESUME_SPEC=${3:-${RESUME_DIR:-""}}

export ROBOT_PLATFORM

# Libero variant: standard, pro, plus
export LIBERO_TYPE=${LIBERO_TYPE:-"standard"}
if [ "$LIBERO_TYPE" == "pro" ]; then
    export LIBERO_PERTURBATION="all"  # all,swap,object,lan
    echo "Evaluation Mode: LIBERO-PRO | Perturbation: $LIBERO_PERTURBATION"
elif [ "$LIBERO_TYPE" == "plus" ]; then
    export LIBERO_SUFFIX="all"
    echo "Evaluation Mode: LIBERO-PLUS | Suffix: $LIBERO_SUFFIX"
else
    echo "Evaluation Mode: Standard LIBERO"
fi

echo "Using ROBOT_PLATFORM=$ROBOT_PLATFORM"

echo "Using Python at $(which python)"
CONFIG_FILE="${EMBODIED_PATH}/config/${CONFIG_NAME}.yaml"

resolve_resume_dir() {
    local input_path="$1"
    local resolved_path=""

    if [ -z "${input_path}" ]; then
        return 1
    fi

    if [ -d "${input_path}/actor" ]; then
        resolved_path="${input_path}"
    elif [ -d "${input_path}" ]; then
        resolved_path=$(find "${input_path}" -type d -path '*/checkpoints/global_step_*' | sort -V | tail -n 1)
    fi

    if [ -z "${resolved_path}" ] || [ ! -d "${resolved_path}/actor" ]; then
        echo "Failed to resolve a valid resume checkpoint from: ${input_path}" >&2
        return 1
    fi

    echo "${resolved_path}"
}

extract_config_resume_dir() {
    local config_file="$1"

    if [ ! -f "${config_file}" ]; then
        return 1
    fi

    awk '
        /^runner:$/ { in_runner=1; next }
        in_runner && /^[^[:space:]]/ { in_runner=0 }
        in_runner && /^[[:space:]]+resume_dir:/ {
            sub(/^[[:space:]]+resume_dir:[[:space:]]*/, "", $0)
            sub(/[[:space:]]+#.*/, "", $0)
            gsub(/^[[:space:]]+|[[:space:]]+$/, "", $0)
            gsub(/^"/, "", $0)
            gsub(/"$/, "", $0)
            gsub(/^'\''/, "", $0)
            gsub(/'\''$/, "", $0)
            if ($0 != "" && $0 != "null") {
                print $0
            }
            exit
        }
    ' "${config_file}"
}

derive_log_dir_from_resume_dir() {
    local resume_dir="$1"
    dirname "$(dirname "$(dirname "${resume_dir}")")"
}

CMD=(
    python "${SRC_FILE}"
    --config-path "${EMBODIED_PATH}/config/"
    --config-name "${CONFIG_NAME}"
)

if [ -z "${RESUME_SPEC}" ]; then
    RESUME_SPEC=$(extract_config_resume_dir "${CONFIG_FILE}")
    if [ -n "${RESUME_SPEC}" ]; then
        echo "Auto-detected resume_dir from config: ${RESUME_SPEC}"
    fi
fi

if [ -n "${RESUME_SPEC}" ]; then
    RESUME_DIR=$(resolve_resume_dir "${RESUME_SPEC}") || exit 1
    LOG_DIR=$(derive_log_dir_from_resume_dir "${RESUME_DIR}")
    echo "Resume Mode: ${RESUME_DIR}"
    echo "Resume Log Dir: ${LOG_DIR}"
    CMD+=("runner.resume_dir=${RESUME_DIR}")
else
    LOG_DIR="${RUBRICS_RESULTS_DIR:-${REPO_PATH}/results}/$(date +'%Y%m%d-%H:%M:%S')-${CONFIG_NAME}"
fi

MEGA_LOG_FILE="${LOG_DIR}/run_embodiment.log"
mkdir -p "${LOG_DIR}"
CMD+=("runner.logger.log_path=${LOG_DIR}" "${@:4}")

printf '[%s] ' "$(date +'%Y-%m-%d %H:%M:%S')" >> "${MEGA_LOG_FILE}"
printf '%q ' "${CMD[@]}" >> "${MEGA_LOG_FILE}"
printf '\n' >> "${MEGA_LOG_FILE}"
"${CMD[@]}" 2>&1 | tee -a "${MEGA_LOG_FILE}"
