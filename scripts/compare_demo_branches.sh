#!/usr/bin/env bash
set -euo pipefail

# Compare MAC --demo performance across two branches using isolated worktrees.
# Usage:
#   ./scripts/compare_demo_branches.sh [branch_a] [branch_b]
#
# Defaults:
#   branch_a=cut_feature_matching
#   branch_b=cut_feature_matching_slam

BRANCH_A="${1:-cut_feature_matching}"
BRANCH_B="${2:-cut_feature_matching_slam}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
TMP_ROOT="${REPO_ROOT}/.demo_branch_compare"
DEMO_SRC_FALLBACK="${REPO_ROOT}/Release/demo/src.pcd"
DEMO_DES_FALLBACK="${REPO_ROOT}/Release/demo/des.pcd"

if ! command -v git >/dev/null 2>&1; then
  echo "git not found in PATH"
  exit 1
fi
if ! command -v cmake >/dev/null 2>&1; then
  echo "cmake not found in PATH"
  exit 1
fi

if [[ -f /opt/ros/noetic/setup.bash ]]; then
  # Best-effort ROS environment setup for catkin-based CMake projects.
  # shellcheck source=/dev/null
  set +u
  source /opt/ros/noetic/setup.bash
  set -u
fi

mkdir -p "${TMP_ROOT}"

cleanup() {
  set +e
  for b in "${BRANCH_A}" "${BRANCH_B}"; do
    wt="${TMP_ROOT}/${b}"
    if [[ -d "${wt}" ]]; then
      git -C "${REPO_ROOT}" worktree remove --force "${wt}" >/dev/null 2>&1
    fi
  done
}
trap cleanup EXIT

prepare_worktree() {
  local branch="$1"
  local wt="${TMP_ROOT}/${branch}"

  if [[ -d "${wt}" ]]; then
    git -C "${REPO_ROOT}" worktree remove --force "${wt}" >/dev/null 2>&1 || true
  fi
  git -C "${REPO_ROOT}" worktree add --force "${wt}" "${branch}" >/dev/null
  echo "${wt}"
}

run_demo_for_branch() {
  local branch="$1"
  local wt="$2"
  local build_dir="${wt}/build_demo_compare"
  local log_file="${TMP_ROOT}/${branch}.demo.log"
  local demo_dir="${wt}/demo"
  local mac_bin="${build_dir}/MAC"

  cmake -S "${wt}" -B "${build_dir}" -DCMAKE_BUILD_TYPE=Release >/dev/null
  cmake --build "${build_dir}" --target MAC -j"$(nproc)" >/dev/null
  if [[ ! -x "${mac_bin}" ]]; then
    mac_bin="$(python3 - "${build_dir}" <<'PY'
import os
import sys

root = sys.argv[1]
for dirpath, _, filenames in os.walk(root):
    if "MAC" in filenames:
        p = os.path.join(dirpath, "MAC")
        if os.access(p, os.X_OK):
            print(p)
            break
PY
)"
  fi
  if [[ -z "${mac_bin}" || ! -x "${mac_bin}" ]]; then
    echo "MAC binary not found for branch ${branch}" >"${log_file}"
    return 0
  fi

  mkdir -p "${demo_dir}"
  if [[ ! -f "${demo_dir}/src.pcd" || ! -f "${demo_dir}/des.pcd" ]]; then
    if [[ -f "${DEMO_SRC_FALLBACK}" && -f "${DEMO_DES_FALLBACK}" ]]; then
      cp "${DEMO_SRC_FALLBACK}" "${demo_dir}/src.pcd"
      cp "${DEMO_DES_FALLBACK}" "${demo_dir}/des.pcd"
    fi
  fi

  (
    cd "${wt}"
    "${mac_bin}" --demo
  ) >"${log_file}" 2>&1
  echo "${log_file}"
}

extract_metrics() {
  local log_file="$1"
  python3 - "$log_file" <<'PY'
import re
import sys

path = sys.argv[1]
text = open(path, "r", encoding="utf-8", errors="ignore").read()

def first(pattern, default="NA"):
    m = re.search(pattern, text, re.MULTILINE)
    if not m:
        return default
    if len(m.groups()) == 1:
        return m.group(1)
    return " ".join(g if g is not None else "NA" for g in m.groups())

metrics = {
    "downsample_mul_value": first(r"downsample:\s*([0-9eE+\-.]+)"),
    "demo_downsample_points": first(r"demo downsampled points:\s*new_src_cloud=([0-9]+)\s+new_des_cloud=([0-9]+)", default="NA NA"),
    "correspondence_size": first(r"correspondence size:\s*([0-9]+)"),
    "graph_construction_s": first(r"graph construction:\s*([0-9eE+\-.]+)"),
    "graph_stats": first(r"graph stats:\s*nodes=([0-9]+)\s+edges=([0-9]+)\s+avg_degree=([0-9eE+\-.]+)\s+max_degree=([0-9]+)", default="NA NA NA NA"),
    "coefficient_s": first(r"coefficient computation:\s*([0-9eE+\-.]+)"),
    "clique_s": first(r"clique computation:\s*([0-9eE+\-.]+)"),
    "registration_total_s": first(r"registration total:\s*([0-9eE+\-.]+)"),
}

for k, v in metrics.items():
    print(f"{k}={v}")
PY
}

echo "Preparing worktrees..."
WT_A="$(prepare_worktree "${BRANCH_A}")"
WT_B="$(prepare_worktree "${BRANCH_B}")"

echo "Running demo on ${BRANCH_A}..."
LOG_A="$(run_demo_for_branch "${BRANCH_A}" "${WT_A}")"
echo "Running demo on ${BRANCH_B}..."
LOG_B="$(run_demo_for_branch "${BRANCH_B}" "${WT_B}")"

echo
echo "===== Branch Demo Comparison ====="
echo "A: ${BRANCH_A}"
echo "B: ${BRANCH_B}"
echo

echo "[${BRANCH_A}]"
extract_metrics "${LOG_A}"
echo
echo "[${BRANCH_B}]"
extract_metrics "${LOG_B}"
echo
echo "Raw logs:"
echo "  ${BRANCH_A}: ${LOG_A}"
echo "  ${BRANCH_B}: ${LOG_B}"
