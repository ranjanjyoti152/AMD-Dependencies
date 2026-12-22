#!/usr/bin/env bash
# Install and verify an AMD ROCm + Docker machine-learning environment.
# Usage:
#   ./amd-ml.sh install   # install/update system and Python dependencies
#   ./amd-ml.sh verify    # verify host and Docker GPU execution
#   ./amd-ml.sh run ...   # run a command in the GPU-enabled PyTorch container
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$SCRIPT_DIR/.venv"
ROCM_REPO="https://repo.radeon.com/rocm/apt/latest/"
ROCM_CODENAME="noble"
PYTORCH_INDEX="${PYTORCH_INDEX:-https://download.pytorch.org/whl/rocm7.2}"
TORCH_VERSION="${TORCH_VERSION:-2.14.1+rocm7.2}"
DOCKER_IMAGE="${DOCKER_IMAGE:-rocm/pytorch:latest}"
TMP_DIR=""

cleanup() {
    if [[ -n "$TMP_DIR" ]]; then
        rm -rf -- "$TMP_DIR"
    fi
}
trap cleanup EXIT

usage() {
    printf 'Usage: %s {install|verify|run} [container-command ...]\n' "$0"
}

# Only the install mode needs root privileges. Keeping this initialization
# conditional lets verify/run work without sudo in automated shells.
SUDO=()
TARGET_USER="$(id -un)"
if [[ "${1:-install}" == "install" ]]; then
    if (( EUID == 0 )); then
        TARGET_USER="${SUDO_USER:-root}"
    else
        # -S also supports automated invocations that pipe a sudo password.
        sudo -S -v
        SUDO=(sudo -n)
    fi
fi

# Run a command with a group that the current login session may not have yet.
# After adding a user to render/docker, log out and back in, or use this helper.
run_with_group() {
    local group="$1"
    shift
    if (( EUID == 0 )) || id -nG | grep -qw -- "$group"; then
        "$@"
    else
        local command_line=""
        local arg quoted_arg
        for arg in "$@"; do
            # sg uses a POSIX shell; single-quote escaping also preserves
            # newlines and other characters that Bash %q would render as $'...'.
            quoted_arg=${arg//\'/\'\\\'\'}
            command_line+="'$quoted_arg' "
        done
        sg "$group" -c "$command_line"
    fi
}

install_system() {
    "${SUDO[@]}" apt-get update
    "${SUDO[@]}" apt-get install -y ca-certificates curl gnupg

    TMP_DIR="$(mktemp -d)"
    curl -fsSL https://repo.radeon.com/rocm/rocm.gpg.key -o "$TMP_DIR/rocm.gpg.key"
    "${SUDO[@]}" install -d -m 0755 /etc/apt/keyrings
    "${SUDO[@]}" gpg --dearmor --yes -o /etc/apt/keyrings/rocm.gpg "$TMP_DIR/rocm.gpg.key"
    "${SUDO[@]}" chmod 0644 /etc/apt/keyrings/rocm.gpg

    "${SUDO[@]}" tee /etc/apt/sources.list.d/rocm.list >/dev/null <<EOF
deb [arch=amd64 signed-by=/etc/apt/keyrings/rocm.gpg] $ROCM_REPO $ROCM_CODENAME main
EOF

    # AMD's versioned packages can sort below similarly named Ubuntu packages.
    # Prefer the complete AMD stack, including when a downgrade is required.
    "${SUDO[@]}" tee /etc/apt/preferences.d/rocm >/dev/null <<'EOF'
Package: *
Pin: release o=repo.radeon.com
Pin-Priority: 1001
EOF

    "${SUDO[@]}" apt-get update
    "${SUDO[@]}" apt-get install -y \
        rocm rocm-hip-sdk rocm-opencl-sdk \
        docker.io python3-pip python3-venv

    "${SUDO[@]}" usermod -aG docker,render,video "$TARGET_USER"

    if [[ ! -x "$VENV_DIR/bin/python" ]]; then
        python3 -I -m venv "$VENV_DIR"
    fi
    # The explicit local version prevents pip from selecting a CPU-only wheel
    # from PyPI when a newer CPU release exists.
    "$VENV_DIR/bin/python" -I -m pip install \
        --index-url "$PYTORCH_INDEX" --extra-index-url https://pypi.org/simple \
        "torch==$TORCH_VERSION" numpy safetensors

    run_with_group docker docker pull "$DOCKER_IMAGE"
}

verify_host() {
    printf '\n== Host ROCm ==\n'
    run_with_group render rocminfo | grep -E 'Agent [0-9]+|Name:|Marketing Name:|gfx[0-9]+'
    if [[ ! -x "$VENV_DIR/bin/python" ]]; then
        printf 'Python environment is missing. Run %s install first.\n' "$0" >&2
        return 1
    fi
    run_with_group render "$VENV_DIR/bin/python" -I -c 'import torch; assert torch.cuda.is_available(), "ROCm GPU is not available"; x = torch.tensor([1.0, 2.0], device="cuda"); assert (x * 2).cpu().tolist() == [2.0, 4.0]; print("PyTorch:", torch.__version__); print("GPU tensor device:", x.device); print("GPU computation: OK")'
}

verify_docker() {
    printf '\n== Docker GPU ==\n'
    local render_gid
    render_gid="$(getent group render | cut -d: -f3)"
    if [[ -z "$render_gid" ]]; then
        printf 'The render group does not exist.\n' >&2
        return 1
    fi
    run_with_group docker docker run --rm \
        --device=/dev/kfd --device=/dev/dri \
        --group-add="$render_gid" \
        "$DOCKER_IMAGE" python3 -c 'import torch; assert torch.cuda.is_available(), "ROCm GPU is not available in Docker"; x = torch.tensor([1.0, 2.0], device="cuda"); assert (x * 2).cpu().tolist() == [2.0, 4.0]; print("Container PyTorch:", torch.__version__); print("CUDA devices:", torch.cuda.device_count()); print("GPU tensor device:", x.device); print("Container GPU computation: OK")'
}

verify() {
    verify_host
    verify_docker
}

run_container() {
    if (($# == 0)); then
        verify_docker
        return
    fi
    local render_gid
    render_gid="$(getent group render | cut -d: -f3)"
    run_with_group docker docker run --rm \
        --device=/dev/kfd --device=/dev/dri \
        --group-add="$render_gid" \
        "$DOCKER_IMAGE" "$@"
}

case "${1:-install}" in
    install)
        install_system
        verify
        ;;
    verify)
        verify
        ;;
    run)
        shift
        run_container "$@"
        ;;
    -h|--help|help)
        usage
        ;;
    *)
        usage >&2
        exit 2
        ;;
esac
