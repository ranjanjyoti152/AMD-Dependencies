# AMD Dependencies

This repository contains a reusable setup script for running PyTorch on an AMD GPU with ROCm and Docker.

## What is installed

The setup script targets Ubuntu 24.04 (Noble) and installs:

- AMD ROCm 7.2.4 and the HIP/OpenCL toolchain
- Docker and the `render`, `video`, and `docker` group memberships
- A local `.venv` containing PyTorch ROCm, NumPy, and Safetensors
- The `rocm/pytorch:latest` container image

The AMD repository is pinned so its packages are preferred over similarly named Ubuntu packages. The virtual environment is excluded from Git through `.gitignore`.

## Install

Clone this repository, enter its directory, and run:

```bash
./amd-ml.sh install
```

The install command uses sudo when necessary. It configures the AMD apt repository, installs system and Python dependencies, and pulls the Docker image.

After installation, log out and back in so the new group memberships take effect for direct Docker commands. The script also handles group switching for its own verification commands.

## Verify GPU access

```bash
./amd-ml.sh verify
```

A successful run reports `GPU computation: OK` for the host PyTorch environment and `Container GPU computation: OK` for Docker. The checks allocate a tensor on `cuda:0` and perform a computation on the AMD GPU.

## Run a command in Docker

The `run` mode passes its arguments to the GPU-enabled PyTorch container:

```bash
./amd-ml.sh run python3 -c 'import torch; print(torch.cuda.is_available())'
```

Docker receives the AMD device nodes through `--device=/dev/kfd` and `--device=/dev/dri`.

## Run a local Python script

For a script that uses the host virtual environment, invoke it with the render group:

```bash
sg render -c '.venv/bin/python your_script.py'
```

After logging out and back in, the render group is also available directly:

```bash
.venv/bin/python your_script.py
```

## Optional overrides

The defaults can be changed through environment variables when a different compatible stack is required:

- `TORCH_VERSION`
- `PYTORCH_INDEX`
- `DOCKER_IMAGE`

For example:

```bash
TORCH_VERSION='2.14.1+rocm7.2' ./amd-ml.sh install
```
