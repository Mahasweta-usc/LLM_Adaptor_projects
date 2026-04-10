# Running Local LLM Inference & Training on SLURM

## Table of Contents
1. [SLURM Node Architecture](#1-slurm-node-architecture)
2. [Privacy & Local Inference/Training](#2-privacy--local-inferencetraining)
3. [Downloading Models from HuggingFace](#3-downloading-models-from-huggingface)
4. [Multi-Node Training with SLURM](#4-multi-node-training-with-slurm)
5. [Jupyter Lab on a SLURM Node (Windows)](#5-jupyter-lab-on-a-slurm-node-windows)
6. [End-to-End Workflow Summary](#6-end-to-end-workflow-summary)

---

## 1. Interactive Sessions

For debugging or testing on a compute node directly:

```bash
srun --pty --ntasks=1 --cpus-per-task=4 --mem=8G bash
```

This gives you a shell on a compute node, routed through SLURM so resources are properly tracked.

---

## 2. Privacy & Local Inference/Training

Running everything on-cluster means your data never leaves your institution, as long as you:

- Download model weights directly to your cluster (no API calls to external providers).
- Run inference and training entirely via local frameworks (HuggingFace Transformers, vLLM, DeepSpeed, etc.).
- Keep data on the cluster filesystem.

Model weights are just files — once downloaded, they're fully self-contained and air-gapped from external services.

---

## 3. Downloading Models from HuggingFace

### Pick a Permanent Model Directory

Use a shared project or scratch directory, not your home dir — weights can be 10s–100s of GB:

```bash
mkdir -p /scratch/your_project/models
```

### Method A: HuggingFace CLI (Recommended)

```bash
pip install huggingface_hub

huggingface-cli download meta-llama/Llama-3.1-8B \
    --local-dir /scratch/your_project/models/llama-3.1-8b
```

### Method B: Python Snapshot Download

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="meta-llama/Llama-3.1-8B",
    local_dir="/scratch/your_project/models/llama-3.1-8b"
)
```

### Method C: Redirect the HF Cache Globally

Point the HuggingFace cache to your scratch directory so all downloads go there automatically:

```bash
export HF_HOME=/scratch/your_project/hf_cache
# Add to ~/.bashrc to persist across sessions
```

### Gated Models (Llama, Gemma, Mistral, etc.)

Some models require accepting a license on HuggingFace first:

1. Accept the license at [huggingface.co](https://huggingface.co) in your browser.
2. Generate an access token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).
3. Authenticate on the cluster:

```bash
huggingface-cli login       # paste your token interactively
# or set as an environment variable:
export HF_TOKEN=hf_xxxxxxxxxxxx
```

> **Tip:** Do downloads from the login node (or a dedicated transfer node if your cluster has one). Don't waste compute allocation on a file transfer.

---

## 4. Multi-Node Training with SLURM

### Key Concepts

| SLURM Flag | Purpose |
|---|---|
| `--nodes` / `-N` | Number of nodes to allocate |
| `--ntasks-per-node` | Processes per node (usually = GPUs per node) |
| `--gres=gpu:N` | Number of GPUs to request per node |
| `srun` / `torchrun` | Launch distributed processes across nodes |

SLURM automatically sets environment variables like `SLURM_NODELIST`, `SLURM_PROCID`, and `SLURM_NTASKS` that PyTorch uses to coordinate distributed training.

---

### Example: Multi-Node Training Job Script

```bash
#!/bin/bash
#SBATCH --job-name=llm_train
#SBATCH --nodes=4                  # 4 nodes
#SBATCH --ntasks-per-node=8        # 8 GPUs per node = 32 GPUs total
#SBATCH --gres=gpu:8               # request 8 GPUs per node
#SBATCH --cpus-per-task=8
#SBATCH --mem=256G
#SBATCH --time=24:00:00
#SBATCH --partition=gpu

# Load modules
module load cuda/12.1 python/3.11

# Activate your environment
source /scratch/your_project/venv/bin/activate

# Set HuggingFace paths
export HF_HOME=/scratch/your_project/hf_cache
export TRANSFORMERS_CACHE=/scratch/your_project/models

# --- Distributed training setup ---
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=29500
export WORLD_SIZE=$SLURM_NTASKS   # total processes = nodes × ntasks-per-node

# Launch with srun + torchrun
srun torchrun \
    --nnodes=$SLURM_NNODES \
    --nproc_per_node=$SLURM_NTASKS_PER_NODE \
    --rdzv_id=$SLURM_JOB_ID \
    --rdzv_backend=c10d \
    --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
    train.py \
    --model_path /scratch/your_project/models/llama-3.1-8b \
    --data_path /scratch/your_project/data
```

---

### Framework Recommendations by Scale

| Scale | Recommended Tool | Notes |
|---|---|---|
| Single GPU | HF Trainer | Simplest setup |
| Multi-GPU, 1 node | HF Trainer + `torchrun` | Easy DDP |
| Multi-node, medium model | HF Trainer + DeepSpeed ZeRO-2/3 | Good balance of speed and memory |
| Very large model (70B+) | FSDP or DeepSpeed ZeRO-3 | Shards weights across GPUs |

---

### DeepSpeed Integration (Recommended for Large Models)

Create a `deepspeed_config.json`:

```json
{
  "zero_optimization": {
    "stage": 3,
    "offload_optimizer": { "device": "cpu" },
    "offload_param": { "device": "cpu" }
  },
  "bf16": { "enabled": true },
  "train_micro_batch_size_per_gpu": 2,
  "gradient_accumulation_steps": 8
}
```

Then in your sbatch script, replace the `srun torchrun ...` block with:

```bash
srun deepspeed train.py \
    --deepspeed deepspeed_config.json \
    --model_path /scratch/your_project/models/llama-3.1-8b
```

DeepSpeed ZeRO-3 shards optimizer states, gradients, and model parameters across all GPUs and nodes, making it possible to train models far larger than any single GPU's memory.

---

### Inference Only: vLLM

If you need fast multi-GPU inference without training, **vLLM** is the standard choice:

```bash
pip install vllm

python -m vllm.entrypoints.openai.api_server \
    --model /scratch/your_project/models/llama-3.1-8b \
    --tensor-parallel-size 4   # spread across 4 GPUs
```

This spins up an OpenAI-compatible REST API running entirely locally. Point your application code at `http://localhost:8000` instead of an external provider — same interface, fully private.

---

## 5. Jupyter Lab on a SLURM Node (Windows)

The trick is **SSH port forwarding** — Jupyter runs on the compute node, and you tunnel it through the login node to your Windows browser.

### Step 1: Create the SLURM Job Script

Save this as `jupyter.sh` in your project directory:

```bash
#!/bin/bash
#SBATCH --job-name=jupyter
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1           # remove if you don't need a GPU
#SBATCH --time=08:00:00
#SBATCH --partition=gpu

module load python/3.11        # adjust to your cluster's module names

source /scratch/your_project/venv/bin/activate

# Get the hostname of the compute node
NODE=$(hostname)
PORT=8888

echo "============================================"
echo "Compute node: $NODE"
echo "Port:         $PORT"
echo "============================================"

# Start Jupyter — no browser, no token redirect, bound to all interfaces
jupyter lab \
    --no-browser \
    --port=$PORT \
    --ip=0.0.0.0 \
    --NotebookApp.token='' \
    --NotebookApp.password=''
```

Submit it:

```bash
sbatch jupyter.sh
```

### Step 2: Find Your Compute Node

Once the job is running, check the output log:

```bash
cat slurm-<jobid>.out
# Look for: "Compute node: gpu-node-07"
```

Or directly:

```bash
squeue -u $USER   # shows the node name in the NODELIST column
```

Note down the **node name** (e.g., `gpu-node-07`) and **port** (`8888`).

### Step 3: Set Up SSH Tunnel on Windows

You need to forward:
```
your browser (localhost:8888) → login node → compute node:8888
```

**Option A: Windows Terminal / PowerShell (OpenSSH, built into Windows 10/11)**

```powershell
ssh -N -L 8888:gpu-node-07:8888 your_username@hpc-login.your-institution.edu
```

- `-N` — don't execute a remote command, just tunnel
- `-L 8888:gpu-node-07:8888` — forward local port 8888 through the login node to the compute node
- Leave this terminal open for as long as you need Jupyter

**Option B: MobaXterm (popular on Windows for HPC)**

1. Go to **Tunneling** → **New SSH Tunnel**
2. Fill in:
   - **Forwarded port**: `8888`
   - **SSH server**: `hpc-login.your-institution.edu`
   - **SSH login**: `your_username`
   - **Remote server**: `gpu-node-07`
   - **Remote port**: `8888`
3. Click Start

**Option C: PuTTY**

1. Go to **Connection → SSH → Tunnels**
2. Source port: `8888`
3. Destination: `gpu-node-07:8888`
4. Click **Add**, then connect as normal

### Step 4: Open in Browser

With the tunnel running, navigate to:

```
http://localhost:8888
```

Jupyter Lab will load directly in your browser.

### Avoiding Port Conflicts

If port `8888` is already taken by another job or user, derive a unique port from your job ID:

```bash
# In your job script, replace the PORT line with:
PORT=$(( 8888 + SLURM_JOB_ID % 1000 ))
echo "Port: $PORT"   # check the log for the actual port used
```

Then use that port in your SSH tunnel command.

### Jupyter Quick Reference

```
[Windows browser]       [Login Node]            [Compute Node]
localhost:8888  <──SSH tunnel──>  hpc-login  <──internal──>  gpu-node-07:8888
                                                                    │
                                                              Jupyter Lab running
```

| Action | Command |
|---|---|
| Submit job | `sbatch jupyter.sh` |
| Find node | `squeue -u $USER` |
| Open tunnel | `ssh -N -L 8888:<node>:8888 user@login` |
| Open browser | `http://localhost:8888` |
| Cancel job | `scancel <jobid>` |

---

## 6. End-to-End Workflow Summary

```
Step 1 — Download (login node)
    huggingface-cli download → /scratch/models/

Step 2 — Submit job (login node)
    sbatch train_job.sh

Step 3 — SLURM allocates resources
    Assigns N nodes, sets SLURM_* environment variables

Step 4 — Distributed launch (compute nodes)
    srun torchrun → 1 process per GPU across all nodes

Step 5 — Training
    All processes read model weights + data from shared filesystem
    Checkpoints written back to /scratch/

Step 6 — Done
    Job completes, SLURM releases resources
    Outputs available on the shared filesystem from login node
```

The shared filesystem is what makes this seamless — every compute node reads the same model weights and data without any manual copying between machines.



# Jupyter Lab via SSH Tunnel: Windows → Remote GPU Instance

## Overview

```
Windows browser → localhost:8888
        │
    SSH tunnel
        │
Remote GPU instance → localhost:8888 → Jupyter
```

Your local port `8888` maps directly to port `8888` on the remote machine.
No traffic is exposed publicly — Jupyter only listens on `127.0.0.1` on the remote side.

---

## Step 1: Start Jupyter on the Remote Instance

SSH into your GPU machine and run:

```bash
pip install jupyterlab

jupyter lab --no-browser --port=8888 --ip=127.0.0.1
```

Jupyter will print a URL with a token:
```
http://127.0.0.1:8888/lab?token=abc123...
```

Copy that token — you'll need it the first time you open the browser.

---

## Step 2: Open the SSH Tunnel on Windows

In PowerShell or Windows Terminal:

```powershell
ssh -N -L 8888:localhost:8888 your_username@your.gpu.server.ip
```

- `-N` — tunnel only, no shell
- `-L 8888:localhost:8888` — forward local port 8888 to port 8888 on the remote machine

Leave this window open for as long as you need Jupyter.

---

## Step 3: Open in Browser

```
http://localhost:8888
```

Paste the token when prompted. Your browser will remember it after the first time.

---

## Convenience Tips

### Save the connection in your SSH config

On Windows, edit (or create) `C:\Users\you\.ssh\config`:

```
Host gpu-server
    HostName your.gpu.server.ip
    User your_username
    LocalForward 8888 localhost:8888
    IdentityFile C:\Users\you\.ssh\your_key.pem   # if using key-based auth
```

Then the tunnel becomes just:

```powershell
ssh -N gpu-server
```

### Combine the tunnel with an interactive shell

Drop `-N` to get a shell and the tunnel in a single terminal window:

```powershell
ssh -L 8888:localhost:8888 your_username@your.gpu.server.ip
```

### If port 8888 is already in use locally

Use any free port on your Windows machine:

```powershell
ssh -N -L 8889:localhost:8888 your_username@your.gpu.server.ip
# Then open: http://localhost:8889
```

---

## Quick Reference

| Step | Command |
|---|---|
| Start Jupyter (remote) | `jupyter lab --no-browser --port=8888 --ip=127.0.0.1` |
| Open tunnel (Windows) | `ssh -N -L 8888:localhost:8888 user@remote.ip` |
| Open in browser | `http://localhost:8888` |
| Stop tunnel | `Ctrl+C` in the PowerShell window |