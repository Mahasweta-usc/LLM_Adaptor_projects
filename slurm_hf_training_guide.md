# Running Local LLM Inference & Training on SLURM

## Table of Contents
1. [SLURM Node Architecture](#1-slurm-node-architecture)
2. [Privacy & Local Inference/Training](#2-privacy--local-inferencetraining)
3. [Downloading Models from HuggingFace](#3-downloading-models-from-huggingface)
4. [Multi-Node Training with SLURM](#4-multi-node-training-with-slurm)
5. [End-to-End Workflow Summary](#5-end-to-end-workflow-summary)

---

## 1. SLURM Node Architecture

### The Two Types of Nodes

**Login / Head Node** (where your user directory lives)
- The node you SSH into directly.
- A shared gateway — everyone on the cluster lands here.
- Has access to the shared filesystem (your home/user directory).
- **Not** meant for running real computations.

**Compute Nodes** (where jobs actually run)
- The worker machines with real CPU cores, RAM, and GPUs.
- Also mounted to the same shared filesystem — your files are visible there too.
- SLURM schedules and dispatches work to these nodes.

### Why You Can't Just Run Jobs on the Login Node

1. **Resource fairness** — The login node is shared by all users simultaneously. Running a heavy job there degrades everyone's experience.
2. **No resource allocation** — The login node isn't tracked by SLURM, so you can't request specific CPUs, memory, time limits, or GPUs.
3. **No job management** — Without SLURM, you lose queuing, dependency chaining, accounting, and automatic requeue on failure.

### The Key Insight: Your Files Are Everywhere

Your user directory lives on a **shared parallel filesystem** (Lustre, GPFS, NFS, etc.). Both the login node and all compute nodes mount this same filesystem. When SLURM dispatches your job to a compute node, it can see all your scripts, data, and output files seamlessly — no manual copying needed.

```
You (SSH) → Login Node → [edit files, write scripts, submit jobs]
                ↓  sbatch / srun
           SLURM Scheduler
                ↓
           Compute Node → [reads your files, runs job, writes output back]
```

### Interactive Sessions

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

## 5. End-to-End Workflow Summary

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
