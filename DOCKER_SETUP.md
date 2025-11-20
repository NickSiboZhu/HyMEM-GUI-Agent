## GPU Docker Setup (vLLM + GUI Agent)

This guide shows how to build the GPU image, start vLLM servers, and run the GUI agent inside Docker with a single GPU. It also covers persistence of caches so models don’t re-download every run.

### Prerequisites
- Docker Engine (rootless or rootful) and NVIDIA Container Toolkit installed
  - Verify:
    ```bash
    nvidia-smi
    docker --version
    docker run --rm --gpus all nvidia/cuda:11.8.0-base nvidia-smi
    ```
- A Hugging Face token for model downloads (set it in `docker.env`).

### Build the GPU Image
- Base image: `nvidia/cuda:11.8.0-cudnn8-devel-ubuntu22.04`
- PyTorch: `torch==2.7.1` (cu118)
- flash_attn: built from source with `nvcc` (NVIDIA CUDA toolkit) using Ninja
- Playwright browsers are installed during build for user `appuser`

Build:
```bash
cd /home/sibo/GUI-Agent-Learn-From-Error
docker build -f Dockerfile.gpu -t gui-agent:gpu .
```

Notes:
- The first build may take a long time (compiles `flash_attn`).
- You can rebuild any time after changing the Dockerfile or requirements.

### Environment File
Create `docker.env` at the repo root (do not commit secrets):
```bash
HUGGING_FACE_HUB_TOKEN=your_hf_token
# Optional quality-of-life flags:
HF_HUB_ENABLE_HF_TRANSFER=1
PYTHONWARNINGS=default
```

Tip: Add `docker.env` to `.gitignore` so it’s never committed.

### Start vLLM Servers (both on GPU 0)
Run both servers on the same GPU (140 GB VRAM is sufficient). Each uses `--tensor-parallel-size 1`.

```bash
# Qwen2.5-VL (OpenAI-compatible) on port 8000
docker run -d --name vllm-qwen-vl \
  --gpus '"device=0"' --network host \
  --env-file /home/sibo/GUI-Agent-Learn-From-Error/docker.env \
  -v $HOME/.cache/huggingface:/root/.cache/huggingface \
  vllm/vllm-openai:latest \
  --model Qwen/Qwen2.5-VL-7B-Instruct \
  --port 8000 \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.45

# UI-Ins-7B on port 8006
docker run -d --name vllm-ui-ins \
  --gpus '"device=0"' --network host \
  --env-file /home/sibo/GUI-Agent-Learn-From-Error/docker.env \
  -v $HOME/.cache/huggingface:/root/.cache/huggingface \
  vllm/vllm-openai:latest \
  --model Tongyi-MiA/UI-Ins-7B \
  --port 8006 \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.45
```

Wait for readiness (first start downloads model weights and loads into VRAM):
```bash
for p in 8000 8006; do
  echo "Waiting for vLLM on $p..."
  until curl -sf http://localhost:$p/v1/models >/dev/null; do sleep 3; done
  echo "✓ Port $p ready"
done
```

Useful server ops:
```bash
docker ps --filter "name=vllm-"
docker logs --tail 100 vllm-qwen-vl
docker logs --tail 100 vllm-ui-ins
docker stop vllm-qwen-vl vllm-ui-ins
docker rm -f vllm-qwen-vl vllm-ui-ins
```

If a server exits on start:
- Ensure `HUGGING_FACE_HUB_TOKEN` is valid in `docker.env`.
- Lower `--gpu-memory-utilization`, e.g., `0.35`.
- Optionally set `--max-model-len 4096` to reduce KV cache size.

### Run the Agent (single-use container)
Results are written to a host directory so they persist. Code is mounted read-only.

```bash
docker run --rm -it \
  --gpus '"device=0"' --network host \
  --env-file /home/sibo/GUI-Agent-Learn-From-Error/docker.env \
  -v /home/sibo/GUI-Agent-Learn-From-Error:/app:ro \
  -v /home/sibo/GUI-Agent-Learn-From-Error/CoMEM-Agent-Inference/results:/app/CoMEM-Agent-Inference/results \
  -v $HOME/.cache/huggingface:/home/appuser/.cache/huggingface \
  gui-agent:gpu \
  bash -lc 'cd /app/CoMEM-Agent-Inference && ./run_agent.sh \
    --eval_type webvoyager \
    --domain Coursera \
    --model qwen2.5-vl \
    --grounding_mode auto \
    --grounding_model_name ui-ins-7b \
    --result_dir /app/CoMEM-Agent-Inference/results \
    --max_steps 15'
```

What the flags mean:
- `--rm -it`: remove container when it exits; interactive terminal
- `--gpus '"device=0"'`: pin to GPU 0
- `--network host`: share host network so agent can call `http://localhost:8000/8006`
- `-v REPO:/app:ro`: mount code read-only
- `-v results:/app/.../results`: write results/logs to the host
- `-v .cache/huggingface:...`: persist HF cache so CLIP and other models load faster next runs

### Data Layout for WebVoyager
- Code expects `CoMEM-Agent-Inference/benchmarks/webvoyager_evaluation/data/<DOMAIN>/*.json`.
- The repo includes a symlink so data can live under `CoMEM-Agent-Inference/data/benchmarks/webvoyager_evaluation/data` with domains as subfolders (e.g., `Coursera/`, `Amazon/`, `Google_Map/`).
- Ensure the JSON files are present under the symlinked path before running.

### Troubleshooting
- Docker daemon permission denied: ensure your user is in the `docker` group and re-login:
  ```bash
  id   # should list group 'docker'
  groups
  docker ps
  ```
- vLLM “connection refused”: server is still loading; wait for readiness with the curl loop above.
- Playwright “Executable doesn’t exist …”: already fixed by installing browsers as `appuser` at build time.
- Re-downloads every run: ensure you mounted the HF cache volumes (both agent and servers).

### For Teammates
- Clone the repo, ensure NVIDIA Docker is installed, create `docker.env`, then:
  ```bash
  docker build -f Dockerfile.gpu -t gui-agent:gpu .
  # start vLLM servers (commands above)
  # wait for readiness
  # run agent (command above)
  ```

### Quick Cheatsheet
```bash
# Build image
docker build -f Dockerfile.gpu -t gui-agent:gpu .

# Start servers (once per machine boot)
docker run -d --name vllm-qwen-vl --gpus '"device=0"' --network host \
  --env-file docker.env \
  -v $HOME/.cache/huggingface:/root/.cache/huggingface \
  vllm/vllm-openai:latest --model Qwen/Qwen2.5-VL-7B-Instruct --port 8000 --tensor-parallel-size 1 --gpu-memory-utilization 0.45
docker run -d --name vllm-ui-ins --gpus '"device=0"' --network host \
  --env-file docker.env \
  -v $HOME/.cache/huggingface:/root/.cache/huggingface \
  vllm/vllm-openai:latest --model Tongyi-MiA/UI-Ins-7B --port 8006 --tensor-parallel-size 1 --gpu-memory-utilization 0.45

# Wait for readiness
for p in 8000 8006; do until curl -sf http://localhost:$p/v1/models >/dev/null; do sleep 3; done; done

# Run agent
mkdir -p CoMEM-Agent-Inference/results
docker run --rm -it --gpus '"device=0"' --network host \
  --env-file docker.env \
  -v $(pwd):/app:ro \
  -v $(pwd)/CoMEM-Agent-Inference/results:/app/CoMEM-Agent-Inference/results \
  -v $HOME/.cache/huggingface:/home/appuser/.cache/huggingface \
  gui-agent:gpu \
  bash -lc 'cd /app/CoMEM-Agent-Inference && ./run_agent.sh --eval_type webvoyager --domain Coursera --model qwen2.5-vl --grounding_mode auto --grounding_model_name ui-ins-7b --result_dir /app/CoMEM-Agent-Inference/results --max_steps 15'
```


