# Optimised Diffusion Inference

Fast text-to-image generation using [SDXL Turbo](https://huggingface.co/stabilityai/sdxl-turbo) with PyTorch inference optimizations.

## Optimizations

| Optimization | What it does |
|---|---|
| **QKV Fusion** | Merges Q, K, V projection matrices into a single matmul |
| **Channels Last** | NHWC memory layout for faster GPU convolutions |
| **torch.compile (max-autotune)** | JIT-compiles UNet & VAE with CUDA graphs and autotuned kernels |
| **Inductor flags** | 1x1 conv as matmul, coordinate descent kernel tuning |
| **Inductor cache** | Persists compiled kernels to disk for faster restarts |

## Requirements

- Python 3.10+
- CUDA-capable GPU
- PyTorch 2.0+

```bash
pip install torch diffusers transformers accelerate sentencepiece fastapi uvicorn
```

## Usage

### API server

```bash
python main.py
```

The server starts on `http://localhost:8000`. Interactive docs at `/docs`.

```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "A cat astronaut floating in space"}' \
  --output output.png
```

### CLI

```bash
python app.py
```

Generates a single image and saves it as `output.png`.

## Project Structure

```
model_loader.py  — ModelLoader class: loads SDXL Turbo + applies all optimizations
main.py          — FastAPI server with /generate and /health endpoints
app.py           — Standalone CLI for quick local generation
```

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/generate` | Generate an image (returns PNG) |
| `GET` | `/health` | Readiness check |

### POST /generate

```json
{
  "prompt": "A cinematic shot of a raccoon",
  "num_inference_steps": 1,
  "guidance_scale": 0.0,
  "width": 512,
  "height": 512
}
```

All fields except `prompt` are optional and default to SDXL Turbo's recommended settings.
