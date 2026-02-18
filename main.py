import io
import logging
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from model_loader import ModelLoader

logger = logging.getLogger("uvicorn.error")

pipe = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipe
    logger.info("Loading SDXL Turbo pipeline …")
    loader = ModelLoader()
    pipe = loader.load()

    logger.info("Warm-up inference (compiling kernels) …")
    pipe(prompt="warmup", num_inference_steps=1, guidance_scale=0.0)
    logger.info("Pipeline ready.")

    yield

    del pipe
    torch.cuda.empty_cache()


app = FastAPI(
    title="SDXL Turbo API",
    description="Text-to-image generation with an optimized SDXL Turbo pipeline.",
    version="1.0.0",
    lifespan=lifespan,
)


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="Text prompt for image generation.")
    num_inference_steps: int = Field(1, ge=1, le=4, description="Number of denoising steps (1-4).")
    guidance_scale: float = Field(0.0, ge=0.0, le=2.0, description="Classifier-free guidance scale.")
    width: int = Field(512, ge=256, le=1024, description="Image width in pixels.")
    height: int = Field(512, ge=256, le=1024, description="Image height in pixels.")


@app.post(
    "/generate",
    response_class=StreamingResponse,
    responses={200: {"content": {"image/png": {}}}},
)
async def generate(req: GenerateRequest):
    if pipe is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet.")

    image = pipe(
        prompt=req.prompt,
        num_inference_steps=req.num_inference_steps,
        guidance_scale=req.guidance_scale,
        width=req.width,
        height=req.height,
    ).images[0]

    buf = io.BytesIO()
    image.save(buf, format="PNG")
    buf.seek(0)

    return StreamingResponse(buf, media_type="image/png")


@app.get("/health")
async def health():
    return {
        "status": "ok" if pipe is not None else "loading",
        "model": ModelLoader.DEFAULT_MODEL_ID,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000)
