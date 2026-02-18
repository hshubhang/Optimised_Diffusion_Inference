from model_loader import ModelLoader


def generate(pipe, prompt: str, **kwargs):
    """Run a single text-to-image generation with SDXL Turbo defaults."""
    defaults = dict(
        num_inference_steps=1,
        guidance_scale=0.0,
        width=512,
        height=512,
    )
    defaults.update(kwargs)
    return pipe(prompt=prompt, **defaults).images[0]


if __name__ == "__main__":
    loader = ModelLoader()
    pipe = loader.load()

    # Warm-up – first call triggers torch.compile, subsequent calls are fast
    generate(pipe, prompt="warmup")

    prompt = "A cinematic shot of a baby raccoon wearing an intricate italian priest robe."
    image = generate(pipe, prompt=prompt)
    image.save("output.png")
    print(f"Saved output.png ({image.size[0]}x{image.size[1]})")
