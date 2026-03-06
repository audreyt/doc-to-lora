"""Example: Doc-to-LoRA inference on Apple Silicon via MLX.

Step 1 — convert weights (on any machine with torch + transformers + safetensors):
    python -m mlx_d2l.convert \
        trained_d2l/gemma_demo/checkpoint-80000/pytorch_model.bin \
        mlx_d2l_weights/

    This reads the PyTorch checkpoint, remaps keys, and writes:
      mlx_d2l_weights/config.json           (model config)
      mlx_d2l_weights/hypernet.safetensors   (140 tensors, ~1.3 GB)

Step 2 — run inference (on Mac with mlx + mlx-lm + safetensors):
    python internalize_mlx.py
"""

from mlx_d2l import D2LModel

# Load converted model
model = D2LModel.from_converted("mlx_d2l_weights/")

# Internalize a document
doc = open("data/audrey_tang_grokipedia.txt", "r").read()
model.internalize(doc)

# Ask questions (apply chat template for Gemma-style generation)
questions = [
    "Who is Audrey Tang?",
    "What role did Audrey Tang play in Taiwan's COVID-19 response?",
    "What is Audrey Tang's political philosophy?",
    "What programming languages did Audrey Tang contribute to?",
]

for q in questions:
    prompt = model.tokenizer.apply_chat_template(
        [{"role": "user", "content": q}],
        tokenize=False,
        add_generation_prompt=True,
    )
    answer = model.generate(prompt, max_tokens=512)
    print(f"\n{'=' * 60}")
    print(f"Q: {q}")
    print(f"A: {answer}")

# Remove internalized info
model.reset()
