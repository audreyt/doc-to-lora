import torch
import sys
sys.path.insert(0, "src")

from ctx_to_lora.model_loading import get_tokenizer
from ctx_to_lora.modeling.hypernet import ModulatedPretrainedModel

# model loading
checkpoint_path = "trained_d2l/gemma_demo/checkpoint-80000/pytorch_model.bin"
print("Loading checkpoint...")
state_dict = torch.load(checkpoint_path, weights_only=False)
print("Building model (no flash attention)...")
model = ModulatedPretrainedModel.from_state_dict(
    state_dict, train=False, use_sequence_packing=False, use_flash_attn=False
)
model.reset()
tokenizer = get_tokenizer(model.base_model.name_or_path)

# internalize Audrey Tang's Grokipedia page
doc = open("data/audrey_tang_grokipedia.txt", "r").read()
print(f"Internalizing document ({len(doc)} chars)...")
model.internalize(doc)
print("Internalization complete!")

# test with a few questions
questions = [
    "Who is Audrey Tang?",
    "What role did Audrey Tang play in Taiwan's COVID-19 response?",
    "What is Audrey Tang's political philosophy?",
    "What programming languages did Audrey Tang contribute to?",
]

for q in questions:
    chat = [{"role": "user", "content": q}]
    chat_ids = tokenizer.apply_chat_template(
        chat,
        add_special_tokens=False,
        return_attention_mask=False,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(model.device)

    outputs = model.generate(input_ids=chat_ids, max_new_tokens=512)
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"\n{'='*60}")
    print(f"Q: {q}")
    print(f"A: {answer}")
