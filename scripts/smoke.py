"""Real-GPU smoke test and cached-versus-full-prefix greedy decode check."""
import json
import torch
from server.main import Decode, Engine, GenerateRequest

engine = Engine()
req = GenerateRequest(prompt="Explain what a radio antenna does in two sentences.", max_tokens=64)
inputs = engine.encode(req.prompt)
# Warm up CUDA before timing.
warm = Decode(engine, GenerateRequest(prompt="Hello", max_tokens=4), engine.encode("Hello"))
while not warm.finished:
    warm.step()
warm.close()
decoder = Decode(engine, req, inputs)
while not decoder.finished:
    decoder.step()
result = decoder.result()
print(json.dumps(result, indent=2), flush=True)
decoder.close()
# An independent full-prefix forward verifies cache positions and attention masks.
check = Decode(engine, GenerateRequest(prompt="Count from one to five.", max_tokens=8), engine.encode("Count from one to five."))
full = check.inputs.clone()
with torch.inference_mode():
    for _ in range(8):
        expected = engine.model(input_ids=full, use_cache=False).logits[:, -1, :].argmax(-1).item()
        actual = check.step()["token_id"]
        assert actual == expected, (actual, expected)
        full = torch.cat((full, full.new_tensor([[actual]])), dim=1)
        if check.finished:
            break
check.close()
print("PASS: cached decode agrees with full-prefix greedy decode", flush=True)
