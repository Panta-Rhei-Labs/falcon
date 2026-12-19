"""Independent HF eager forward passes for the train prompt and cache boundary cases."""

import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import Gemma4TextConfig, Gemma4TextModel
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding


def reference() -> Gemma4TextModel:
    config = Gemma4TextConfig(
        **json.loads(Path("data/gemma/config.json").read_text())["text_config"]
    )
    config._attn_implementation = "eager"
    with torch.device("meta"):
        model = Gemma4TextModel(config)
    # Avoid allocating unused modalities and keep the lookup-only PLE table on CPU.
    with safe_open("data/gemma/model.safetensors", framework="pt") as weights:
        state = {}
        for name in model.state_dict():
            tensor = weights.get_tensor("model.language_model." + name)
            state[name] = (
                tensor if name == "embed_tokens_per_layer.weight" else tensor.cuda()
            )
        model.load_state_dict(state, strict=True, assign=True)
    model.rotary_emb = Gemma4TextRotaryEmbedding(config, device="cuda")
    for emb in [model.embed_tokens, model.embed_tokens_per_layer]:
        emb.embed_scale = torch.tensor(emb.scalar_embed_scale, device=emb.weight.device)
    if any(x.is_meta for x in model.buffers()):
        raise RuntimeError("A non-persistent buffer was not initialized")
    return model.eval()


@torch.inference_mode()
def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=False)
    model = reference()
    prompt = json.loads(Path("data/prompt.json").read_text())["ids"]
    cases = []
    for n in [len(prompt), 511, 512, 513, 514, 2048]:
        # Every length extends the same prefix so one incremental cache can serve all cases.
        ids = (prompt + prompt[21:-5] * 64)[:n]
        tokens = torch.tensor([ids])
        inputs = model.embed_tokens(tokens.cuda())
        ple = model.get_per_layer_inputs(tokens, None).cuda()
        hidden = model(
            inputs_embeds=inputs, per_layer_inputs=ple, use_cache=False
        ).last_hidden_state
        logits = torch.nn.functional.linear(hidden[0, -1], model.embed_tokens.weight)
        logits = ((logits / 30).tanh() * 30).float().cpu()
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite reference")
        logits.numpy().tofile(out / f"{n}.f32")
        cases.append(ids)
        print(n, logits.argmax().item(), logits.max().item(), flush=True)
    (out / "cases.json").write_text(json.dumps(cases))


if __name__ == "__main__":
    main()
