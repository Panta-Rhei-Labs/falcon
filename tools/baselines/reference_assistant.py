"""Reference proposals from the pinned Transformers Gemma 4 assistant on train prefixes."""

import json
import sys
from pathlib import Path

import torch
from reference import reference
from transformers import Gemma4AssistantForCausalLM


@torch.inference_mode()
def main() -> None:
    cases = json.loads(Path(sys.argv[1]).read_text())
    target = reference()
    assistant = (
        Gemma4AssistantForCausalLM.from_pretrained(
            "data/assistant",
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="eager",
        )
        .cuda()
        .eval()
    )
    records = []
    for ids in cases:
        t = torch.tensor([ids])
        out = target(
            inputs_embeds=target.embed_tokens(t.cuda()),
            per_layer_inputs=target.get_per_layer_inputs(t, None).cuda(),
            use_cache=False,
            return_shared_kv_states=True,
        )
        state = out.last_hidden_state[:, -1:]
        logits = torch.nn.functional.linear(state[0, -1], target.embed_tokens.weight)
        token = ((logits / 30).tanh() * 30).argmax().view(1, 1)
        first = token.item()
        proposed = []
        position = torch.tensor([[len(ids)]], device="cuda")
        for _ in range(6):
            y = assistant(
                inputs_embeds=torch.cat((target.embed_tokens(token), state), dim=-1),
                position_ids=position,
                shared_kv_states=out.shared_kv_states,
                use_cache=False,
            )
            token = y.logits.argmax(dim=-1)
            proposed.append(token.item())
            state = y.last_hidden_state
        records.append({"length": len(ids), "first": first, "draft": proposed})
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
