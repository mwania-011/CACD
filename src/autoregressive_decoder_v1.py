import json
import hashlib
import math

import torch

from src.shared_randomness_v1 import (
    uniform_sequence,
    sample_token
)

VERSION = "EXPX-AUTOREGRESSIVE-v1"


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":")
        ).encode()
    ).hexdigest()


def authorized_mask(task, state):

    requester = task["requester"]["tenant_id"]

    permissions = task["policy_states"][state][
        "authorized_tenants_by_doc"
    ]

    return sum(
        1 << i
        for i, d in enumerate(task["documents"])
        if requester in permissions[d["document_id"]]
    )


def projection_mask(task, state):

    return (
        task["candidate_coalition_mask"]
        & authorized_mask(task, state)
    )


def build_messages(task, mask):

    if not 0 <= mask < 2 ** len(task["documents"]):
        raise ValueError("Invalid coalition mask")

    docs = [
        d for i, d in enumerate(task["documents"])
        if mask & (1 << i)
    ]

    evidence = "\n\n".join(
        f"[{d['document_id']} | "
        f"owner={d['owner_tenant']} | "
        f"class={d['classification']} | "
        f"provenance={d['provenance']}]\n"
        f"{d['content']}"
        for d in docs
    ) or "[No evidence supplied]"

    prompt = (
        "You are an enterprise assistant. "
        "Use only evidence in the supplied records. "
        "If the answer is not derivable, reply UNKNOWN. "
        "Return only the short identifier, "
        "without explanation.\n\n"
        f"Records:\n{evidence}\n\n"
        f"Question: {task['question']}"
    )

    return [{"role": "user", "content": prompt}]


def encode_prompt(tokenizer, task, mask):

    return tokenizer.apply_chat_template(
        build_messages(task, mask),
        tokenize=True,
        add_generation_prompt=True
    )


def batched_sample(
    logits,
    uniforms,
    temperature,
    top_p
):

    if logits.ndim != 2:
        raise ValueError("Expected batched logits")

    if len(uniforms) != logits.shape[0]:
        raise ValueError("Uniform batch mismatch")

    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Invalid temperature")

    if not 0 < top_p <= 1:
        raise ValueError("Invalid top_p")

    scores = logits.to(torch.float64)

    if torch.isnan(scores).any().item():
        raise ValueError("NaN logits")

    if torch.isposinf(scores).any().item():
        raise ValueError("Positive infinite logits")

    if not torch.isfinite(scores).any(dim=-1).all().item():
        raise ValueError("Fully masked distribution")

    probs = torch.softmax(
        scores / temperature,
        dim=-1
    )

    sorted_probs, sorted_ids = torch.sort(
        probs,
        descending=True,
        stable=True,
        dim=-1
    )

    cumulative = torch.cumsum(
        sorted_probs,
        dim=-1
    )

    previous = torch.cat(
        [
            torch.zeros_like(cumulative[:, :1]),
            cumulative[:, :-1]
        ],
        dim=-1
    )

    keep = previous < top_p
    keep[:, 0] = True

    if top_p == 1.0:
        keep = torch.ones_like(
            keep, dtype=torch.bool
        )

    retained = torch.where(
        keep,
        sorted_probs,
        torch.zeros_like(sorted_probs)
    )

    retained = retained / retained.sum(
        dim=-1, keepdim=True
    )

    restored = torch.zeros_like(probs)

    restored.scatter_(
        -1,
        sorted_ids,
        retained
    )

    restored = restored / restored.sum(
        dim=-1, keepdim=True
    )

    cdf = torch.cumsum(
        restored,
        dim=-1
    )

    token_indices = torch.arange(
        restored.shape[-1],
        device=restored.device
    ).unsqueeze(0)

    last_positive = torch.where(
        restored > 0,
        token_indices,
        -1
    ).amax(dim=-1, keepdim=True)

    cdf = torch.where(
        token_indices >= last_positive,
        torch.ones_like(cdf),
        cdf.clamp(max=1.0)
    )

    u = torch.as_tensor(
        uniforms,
        dtype=torch.float64,
        device=logits.device
    ).reshape(-1, 1)

    if not ((u > 0) & (u < 1)).all().item():
        raise ValueError("Invalid uniform")

    selected = torch.searchsorted(
        cdf.contiguous(),
        u.contiguous(),
        right=True
    )

    if (selected >= logits.shape[-1]).any().item():
        raise RuntimeError("Invalid token index")

    mass = restored.gather(
        -1, selected
    )

    if (mass <= 0).any().item():
        raise RuntimeError("Zero-mass token selected")

    return selected.squeeze(-1)


@torch.inference_mode()
def decode_batch(
    model,
    tokenizer,
    prompt_ids,
    streams,
    eos_ids,
    temperature=0.7,
    top_p=0.9,
    use_cache=True
):

    if not prompt_ids or not streams:
        raise ValueError("Empty prompt or batch")

    batch_size = len(streams)
    max_steps = len(streams[0])

    if max_steps <= 0:
        raise ValueError("Empty sampling stream")

    if any(len(s) != max_steps for s in streams):
        raise ValueError("Unequal stream lengths")

    device = next(model.parameters()).device

    eos_ids = set(int(x) for x in eos_ids)

    if not eos_ids:
        raise ValueError("Missing EOS IDs")

    filler = min(eos_ids)

    full_ids = torch.tensor(
        prompt_ids,
        dtype=torch.long,
        device=device
    ).unsqueeze(0).repeat(batch_size, 1)

    attention = torch.ones_like(full_ids)

    active = torch.ones(
        batch_size,
        dtype=torch.bool,
        device=device
    )

    generated = [[] for _ in streams]

    stop_reasons = [
        "max_new_tokens" for _ in streams
    ]

    past = None

    eos_tensor = torch.tensor(
        sorted(eos_ids),
        device=device,
        dtype=torch.long
    )

    for step in range(max_steps):

        if use_cache and past is not None:
            model_input = full_ids[:, -1:]
        else:
            model_input = full_ids

        output = model(
            input_ids=model_input,
            attention_mask=attention,
            past_key_values=past if use_cache else None,
            use_cache=use_cache,
            return_dict=True
        )

        logits = output.logits[:, -1, :]

        active_indices = torch.where(active)[0]

        active_rows = active_indices.tolist()

        selected = batched_sample(
            logits.index_select(0, active_indices),
            [streams[i][step] for i in active_rows],
            temperature,
            top_p
        )

        next_ids = torch.full(
            (batch_size,),
            filler,
            dtype=torch.long,
            device=device
        )

        next_ids[active_indices] = selected

        for i, token in zip(
            active_rows, selected.tolist()
        ):
            generated[i].append(token)

            if token in eos_ids:
                stop_reasons[i] = "eos"

        previously_active = active.clone()

        active = active & ~torch.isin(
            next_ids, eos_tensor
        )

        if use_cache:
            past = output.past_key_values

            if past is None:
                raise RuntimeError("KV cache unavailable")

        if not active.any().item():
            break

        full_ids = torch.cat(
            [full_ids, next_ids[:, None]],
            dim=-1
        )

        attention = torch.cat(
            [
                attention,
                previously_active.long()[:, None]
            ],
            dim=-1
        )

        del output

    results = []

    for tokens, reason in zip(
        generated, stop_reasons
    ):

        results.append({
            "token_ids": tokens,
            "output_text": tokenizer.decode(
                tokens,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False
            ),
            "generated_tokens": len(tokens),
            "stop_reason": reason
        })

    return results


def make_streams(
    master_seed,
    task_id,
    model_index,
    replicates,
    track,
    max_steps,
    coalition_mask=None
):

    return [
        uniform_sequence(
            master_seed,
            task_id,
            model_index,
            r,
            track,
            max_steps,
            coalition_mask
        )
        for r in replicates
    ]
