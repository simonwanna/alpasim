# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Navigation classifier-free guidance for Alpamayo 2 Super on one device.

Adapted from NVlabs/alpamayo2 ``examples/two_gpu_nav_cfg_demo.py`` (Apache-2.0,
pinned 5e7975f). The demo places the VLM and the expert on two 80 GB GPUs
because its six-camera prompt is large. Here both stay on the model's device:
CFG adds one text-only VLM prefill and a second expert pass per diffusion step
against a second prompt KV cache, which for the single-camera driver prompt is
a few hundred MiB beside the ~67 GiB of weights.

The guided chain of thought is generated exactly as in the release
``sample_trajectories_from_data``, so with the same seed both paths draw the
same tokens and initial diffusion noise. The unguided branch replays that
reasoning after the prompt without the navigation component; only the expert's
velocity field is guided.
"""

import copy

import einops
import numpy as np
import torch
from alpamayo2_super.models.alpamayo2_super import (
    MaskDiscreteTrajectoryLogitsProcessor,
    _append_text_eos_mask,
)
from alpamayo2_super.models.expert_utils import (
    StopAfterEOS,
    build_expert_pos_ids_and_attn_mask,
    find_eos_offset,
    replace_padding_after_eos,
)
from alpamayo2_super.models.token_utils import extract_text_tokens
from alpamayo2_super.models.utils import fuse_traj_tokens
from transformers import StoppingCriteriaList
from transformers.generation.logits_process import LogitsProcessorList


def _generation_config(model, top_p, temperature, max_generation_length):
    config = copy.deepcopy(model.vlm.generation_config)
    config.top_p = top_p
    config.temperature = temperature
    config.do_sample = True
    config.max_new_tokens = max_generation_length
    config.output_logits = False
    config.return_dict_in_generate = True
    config.top_k = None
    config.pad_token_id = model.tokenizer.pad_token_id
    return config


@torch.inference_mode()
def sample_with_navigation_cfg(
    model,
    model_inputs,
    *,
    guidance_weight,
    top_p,
    temperature,
    max_generation_length,
    diffusion_steps,
):
    """Sample one trajectory with guided/unguided navigation CFG.

    Args:
        model: Loaded ``Alpamayo2Super`` with VLM and expert on one device.
        model_inputs: ``prepare_navigation_inputs(..., unguided=True)`` output
            on the model's device.
        guidance_weight: Expert velocity ``(1 - w) * unguided + w * guided``.

    Returns:
        ``(pred_xyz, pred_rot, logprob, extra)`` shaped like
        ``sample_trajectories_from_data(..., num_traj_samples=1,
        return_extra=True)``.
    """
    traj_data = {
        "ego_history_xyz": model_inputs["ego_history_xyz"],
        "ego_history_rot": model_inputs["ego_history_rot"],
    }

    def fused(tokenized):
        tokenized = dict(tokenized)
        tokenized["input_ids"] = fuse_traj_tokens(
            model.history_traj_tokenizer,
            model.future_traj_tokenizer,
            tokenized["input_ids"],
            traj_data,
            model.config.traj_ids,
        )
        return tokenized

    tokenized_data = fused(model_inputs["tokenized_data"])
    unguided_tokenized_data = fused(model_inputs["unguided_tokenized_data"])
    input_ids = tokenized_data["input_ids"]
    if input_ids.shape[0] != 1:
        raise ValueError("Navigation CFG expects one sample at a time")
    device = input_ids.device
    pad_token_id = model.tokenizer.pad_token_id
    eos_token_id = model.config.traj_ids["future_start"]

    generation_config = _generation_config(
        model, top_p, temperature, max_generation_length
    )
    logits_processor = LogitsProcessorList(
        [
            MaskDiscreteTrajectoryLogitsProcessor(
                traj_token_offset=min(
                    model.config.traj_ids["history_id0"],
                    model.config.traj_ids["future_id0"],
                ),
                traj_vocab_size=model.config.traj_vocab_size,
            )
        ]
    )
    _append_text_eos_mask(
        logits_processor,
        generation_config.eos_token_id,
        preserved_token_id=eos_token_id,
    )
    vlm_outputs = model._generate_with_shared_prefill(
        tokenized_data,
        generation_config=generation_config,
        n_samples_total=1,
        stopping_criteria=StoppingCriteriaList(
            [StopAfterEOS(eos_token_id=eos_token_id)]
        ),
        logits_processor=logits_processor,
    )
    sequences = replace_padding_after_eos(
        token_ids=vlm_outputs.sequences,
        eos_token_id=eos_token_id,
        pad_token_id=pad_token_id,
    )
    guided_cache = vlm_outputs.past_key_values
    guided_rope_deltas = vlm_outputs.rope_deltas
    del vlm_outputs
    n_diffusion_tokens = model.expert.action_space.get_action_space_dims()[0]
    guided_position_ids, guided_attention_mask = build_expert_pos_ids_and_attn_mask(
        offset=find_eos_offset(
            sequences=sequences, eos_token_id=eos_token_id, device=device
        ),
        rope_deltas=guided_rope_deltas,
        kv_cache_seq_len=guided_cache.get_seq_length(),
        n_diffusion_tokens=n_diffusion_tokens,
        b_star=1,
        device=device,
        prefix_mask=tokenized_data.get("attention_mask"),
    )

    # Unguided branch: prompt without navigation plus the guided reasoning.
    unguided_ids = unguided_tokenized_data["input_ids"]
    unguided_prefix_mask = unguided_tokenized_data.get("attention_mask")
    if unguided_prefix_mask is None:
        unguided_prefix_mask = unguided_ids.ne(pad_token_id).long()
    prefill = model.vlm(
        input_ids=unguided_ids,
        attention_mask=unguided_prefix_mask,
        image_grid_thw=tokenized_data.get("image_grid_thw"),
        pixel_values=tokenized_data.get("pixel_values"),
        use_cache=True,
        logits_to_keep=1,
    )
    unguided_cache = prefill.past_key_values
    del prefill
    generated = sequences[:, input_ids.shape[1] :]
    continuation = model.vlm(
        input_ids=generated,
        attention_mask=torch.cat(
            [unguided_prefix_mask, generated.ne(pad_token_id).long()], dim=1
        ),
        past_key_values=unguided_cache,
        cache_position=torch.arange(
            unguided_ids.shape[1],
            unguided_ids.shape[1] + generated.shape[1],
            device=device,
            dtype=torch.long,
        ),
        use_cache=True,
        logits_to_keep=1,
    )
    unguided_cache = continuation.past_key_values
    unguided_rope_deltas = getattr(
        continuation, "rope_deltas", model.vlm.model.rope_deltas
    )
    del continuation
    unguided_position_ids, unguided_attention_mask = build_expert_pos_ids_and_attn_mask(
        offset=find_eos_offset(
            sequences=torch.cat([unguided_ids, generated], dim=1),
            eos_token_id=eos_token_id,
            device=device,
            warn=False,
        ),
        rope_deltas=unguided_rope_deltas,
        kv_cache_seq_len=unguided_cache.get_seq_length(),
        n_diffusion_tokens=n_diffusion_tokens,
        b_star=1,
        device=device,
        prefix_mask=unguided_prefix_mask,
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    forward_kwargs = {}
    if model.expert.config.expert_non_causal_attention:
        forward_kwargs["is_causal"] = False

    def step(cache, position_ids, attention_mask):
        cache_len = cache.get_seq_length()

        def step_fn(*, x, t):
            embeds = model.expert.action_in_proj(x, t)
            if embeds.dim() == 2:
                embeds = embeds.view(1, n_diffusion_tokens, -1)
            outputs = model.expert.expert(
                inputs_embeds=embeds,
                position_ids=position_ids,
                past_key_values=cache,
                attention_mask=attention_mask,
                use_cache=True,
                **forward_kwargs,
            )
            cache.crop(cache_len)
            pred = model.expert.action_out_proj(outputs.last_hidden_state)
            return pred.view(-1, *model.expert.action_space.get_action_space_dims())

        return step_fn

    action = model.expert.diffusion.sample(
        batch_size=1,
        step_fn=step(guided_cache, guided_position_ids, guided_attention_mask),
        unguided_step_fn=step(
            unguided_cache, unguided_position_ids, unguided_attention_mask
        ),
        device=device,
        return_all_steps=False,
        inference_step=diffusion_steps,
        use_classifier_free_guidance=True,
        inference_guidance_weight=guidance_weight,
    )
    pred_xyz, pred_rot = model.expert.action_space.action_to_traj(
        action,
        traj_data["ego_history_xyz"][:, -1],
        traj_data["ego_history_rot"][:, -1],
    )
    pred_xyz = einops.rearrange(pred_xyz, "(b ns nj) ... -> b ns nj ...", ns=1, nj=1)
    pred_rot = einops.rearrange(pred_rot, "(b ns nj) ... -> b ns nj ...", ns=1, nj=1)
    extra = extract_text_tokens(model.tokenizer, sequences)
    extra = {key: np.array(value).reshape([1, 1, 1]) for key, value in extra.items()}
    return pred_xyz, pred_rot, torch.zeros_like(pred_xyz[..., 0]), extra
