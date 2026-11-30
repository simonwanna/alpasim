# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Navigation-conditioned prompt inputs for Alpamayo 2, with optional CFG pair."""

import math

# The instruction is withdrawn once the junction is closer than this ahead of
# the rig, matching the Alpamayo 1.5 route classifier's minimum lookahead.
JUNCTION_RELEASE_DISTANCE_M = 5.0
JUNCTION_MANEUVERS = ("left", "straight", "right")


def junction_offsets(rig_to_local, junction_xy):
    """Forward and planar distance from the rig to a junction point.

    Args:
        rig_to_local: 4x4 pose of the rig in the local frame.
        junction_xy: Junction point (x, y) in the local frame.
    """
    dx = junction_xy[0] - rig_to_local[0][3]
    dy = junction_xy[1] - rig_to_local[1][3]
    heading = math.atan2(rig_to_local[1][0], rig_to_local[0][0])
    forward = dx * math.cos(heading) + dy * math.sin(heading)
    return forward, math.hypot(dx, dy)


def junction_instruction(maneuver, forward_m, distance_m):
    """Word a maneuver at a junction ahead the way upstream's CFG demo does.

    Args:
        maneuver: ``left``, ``straight`` or ``right``.
        forward_m: Junction position along the rig's forward axis.
        distance_m: Planar distance from the rig to the junction.

    Returns:
        ``"Turn left in {N}m"``, ``"Turn right in {N}m"`` or
        ``"Continue straight"``; None once the junction is no longer at least
        ``JUNCTION_RELEASE_DISTANCE_M`` ahead.
    """
    if maneuver not in JUNCTION_MANEUVERS:
        raise ValueError(f"Unknown junction maneuver: {maneuver!r}")
    if not (math.isfinite(forward_m) and math.isfinite(distance_m)):
        raise ValueError("Junction distance must be finite")
    if forward_m < JUNCTION_RELEASE_DISTANCE_M:
        return None
    if maneuver == "straight":
        return "Continue straight"
    return f"Turn {maneuver} in {max(1, round(distance_m))}m"


# Prompt components of the driving conversation.  PLAIN is upstream's
# ``helper.create_messages`` (the standard single-prompt path); NAVIGATION adds
# the raw instruction after the ego history, as upstream's two_gpu_nav_cfg_demo.
PLAIN_COMPONENTS = ("image", "traj_history", "prompt")
NAVIGATION_COMPONENTS = ("image", "traj_history", "nav_instruction", "prompt")


def driving_messages(data, config, instruction=None):
    """Generation-mode chat messages of a driving prediction.

    Mirrors upstream ``helper.create_messages`` and adds the navigation
    component when ``instruction`` is set.  Image entries carry the frames of
    ``data["image_frames"]`` (cameras in ascending rig index, oldest first).
    """
    from alpamayo2_super.chat_template.conversation import build_conversation

    if instruction is None:
        components = PLAIN_COMPONENTS
    else:
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Navigation instruction must be nonempty text")
        components = NAVIGATION_COMPONENTS
        data = dict(data, nav_text=[instruction])
    messages = build_conversation(
        data=data,
        num_tokens_per_history_traj=config.tokens_per_history_traj,
        num_tokens_per_future_traj=config.tokens_per_future_traj,
        components_order=list(components),
        components_prompt=["cot", "traj_future"],
        generation_mode=True,
        include_camera_ids=config.include_camera_ids,
        camera_ids=data["camera_indices"],
        include_frame_nums=config.frame_label == "frame_num",
    )
    if messages[-1]["role"] == "assistant" and not messages[-1]["content"]:
        messages = messages[:-1]
    return messages


def chat_text(processor, messages):
    """The prompt string the processor tokenizes, as upstream renders it."""
    has_assistant_content = messages[-1]["role"] == "assistant" and bool(
        messages[-1]["content"]
    )
    return processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=not has_assistant_content,
        add_vision_id=False,
        continue_final_message=has_assistant_content,
    )


def prepare_navigation_inputs(data, config, tokenizer, instruction, unguided=False):
    """Include the native navigation component in the model's tokenized prompt.

    Uses the navigation template from the upstream two_gpu_nav_cfg_demo. With
    ``unguided`` the same prompt without the navigation component is also
    returned, text only, as the unconditioned branch of navigation CFG.
    """
    import torch
    from alpamayo2_super.helper import get_processor

    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("Navigation instruction must be nonempty text")
    processor = get_processor(tokenizer, config)
    images = data["image_frames"].flatten(0, 1)
    images = images.float() / 255.0 if images.dtype == torch.uint8 else images.float()

    def tokenize(guided):
        text = chat_text(
            processor, driving_messages(data, config, instruction if guided else None)
        )
        tokenized = dict(
            processor(
                text=text,
                images=images,
                videos=None,
                padding=False,
                return_tensors="pt",
                do_rescale=False,
            )
        )
        if tokenized["input_ids"].shape[0] != 1:
            raise ValueError("Navigation inputs expect one sample at a time")
        return tokenized

    result = {
        "tokenized_data": tokenize(guided=True),
        "ego_history_xyz": data["ego_history_xyz"],
        "ego_history_rot": data["ego_history_rot"],
    }
    if unguided:
        # The unguided prefill reuses the guided visual payload.
        unguided_data = tokenize(guided=False)
        unguided_data.pop("pixel_values", None)
        unguided_data.pop("image_grid_thw", None)
        result["unguided_tokenized_data"] = unguided_data
    return result
