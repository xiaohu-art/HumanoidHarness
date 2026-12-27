"""Local ARDY inference functions for the humanoid-harness planner worker."""

import numpy as np
import torch

from ardy.exports.mujoco import MujocoQposConverter
from ardy.model.load_model import load_model, load_text_encoder
from ardy.tools import seed_everything

MODEL = "ARDY-G1-RP-25FPS-Horizon52"
__all__ = ["MODEL", "MujocoQposConverter", "load_model", "load_text_encoder", "sample"]


@torch.no_grad()
def sample(model, converter, embedding, frames, seed, *, history, conditions=None):
    """Continue measured motion. Only newly predicted frames go to the controller."""
    seed_everything(seed)
    device = model.device
    patch = model.num_frames_per_token
    horizon = model.gen_horizon_len
    window = (10 * int(model.motion_rep.fps) // patch) * patch
    prefix = min(window - horizon, history.shape[1] // patch * patch)
    history = history[:, -prefix:]
    observed = mask = None
    if conditions:
        lengths = torch.tensor([frames], device=device)
        observed, mask = model.motion_rep.create_conditions_from_constraints_batched(
            conditions, lengths, to_normalize=True, device=device
        )
        # Constraint t=0 is the first predicted frame, never a history frame.
        tail = (-frames) % horizon
        observed = torch.nn.functional.pad(observed, (0, 0, prefix, tail))
        mask = torch.nn.functional.pad(mask, (0, 0, prefix, tail))

    generated = []
    for start in range(0, frames, horizon):
        remaining = frames - start
        future = max(horizon, ((remaining + patch - 1) // patch) * patch) if conditions else horizon
        # Preserve a token of history and fit future keyframes within the trained window.
        future = min(future, window - patch)
        past = min(history.shape[1], window - future)
        section = slice(prefix + start - past, prefix + start + future)
        result = model.autoregressive_step(
            num_frames=past + future,
            num_denoising_steps=model.diffusion.num_base_steps,
            motion_mask=mask[:, section] if conditions else None,
            observed_motion=observed[:, section] if conditions else None,
            text_feat=embedding[None].to(device),
            text_pad_mask=torch.ones((1, 1), device=device, dtype=torch.bool),
            cfg_weight=(2.0, 2.0),
            init_history_sequence=history[:, -past:],
        )
        block = result[:, past : past + horizon]
        generated.append(block)
        history = torch.cat([history, block], dim=1)[:, -(window - horizon) :]
    motion = torch.cat(generated, dim=1)[:, :frames]
    raw = model.motion_rep.inverse(motion, is_normalized=True)
    qpos = converter.dict_to_qpos(raw, device)[0]
    if qpos.shape != (frames, 36) or not np.isfinite(qpos).all():
        raise ValueError(f"Unexpected ARDY output {qpos.shape}")
    return qpos
