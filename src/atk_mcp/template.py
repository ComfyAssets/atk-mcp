"""The config that AI Toolkit's form for a new job starts from.

Ported from ai_toolkit_mcp/template.py of
https://github.com/griptape-ai/griptape-nodes-library-ai-toolkit-mcp (Apache License 2.0).
Changed: compared again with its origin, defaultJobConfig in ui/src/app/jobs/new/jobConfig.ts of
AI Toolkit 0.14.6 (commit 6eb28f05499e115caab83de46e65756d60bd3c00, MIT License); settings that
were missing were added; the example prompts and the captioning config were left out.
See THIRD_PARTY_NOTICES.md.
"""

import copy

# The UI writes this value into every config; the trainer reports its progress there.
UI_DATABASE = "./aitk_db.db"

_DATASET = {
    "folder_path": "/path/to/images/folder",
    "mask_path": None,
    "mask_min_value": 0.1,
    "default_caption": "",
    "caption_ext": "txt",
    "caption_dropout_rate": 0.05,
    "cache_latents_to_disk": False,
    "is_reg": False,
    "network_weight": 1,
    "resolution": [512, 768, 1024],
    "controls": [],
    "shrink_video_to_frames": True,
    "num_frames": 1,
    "flip_x": False,
    "flip_y": False,
    "num_repeats": 1,
}
_TRAIN = {
    "batch_size": 1,
    "bypass_guidance_embedding": True,
    "steps": 3000,
    "gradient_accumulation": 1,
    "train_unet": True,
    "train_text_encoder": False,
    "gradient_checkpointing": True,
    "noise_scheduler": "flowmatch",
    "optimizer": "adamw8bit",
    "timestep_type": "sigmoid",
    "content_or_style": "balanced",
    "optimizer_params": {"weight_decay": 1e-4},
    "unload_text_encoder": False,
    "cache_text_embeddings": False,
    "lr": 0.0001,
    "ema_config": {"use_ema": False, "ema_decay": 0.99},
    "skip_first_sample": False,
    "force_first_sample": False,
    "disable_sampling": False,
    "dtype": "bf16",
    "diff_output_preservation": False,
    "diff_output_preservation_multiplier": 1.0,
    "diff_output_preservation_class": "person",
    "switch_boundary_every": 1,
    "loss_type": "mse",
}
_SAMPLE = {
    "sampler": "flowmatch",
    "sample_every": 250,
    "sample_start_step": 0,
    "width": 1024,
    "height": 1024,
    "samples": [],  # the form has ten example prompts; a plan always brings its own
    "neg": "",
    "seed": 42,
    "walk_seed": True,
    "guidance_scale": 4,
    "sample_steps": 30,
    "num_frames": 1,
    "fps": 1,
}
_PROCESS = {
    "type": "diffusion_trainer",
    "training_folder": "output",
    "sqlite_db_path": UI_DATABASE,
    "device": "cuda",
    "trigger_word": None,
    "performance_log_every": 10,
    "network": {
        "type": "lora",
        "linear": 32,
        "linear_alpha": 32,
        "conv": 16,
        "conv_alpha": 16,
        "lokr_full_rank": True,
        "lokr_factor": -1,
        "network_kwargs": {"ignore_if_contains": []},
    },
    "save": {
        "dtype": "bf16",
        "save_every": 250,
        "max_step_saves_to_keep": 4,
        "save_format": "diffusers",
        "push_to_hub": False,
    },
    "datasets": [_DATASET],
    "train": _TRAIN,
    "logging": {"log_every": 1, "use_ui_logger": True},
    "model": {
        "name_or_path": "ostris/Flex.1-alpha",
        "quantize": True,
        "qtype": "qfloat8",
        "quantize_te": True,
        "qtype_te": "qfloat8",
        "arch": "flex1",
        "low_vram": False,
        "model_kwargs": {},
        "compile": False,
    },
    "sample": _SAMPLE,
}
_JOB = {
    "job": "extension",
    "config": {"name": "my_first_lora_v1", "process": [_PROCESS]},
    "meta": {"name": "[name]", "version": "1.0"},
}


def default_job_config() -> dict:
    """A new copy of the form's first config, without prompts."""
    return copy.deepcopy(_JOB)
