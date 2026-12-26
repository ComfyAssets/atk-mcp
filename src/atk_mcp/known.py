"""AI Toolkit's own names of settings and choices: the only words of a config that are shown.

From the config classes in toolkit/config_modules.py of AI Toolkit 0.14.6 and the UI's form for a
new job. A name or a value that is missing here is only counted or said to differ.
"""

from typing import Any

Path = tuple[str | int, ...]  # a number is a position in a list

_SAMPLE = """sampler sample_every sample_start_step width height neg seed walk_seed guidance_scale
sample_steps sigmas network_multiplier guidance_rescale format adapter_conditioning_scale
refiner_start_at extra_values num_frames fps duration prompts samples do_cfg_norm"""
_SAMPLE_ITEM = """prompt width height neg seed guidance_scale sample_steps sigmas fps num_frames
duration ctrl_img ctrl_idx ctrl_img_1 ctrl_img_2 ctrl_img_3 network_multiplier do_cfg_norm"""
_SECTIONS = {
    "": """type trigger_word training_seed network save datasets train model sample first_sample
adapter embedding decorator guidance slider do_lorm lorm_extract_mode lorm_extract_mode_param
torch_profiler""",
    "network": """type rank linear conv alpha linear_alpha conv_alpha dropout network_kwargs lorm
transformer_only lokr_full_rank lokr_factor old_lokr_format split_multistage_loras layer_offloading
pretrained_lora_path all_layers""",
    "network.network_kwargs": "ignore_if_contains only_if_contains",
    "save": """save_every dtype max_step_saves_to_keep save_format push_to_hub hf_repo_id
hf_private""",
    "sample": _SAMPLE,
    "sample.samples": _SAMPLE_ITEM,
    "first_sample": _SAMPLE,
    "first_sample.samples": _SAMPLE_ITEM,
    "datasets": """batch_size type folder_path dataset_path default_caption trigger_word
diff_output_preservation diff_output_preservation_class random_triggers random_triggers_max
caption_ext random_scale random_crop resolution scale buckets bucket_tolerance is_reg prior_reg
shuffle_tokens keep_tokens flip_x flip_y augments control_path control_from_same_folder
num_controls_from_same_folder control_path_1 control_path_2 control_path_3
control_transparent_color inpaint_path full_size_control_images alpha_mask mask_path
unconditional_path invert_mask mask_min_value poi use_short_captions num_repeats cache_latents
cache_latents_to_disk cache_tensors_to_disk cache_clip_vision_to_disk cache_text_embeddings
load_image_when_caching_latents standardize_images augmentations shuffle_augmentations
caption_type guidance_type clip_image_path clip_image_from_same_folder clip_image_augmentations
clip_image_shuffle_augmentations replacements loss_multiplier num_workers prefetch_factor
pin_memory batch_load_threads cache_latents_num_workers extra_values square_crop
replay_transforms num_frames shrink_video_to_frames fps auto_frame_count
trim_auto_frame_count_tail debug controls fast_image_size do_i2v do_audio audio_preserve_pitch
audio_normalize network_weight token_dropout_rate caption_dropout_rate""",
    "train": """noise_scheduler content_or_style content_or_style_reg steps lr unet_lr
text_encoder_lr refiner_lr embedding_lr adapter_lr optimizer optimizer_params lr_scheduler
lr_scheduler_params min_denoising_steps max_denoising_steps batch_size dtype xformers sdp
attention_backend train_unet train_text_encoder train_refiner train_turbo show_turbo_outputs
min_snr_gamma snr_gamma learnable_snr_gos noise_offset skip_first_sample force_first_sample
gradient_checkpointing weight_jitter merge_network_on_save merge_network_on_save_strength
max_grad_norm start_step free_u adapter_assist_name_or_path adapter_assist_type noise_multiplier
target_noise_multiplier random_noise_multiplier do_signal_correction_noise
do_batch_noise_correction batch_noise_correction_scale do_signal_amplification
signal_amplification_strength signal_correction_noise_scale random_noise_shift img_multiplier
noisy_latent_multiplier negative_prompt max_negative_prompts reg_weight num_train_timesteps
adaptive_scaling_factor prompt_dropout_prob match_noise_norm gradient_accumulation_steps
gradient_accumulation short_and_long_captions short_and_long_captions_encoder_split
single_item_batching match_adapter_assist match_adapter_chance loss_target inverted_mask_prior
inverted_mask_prior_multiplier diff_output_preservation diff_output_preservation_multiplier
diff_output_preservation_class blank_prompt_preservation blank_prompt_preservation_multiplier
standardize_images dynamic_noise_offset do_cfg do_random_cfg cfg_scale max_cfg_scale cfg_rescale
correct_pred_norm correct_pred_norm_multiplier loss_type t0_loss_target t0_velocity_equiv_weight
do_fft_loss do_fft_velocity_equiv_weight pred_scaler prompt_saturation_chance do_prior_divergence
ema_config target_norm_std target_norm_std_value timestep_type first_timestep_chance
next_sample_timesteps linear_timesteps linear_timesteps2 disable_sampling unload_text_encoder
cache_text_embeddings pool_datasets do_paramiter_swapping paramiter_swapping_factor
bypass_guidance_embedding latent_feature_extractor_path latent_feature_loss_weight
diffusion_feature_extractor_path diffusion_feature_extractor_weight optimal_noise_pairing_samples
force_consistent_noise blended_blur_noise do_guidance_loss guidance_loss_target
do_guidance_loss_cfg_zero guidance_loss_schedule unconditional_prompt do_differential_guidance
differential_guidance_scale switch_boundary_every do_blank_stabilization audio_loss_multiplier
max_loss_debug max_loss validation_config""",
    "train.optimizer_params": "weight_decay betas eps",
    "train.lr_scheduler_params": "total_iters num_warmup_steps factor",
    "train.ema_config": "use_ema ema_decay use_feedback feedback_rate param_multiplier",
    "model": """name_or_path is_v2 is_xl is_pixart is_pixart_sigma is_auraflow is_v3 is_flux
is_lumina2 use_flux_cfg is_ssd is_vega is_v_pred dtype vae_path refiner_name_or_path
refiner_start_at lora_path assistant_lora_path inference_lora_path unconditional_lora_path
latent_space_version use_text_encoder_1 use_text_encoder_2 experimental_xl text_encoder_bits
unet_path unet_sample_size vae_device vae_dtype te_device te_dtype quantize quantize_te qtype
qtype_te low_vram attn_masking ignore_if_contains only_if_contains quantize_kwargs
split_model_over_gpus split_model_other_module_param_count_scale te_name_or_path arch auto_memory
layer_offloading layer_offloading_transformer_percent layer_offloading_text_encoder_percent
extras_name_or_path accuracy_recovery_adapter compile block_compile compile_mode compile_fullgraph
compile_dynamic cache_size_limit model_kwargs model_paths in_context""",
    "model.model_kwargs": """kv_cache instruction match_target_res train_high_noise
train_low_noise""",
    "adapter": """type in_channels channels num_res_blocks downscale_factor adapter_type image_dir
test_img_path train image_encoder_path name_or_path num_tokens train_image_encoder
train_only_image_encoder train_only_image_encoder_positional_embedding image_encoder_arch
safe_reducer_channels safe_channels safe_tokens quad_image trigger trigger_class_name class_names
clip_layer text_encoder_path text_encoder_arch train_scaler scaler_lr merge_scaler head_dim
num_heads ilora_down ilora_mid ilora_up pixtral_max_image_size pixtral_random_image_size
flux_only_double conv_pooling conv_pooling_stacks sparse_autoencoder_dim num_cloned_blocks
quantize_llm lora_config num_control_images control_image_dropout has_inpainting_input
invert_inpaint_mask_chance subpixel_downscale_factor i2v_do_start_frame""",
    "embedding": "trigger tokens init_words save_format trigger_class_name",
    "decorator": "num_tokens",
    "guidance": "target_class guidance_scale positive_prompt negative_prompt",
    "slider": """guidance_strength anchor_strength positive_prompt negative_prompt target_class
anchor_class""",
}
SETTINGS = frozenset(
    (*filter(None, section.split(".")), name)
    for section, names in _SECTIONS.items()
    for name in names.split()
)
# Fields for the user's own words and places. Also a number in one of them is not shown.
TEXTS = frozenset(
    """trigger_word trigger trigger_class_name class_names init_words prompt prompts neg
negative_prompt positive_prompt unconditional_prompt default_caption random_triggers replacements
target_class anchor_class diff_output_preservation_class instruction hf_repo_id folder_path
dataset_path name_or_path test_img_path ctrl_img ctrl_img_1 ctrl_img_2 ctrl_img_3""".split()
)

_DTYPES = "float fp32 single float32 fp16 half float16 bf16 bfloat16 8bit e4m3fn float8"
_QTYPES = """qfloat8 float8 int8 convrot8 convrot4 nvfp4 convrotint7 convrotint6 convrotint5
convrotint4 convrotint3 convrotint2 convrotbitnet convrotw4a8 uint8 uint7 uint6 uint5 uint4 uint3
uint2 qint8 qint4 qint2"""
_SCHEDULERS = """flowmatch ddpm ddim pndm lms k_lms euler k_euler euler_a dpmsolver dpmsolver++
k_dpmsolver k_dpmsolver++ dpmsingle heun dpm_2 dpm_2_a lcm custom_lcm mean_flow"""
# The values that the trainer or the form knows, by the name of the setting. The model families
# are not here: they are those of list_models.
CHOICES = {
    name: frozenset(values.split())
    for name, values in {
        "type": """diffusion_trainer ui_trainer sd_trainer concept_slider lora locon lorm lokr t2i
ip ip+ clip ilora photo_maker control_net control_lora i2v image""",
        "optimizer": """adam adamw adam8 adamw8 adam8bit adamw8bit ademamix8bit lion lion8bit
adagrad adafactor prodigy prodigyopt prodigy8bit dadaptation dadaptationadam dadaptationlion
automagic automagic2 automagic3 automagic4 automagic5 automagicexperiment adamconvrot""",
        "lr_scheduler": """constant constant_with_warmup cosine cosine_with_restarts step
linear""",
        "noise_scheduler": _SCHEDULERS,
        "sampler": _SCHEDULERS,
        "timestep_type": """sigmoid linear shift weighted flux_shift lumina2_shift lognorm_blend
next_sample one_step two_step four_step eight_step""",
        "loss_type": "mse mae wavelet stepped band pseudo_huber mean_flow",
        "loss_target": "noise source unaugmented differential_noise",
        "content_or_style": "balanced style content",
        "content_or_style_reg": "balanced style content",
        "dtype": _DTYPES,
        "vae_dtype": _DTYPES,
        "te_dtype": _DTYPES,
        "qtype": _QTYPES,
        "qtype_te": _QTYPES,
        "save_format": "safetensors diffusers",
        "format": "jpg png webp",
        "caption_ext": "txt json caption .txt .json .caption",
    }.items()
}


def setting(path: Path) -> bool:
    """Whether this is the place of one of AI Toolkit's settings."""
    return tuple(part for part in path if not isinstance(part, int)) in SETTINGS


def choice(name: str, value: Any, families: frozenset[str]) -> bool:
    """Whether a text is one of AI Toolkit's own words for this setting."""
    known = families if name == "arch" else CHOICES.get(name, ())
    return isinstance(value, str) and value in known
