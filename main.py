from __future__ import annotations

import argparse
from dataclasses import fields

from src.diffusion_toybox.training.train import TrainConfig, train


def string_tuple(value: str) -> tuple[str, ...]:
    if value.lower() in {"none", "null", "off", ""}:
        return ()
    return tuple(part.strip() for part in value.split(",") if part.strip())


def optional_float(value: str) -> float | None:
    if value.lower() in {"none", "null", "off"}:
        return None
    return float(value)


def optional_str(value: str) -> str | None:
    if value.lower() in {"none", "null", "off"}:
        return None
    return value


def add_bool_argument(parser: argparse.ArgumentParser, name: str, default: bool, help_text: str) -> None:
    parser.add_argument(
        f"--{name.replace('_', '-')}",
        dest=name,
        default=default,
        action=argparse.BooleanOptionalAction,
        help=help_text,
    )


def build_parser() -> argparse.ArgumentParser:
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description="Train DiffusionToybox EDM on fractal images.")

    paths = parser.add_argument_group("paths")
    paths.add_argument("--data-root", type=optional_str, default=defaults.data_root)
    paths.add_argument("--output-dir", type=str, default=defaults.output_dir)
    paths.add_argument("--resume", type=optional_str, default=defaults.resume)
    paths.add_argument("--init-from", type=optional_str, default=defaults.init_from)
    add_bool_argument(paths, "strict_init", defaults.strict_init, "Strictly match keys for --init-from.")

    data = parser.add_argument_group("data and batch")
    data.add_argument("--image-size", type=int, default=defaults.image_size)
    data.add_argument("--total-steps", type=int, default=defaults.total_steps)
    data.add_argument("--batch-size", type=int, default=defaults.batch_size)
    data.add_argument("--grad-accum", dest="gradient_accumulation_steps", type=int, default=defaults.gradient_accumulation_steps)
    data.add_argument("--num-workers", type=int, default=defaults.num_workers)
    data.add_argument("--prefetch-factor", type=int, default=defaults.prefetch_factor)
    add_bool_argument(data, "pin_memory", defaults.pin_memory, "Use pinned host memory for CUDA dataloading.")
    add_bool_argument(data, "random_horizontal_flip", defaults.random_horizontal_flip, "Enable random horizontal flips.")
    add_bool_argument(data, "random_geometric_augment", defaults.random_geometric_augment, "Enable random dihedral augmentation.")

    optim = parser.add_argument_group("optimizer and scheduler")
    optim.add_argument("--lr", type=float, default=defaults.lr)
    optim.add_argument("--min-lr-ratio", type=float, default=defaults.min_lr_ratio)
    optim.add_argument("--warmup-steps", type=int, default=defaults.warmup_steps)
    optim.add_argument("--weight-decay", type=float, default=defaults.weight_decay)
    optim.add_argument("--adam-beta1", type=float, default=defaults.adam_beta1)
    optim.add_argument("--adam-beta2", type=float, default=defaults.adam_beta2)
    optim.add_argument("--adam-eps", type=float, default=defaults.adam_eps)
    optim.add_argument("--max-grad-norm", type=optional_float, default=defaults.max_grad_norm)

    edm = parser.add_argument_group("edm")
    edm.add_argument("--sigma-data", type=float, default=defaults.sigma_data)
    edm.add_argument("--p-mean", type=float, default=defaults.p_mean)
    edm.add_argument("--p-std", type=float, default=defaults.p_std)
    edm.add_argument("--sigma-min", type=float, default=defaults.sigma_min)
    edm.add_argument("--sigma-max", type=float, default=defaults.sigma_max)
    edm.add_argument("--rho", type=float, default=defaults.rho)
    edm.add_argument("--sample-num-steps", type=int, default=defaults.sample_num_steps)
    edm.add_argument("--ema-decay", type=optional_float, default=defaults.ema_decay)
    add_bool_argument(edm, "allow_tf32", defaults.allow_tf32, "Allow TF32 matmul/convolution on CUDA.")
    add_bool_argument(edm, "channels_last", defaults.channels_last, "Use channels-last memory format.")
    add_bool_argument(edm, "torch_compile", defaults.torch_compile, "Use torch.compile when supported.")
    edm.add_argument("--compile-mode", type=optional_str, default=defaults.compile_mode)
    add_bool_argument(edm, "compile_suppress_errors", defaults.compile_suppress_errors, "Suppress torch.compile errors and fall back silently.")
    add_bool_argument(
        edm,
        "compile_disable_on_windows",
        defaults.compile_disable_on_windows,
        "Skip torch.compile on Windows hosts.",
    )
    add_bool_argument(edm, "gradient_checkpointing", defaults.gradient_checkpointing, "Recompute activations during backward to reduce VRAM use at the cost of speed.")
    add_bool_argument(edm, "use_ortho_auxiliary_loss", defaults.use_ortho_auxiliary_loss, "Use CondConv orthogonal auxiliary loss.")
    add_bool_argument(edm, "use_router_auxiliary_loss", defaults.use_router_auxiliary_loss, "Use router balance/entropy auxiliary loss.")

    model = parser.add_argument_group("model")
    model.add_argument("--sigma-emb-dim", type=int, default=defaults.sigma_emb_dim)
    model.add_argument("--num-experts", type=int, default=defaults.num_experts)
    model.add_argument("--router-temperature", type=float, default=defaults.router_temperature)
    model.add_argument(
        "--sigma-cond-conv-roles",
        type=string_tuple,
        default=defaults.sigma_cond_conv_roles,
        help=(
            "Comma-separated convolution roles that use SigmaCondConv2d. "
            "Use 'none' to disable them or 'all' to condition every role."
        ),
    )
    model.add_argument("--ortho-weight", type=float, default=defaults.ortho_weight)
    model.add_argument("--router-balance-weight", type=float, default=defaults.router_balance_weight)
    model.add_argument("--router-entropy-weight", type=float, default=defaults.router_entropy_weight)

    io = parser.add_argument_group("logging, sampling, checkpoints")
    io.add_argument("--log-every", type=int, default=defaults.log_every)
    io.add_argument("--sample-every", type=int, default=defaults.sample_every)
    io.add_argument("--save-every", type=int, default=defaults.save_every)
    io.add_argument("--sample-batch-size", type=int, default=defaults.sample_batch_size)
    io.add_argument("--sample-nrow", type=int, default=defaults.sample_nrow)
    add_bool_argument(io, "sample_at_step_zero", defaults.sample_at_step_zero, "Save an initial sample before training.")
    add_bool_argument(io, "sample_use_ema", defaults.sample_use_ema, "Use EMA weights for sampling.")
    add_bool_argument(io, "save_at_end", defaults.save_at_end, "Save latest/final checkpoints after training.")

    runtime = parser.add_argument_group("runtime")
    runtime.add_argument("--seed", type=int, default=defaults.seed)
    runtime.add_argument("--sample-seed", type=int, default=defaults.sample_seed)
    runtime.add_argument("--device", type=str, default=defaults.device)
    add_bool_argument(runtime, "profile_timing", defaults.profile_timing, "Synchronize CUDA and report data/train timing for bottleneck diagnosis.")
    return parser


def config_from_args(args: argparse.Namespace) -> TrainConfig:
    values = vars(args)
    valid_names = {field.name for field in fields(TrainConfig)}
    return TrainConfig(**{key: value for key, value in values.items() if key in valid_names})


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    config = config_from_args(args)
    train(config)


if __name__ == "__main__":
    main()