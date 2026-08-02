import os
import random
import re

import numpy as np
import torch


def add_checkpoint_args(parser):
    parser.add_argument(
        "--ckpt",
        "--resume",
        dest="ckpt",
        type=str,
        default=None,
        help="resume from latest.ckpt, or warm-resume an old model-only latest.pth",
    )
    parser.add_argument(
        "--resume-iter",
        type=int,
        default=None,
        help="next iteration for an old model-only .pth; inferred from acc_log.txt when possible",
    )


def _torch_load(path, map_location):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _infer_resume_iter(checkpoint_path):
    checkpoint_path = os.path.abspath(os.path.expanduser(checkpoint_path))
    candidates = [
        os.path.join(os.path.dirname(os.path.dirname(checkpoint_path)), "acc_log.txt"),
        os.path.join(os.path.dirname(checkpoint_path), "acc_log.txt"),
    ]
    for log_path in candidates:
        if not os.path.isfile(log_path):
            continue
        last_iter = None
        with open(log_path, "r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                if re.fullmatch(r"\s*\d+\s*", line):
                    last_iter = int(line.strip())
        if last_iter is not None:
            return last_iter, log_path
    return 0, None


def _capture_rng_state():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state):
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all([item.cpu() for item in state["cuda"]])


def save_training_checkpoint(
    path,
    model,
    optimizer,
    scaler,
    next_iter,
    extra_state=None,
    run_args=None,
):
    payload = {
        "format_version": 1,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "next_iter": int(next_iter),
        "extra_state": extra_state or {},
        "run_args": run_args or {},
        "rng_state": _capture_rng_state(),
    }
    path = os.path.abspath(os.path.expanduser(path))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary_path = path + ".tmp"
    torch.save(payload, temporary_path)
    os.replace(temporary_path, path)


def load_training_checkpoint(
    path,
    model,
    optimizer,
    scaler,
    map_location,
    resume_iter=None,
):
    path = os.path.abspath(os.path.expanduser(path))
    payload = _torch_load(path, map_location)

    if isinstance(payload, dict) and "model_state_dict" in payload:
        model.load_state_dict(payload["model_state_dict"], strict=True)
        if payload.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(payload["optimizer_state_dict"])
        if scaler is not None and payload.get("scaler_state_dict") is not None:
            scaler.load_state_dict(payload["scaler_state_dict"])
        _restore_rng_state(payload.get("rng_state"))
        return {
            "next_iter": int(payload.get("next_iter", 0)),
            "extra_state": payload.get("extra_state") or {},
            "full_resume": True,
            "message": f"Resumed complete checkpoint: {path}",
        }

    state_dict = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
    model.load_state_dict(state_dict, strict=True)
    if resume_iter is None:
        next_iter, log_path = _infer_resume_iter(path)
    else:
        next_iter, log_path = int(resume_iter), None
    source = f" inferred from {log_path}" if log_path else ""
    return {
        "next_iter": int(next_iter),
        "extra_state": {},
        "full_resume": False,
        "message": (
            f"Loaded legacy model-only checkpoint: {path}; next_iter={next_iter}{source}. "
            "Optimizer/scaler state was unavailable and starts fresh."
        ),
    }
