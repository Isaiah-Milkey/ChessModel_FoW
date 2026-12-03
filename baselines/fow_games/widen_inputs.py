"""Give a trained agent more input planes: copy its weights into an agent whose config.json has a
larger in_planes, with zero weight on the new planes in the first convolution. The new agent then
plays exactly as the old one until it is trained (rl_loop.py) and learns to use the new planes.

    python baselines/fow_games/widen_inputs.py --src agents/turn_transformer_late --dst agents/turn_transformer_danger

--dst must already hold the new agent's code (features.py with the extra planes) and config.json.
rl_loop.py uses widen() the same way for --value-init.
"""
import argparse
import importlib.util
import json
import os

import torch
from safetensors.torch import load_file, save_file


def widen(state, target):
    """state with every first-layer weight that has fewer input channels than in target zero-padded."""
    out = {}
    for k, v in state.items():
        t = target[k]
        if v.shape != t.shape:
            assert v.dim() == 4 and v.shape[0] == t.shape[0] and v.shape[1] < t.shape[1] \
                and v.shape[2:] == t.shape[2:], f"{k}: {tuple(v.shape)} does not widen to {tuple(t.shape)}"
            w = torch.zeros(t.shape, dtype=v.dtype)
            w[:, :v.shape[1]] = v
            v = w
        out[k] = v
    assert set(out) == set(target), "the two models have different layers"
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="trained agent directory")
    ap.add_argument("--dst", required=True, help="agent directory with the new code and config.json")
    args = ap.parse_args()
    spec = importlib.util.spec_from_file_location("dst_model", os.path.join(args.dst, "model.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    net = m.PolicyNet(**json.load(open(os.path.join(args.dst, "config.json"))))
    state = widen(load_file(os.path.join(args.src, "weights", "model.safetensors")), net.state_dict())
    net.load_state_dict(state)
    os.makedirs(os.path.join(args.dst, "weights"), exist_ok=True)
    save_file({k: v.contiguous() for k, v in state.items()}, os.path.join(args.dst, "weights", "model.safetensors"))
    added = sum(v.numel() for v in state.values()) - sum(v.numel() for v in load_file(
        os.path.join(args.src, "weights", "model.safetensors")).values())
    print(f"{args.dst}: weights of {args.src}, {added:,} new weights (zero) for the extra input planes")


if __name__ == "__main__":
    main()
