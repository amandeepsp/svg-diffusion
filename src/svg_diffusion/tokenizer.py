"""SVG path tokenizer — continuous coordinate version.

Maps SVG paths to structured continuous sequences:
  Each position: [command_onehot(4), x_norm(0-1), y_norm(0-1)]

Commands: M=0, L=1, C=2, Z=3
Coordinates: normalized to [0, 1] based on 24x24 viewbox
"""

from __future__ import annotations

import re

import torch
from svgpathtools import CubicBezier, Line, parse_path, QuadraticBezier
from torch import Tensor

MAX_SEQ_LEN = 256  # shorter since we don't interleave coords
NUM_COMMANDS = 4  # M, L, C, Z
COORD_DIM = 2  # x, y

def path_to_continuous(d: str) -> Tensor | None:
    """Convert SVG path to continuous [B, seq_len, 6] tensor.
    
    Returns shape [seq_len, NUM_COMMANDS + COORD_DIM] where:
      [:4] = one-hot command
      [4] = x normalized [0,1]
      [5] = y normalized [0,1]
    """
    try:
        path = parse_path(d)
    except Exception:
        return None
    
    if len(path) == 0:
        return None

    seq = []
    
    # Emit initial M for start point
    seq.append(_encode_cmd("M", path[0].start.real, path[0].start.imag))
    
    for seg in path:
        if isinstance(seg, Line):
            seq.append(_encode_cmd("L", seg.end.real, seg.end.imag))
        elif isinstance(seg, CubicBezier):
            seq.append(_encode_cmd("C", seg.control1.real, seg.control1.imag))
            seq.append(_encode_cmd("C", seg.control2.real, seg.control2.imag))
            seq.append(_encode_cmd("C", seg.end.real, seg.end.imag))
        elif isinstance(seg, QuadraticBezier):
            p0, p1, p2 = seg.start, seg.control, seg.end
            c1 = p0 + 2/3 * (p1 - p0)
            c2 = p2 + 2/3 * (p1 - p2)
            seq.append(_encode_cmd("C", c1.real, c1.imag))
            seq.append(_encode_cmd("C", c2.real, c2.imag))
            seq.append(_encode_cmd("C", p2.real, p2.imag))
        else:
            return None
    
    if abs(path[0].start - path[-1].end) < 1e-3:
        seq.append(_encode_cmd("Z", 0.0, 0.0))
    
    if len(seq) > MAX_SEQ_LEN:
        return None
    
    # Pad
    while len(seq) < MAX_SEQ_LEN:
        seq.append(torch.zeros(NUM_COMMANDS + COORD_DIM))
    
    return torch.stack(seq)  # [MAX_SEQ_LEN, 6]


def _encode_cmd(cmd: str, x: float, y: float) -> Tensor:
    cmd_idx = {"M": 0, "L": 1, "C": 2, "Z": 3}[cmd]
    onehot = torch.zeros(NUM_COMMANDS)
    onehot[cmd_idx] = 1.0
    x_norm = max(0.0, min(1.0, x / 24.0))
    y_norm = max(0.0, min(1.0, y / 24.0))
    return torch.cat([onehot, torch.tensor([x_norm, y_norm])])


def continuous_to_path(seq: Tensor) -> str | None:
    """Decode continuous tensor back to SVG path string.
    
    Skips padded positions (all-zero vectors).
    C commands consume 3 positions (control1, control2, end).
    """
    parts = []
    i = 0
    seq_list = seq.tolist()
    
    while i < len(seq_list):
        pos = torch.tensor(seq_list[i])
        # Skip padding: all zeros
        if pos.abs().max().item() < 1e-6:
            break
        
        cmd_logits = pos[:NUM_COMMANDS]
        cmd_idx = int(cmd_logits.argmax().item())
        cmd = ["M", "L", "C", "Z"][cmd_idx]
        x, y = pos[NUM_COMMANDS].item() * 24.0, pos[NUM_COMMANDS + 1].item() * 24.0
        
        if cmd == "Z":
            parts.append("Z")
            i += 1
        elif cmd == "M":
            parts.append(f"M {x:.2f},{y:.2f}")
            i += 1
        elif cmd == "L":
            parts.append(f"L {x:.2f},{y:.2f}")
            i += 1
        elif cmd == "C":
            # Need 3 positions for a C: control1, control2, end
            if i + 2 < len(seq_list):
                pos1 = torch.tensor(seq_list[i])
                pos2 = torch.tensor(seq_list[i + 1])
                pos3 = torch.tensor(seq_list[i + 2])
                c1x, c1y = pos1[NUM_COMMANDS].item() * 24.0, pos1[NUM_COMMANDS + 1].item() * 24.0
                c2x, c2y = pos2[NUM_COMMANDS].item() * 24.0, pos2[NUM_COMMANDS + 1].item() * 24.0
                ex, ey = pos3[NUM_COMMANDS].item() * 24.0, pos3[NUM_COMMANDS + 1].item() * 24.0
                parts.append(f"C {c1x:.2f},{c1y:.2f} {c2x:.2f},{c2y:.2f} {ex:.2f},{ey:.2f}")
                i += 3
            else:
                # Not enough points for C, treat as L
                parts.append(f"L {x:.2f},{y:.2f}")
                i += 1
    
    path_str = " ".join(parts)
    if not path_str.startswith("M") and "M" in path_str:
        path_str = path_str[path_str.index("M"):]
    elif not path_str.startswith("M"):
        path_str = "M 12,12 " + path_str
    
    return path_str
