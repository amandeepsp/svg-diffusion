"""SVG path tokenizer — continuous coordinate version.

Maps SVG paths to structured continuous sequences:
  Each position: [command_onehot(4), x_norm, y_norm]

Commands: M=0, L=1, C=2, Z=3
Coordinates: re-centered to [-1, 1] from a 24x24 viewBox
  (matches N(0,1) noise scale used during diffusion)

Padding rows are all zeros; real M(0,0) -> coords (-1,-1) so cmd-onehot
disambiguates padding from valid commands.
"""

from __future__ import annotations

import torch
from svgpathtools import Arc, CubicBezier, Line, parse_path, QuadraticBezier
from torch import Tensor

MAX_SEQ_LEN = 256
NUM_COMMANDS = 4  # M, L, C, Z
COORD_DIM = 2  # x, y
TOKEN_DIM = NUM_COMMANDS + COORD_DIM  # 6
VIEWBOX = 24.0

CMD_MAP = {"M": 0, "L": 1, "C": 2, "Z": 3}
CMD_NAMES = ["M", "L", "C", "Z"]


def _norm(v: float) -> float:
    """Map [0, VIEWBOX] -> [-1, 1] with clamp."""
    n = 2.0 * (v / VIEWBOX) - 1.0
    return max(-1.0, min(1.0, n))


def _denorm(v: float) -> float:
    """Map [-1, 1] -> [0, VIEWBOX]."""
    return (v + 1.0) * 0.5 * VIEWBOX


def path_to_continuous(d: str) -> Tensor | None:
    """Convert SVG path string to a continuous [MAX_SEQ_LEN, 6] tensor.

    Returns None if the path is empty, contains unsupported segments,
    or exceeds MAX_SEQ_LEN positions.
    """
    try:
        path = parse_path(d)
    except Exception:
        return None

    if len(path) == 0:
        return None

    seq: list[Tensor] = []
    prev_end = path[0].start
    seq.append(_encode_cmd("M", prev_end.real, prev_end.imag))

    for seg in path:
        # Subpath break: insert an explicit M at the segment's start.
        if abs(seg.start - prev_end) > 1e-3 and len(seq) > 1:
            seq.append(_encode_cmd("M", seg.start.real, seg.start.imag))

        if isinstance(seg, Line):
            seq.append(_encode_cmd("L", seg.end.real, seg.end.imag))
        elif isinstance(seg, CubicBezier):
            seq.append(_encode_cmd("C", seg.control1.real, seg.control1.imag))
            seq.append(_encode_cmd("C", seg.control2.real, seg.control2.imag))
            seq.append(_encode_cmd("C", seg.end.real, seg.end.imag))
        elif isinstance(seg, QuadraticBezier):
            p0, p1, p2 = seg.start, seg.control, seg.end
            c1 = p0 + 2 / 3 * (p1 - p0)
            c2 = p2 + 2 / 3 * (p1 - p2)
            seq.append(_encode_cmd("C", c1.real, c1.imag))
            seq.append(_encode_cmd("C", c2.real, c2.imag))
            seq.append(_encode_cmd("C", p2.real, p2.imag))
        elif isinstance(seg, Arc):
            # Arcs aren't representable in our 4-command vocabulary; skip the
            # whole path so we don't silently distort it.
            return None
        else:
            return None

        prev_end = seg.end

    if abs(path[0].start - path[-1].end) < 1e-3:
        # Z's coords are unused at decode time — store the close-point so the
        # row isn't all-zeros (which would collide with padding sentinel).
        seq.append(_encode_cmd("Z", path[-1].end.real, path[-1].end.imag))

    if len(seq) > MAX_SEQ_LEN:
        return None

    while len(seq) < MAX_SEQ_LEN:
        seq.append(torch.zeros(TOKEN_DIM))

    return torch.stack(seq)


def _encode_cmd(cmd: str, x: float, y: float) -> Tensor:
    cmd_idx = CMD_MAP[cmd]
    onehot = torch.zeros(NUM_COMMANDS)
    onehot[cmd_idx] = 1.0
    return torch.cat([onehot, torch.tensor([_norm(x), _norm(y)])])


def is_padding_row(row: Tensor, threshold: float = 1e-4) -> bool:
    """A row is padding iff its command-onehot channel is ~zero.

    Coords alone can't be used (a real `M (12,12)` row decodes to coord 0
    after re-centering, identical to padding's coord part).
    """
    return row[:NUM_COMMANDS].abs().max().item() < threshold


def continuous_to_path(seq: Tensor) -> str | None:
    """Decode a [seq_len, 6] tensor back to an SVG path-d string."""
    parts: list[str] = []
    i = 0
    rows = [torch.as_tensor(r) for r in seq.tolist()]
    n = len(rows)

    while i < n:
        row = rows[i]
        if is_padding_row(row):
            break

        cmd_idx = int(row[:NUM_COMMANDS].argmax().item())
        cmd = CMD_NAMES[cmd_idx]
        x = _denorm(row[NUM_COMMANDS].item())
        y = _denorm(row[NUM_COMMANDS + 1].item())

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
            # A C consumes three contiguous rows (c1, c2, end).
            if i + 2 < n and not is_padding_row(rows[i + 1]) and not is_padding_row(rows[i + 2]):
                r1, r2, r3 = rows[i], rows[i + 1], rows[i + 2]
                c1x, c1y = _denorm(r1[NUM_COMMANDS].item()), _denorm(r1[NUM_COMMANDS + 1].item())
                c2x, c2y = _denorm(r2[NUM_COMMANDS].item()), _denorm(r2[NUM_COMMANDS + 1].item())
                ex, ey = _denorm(r3[NUM_COMMANDS].item()), _denorm(r3[NUM_COMMANDS + 1].item())
                parts.append(f"C {c1x:.2f},{c1y:.2f} {c2x:.2f},{c2y:.2f} {ex:.2f},{ey:.2f}")
                i += 3
            else:
                # Degenerate C: a cubic needs three contiguous control rows but
                # we hit padding before the third. Don't fabricate an L to hide
                # it — the model output is malformed here. Skip the row and let
                # the score reflect reality.
                i += 1

    if not parts:
        return None

    path_str = " ".join(parts)
    if not path_str.startswith("M"):
        if "M" in path_str:
            path_str = path_str[path_str.index("M"):]
        else:
            return None
    return path_str
