"""Automated scoring for generated SVG samples."""

from __future__ import annotations

import argparse
from pathlib import Path

from svgpathtools import parse_path


def score_samples(sample_dir: str) -> dict:
    """Score all SVG files in a directory."""
    sample_path = Path(sample_dir)
    svg_files = sorted(sample_path.glob("*.svg"))
    
    if not svg_files:
        print(f"No SVG files found in {sample_dir}")
        return {}
    
    total = len(svg_files)
    valid_parse = 0
    has_close = 0
    has_curve = 0
    path_lengths = []
    
    for svg_file in svg_files:
        svg_text = svg_file.read_text()
        
        # Extract path data
        import re
        path_match = re.search(r'd="([^"]*)"', svg_text)
        if not path_match:
            continue
        
        d = path_match.group(1)
        
        # Valid parse
        try:
            path_obj = parse_path(d)
            valid_parse += 1
            path_lengths.append(len(d))
        except Exception:
            continue
        
        # Has Z (closed path)
        if "Z" in d:
            has_close += 1
        
        # Has C (curve)
        if "C" in d:
            has_curve += 1
    
    results = {
        "total": total,
        "valid_parse": valid_parse,
        "valid_rate": valid_parse / total,
        "closed_rate": has_close / total,
        "curve_rate": has_curve / total,
        "avg_path_length": sum(path_lengths) / len(path_lengths) if path_lengths else 0,
    }
    
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample_dir", type=str, default="outputs/samples_v2")
    args = parser.parse_args()
    
    results = score_samples(args.sample_dir)
    
    if not results:
        return
    
    print(f"\n{'='*50}")
    print(f"SVG Sample Scoring: {args.sample_dir}")
    print(f"{'='*50}")
    print(f"Total samples:       {results['total']}")
    print(f"Valid SVG parse:     {results['valid_parse']}/{results['total']} ({results['valid_rate']:.1%})")
    print(f"Closed paths (Z):    {results['closed_rate']:.1%}")
    print(f"Contains curves (C): {results['curve_rate']:.1%}")
    print(f"Avg path length:     {results['avg_path_length']:.0f} chars")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    main()
