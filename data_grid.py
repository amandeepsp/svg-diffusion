"""Generate HTML grid of real dataset samples."""

from __future__ import annotations

from pathlib import Path

from datasets import load_dataset

def generate_data_grid(n: int = 16, out_file: str = "data_grid.html") -> None:
    ds = load_dataset("starvector/svg-icons-simple", split="train")
    
    samples = []
    for i, ex in enumerate(ds):
        if i >= n:
            break
        samples.append((ex["Filename"], ex["Svg"]))
    
    cells = []
    for fname, svg in samples:
        # Extract viewBox or add one
        if 'viewBox' not in svg:
            svg = svg.replace('<svg', '<svg viewBox="0 0 24 24"')
        cells.append(f'<div class="cell">{svg}<div class="label">{fname}</div></div>')
    
    html = f"""<!DOCTYPE html>
<html>
<head>
<style>
  body {{ font-family: sans-serif; padding: 20px; background: #f5f5f5; }}
  h2 {{ text-align: center; margin-bottom: 20px; }}
  .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; max-width: 900px; margin: 0 auto; }}
  .cell {{ background: white; border: 1px solid #ddd; padding: 10px; text-align: center; }}
  .cell svg {{ width: 100%; height: auto; display: block; }}
  .label {{ font-size: 12px; color: #666; margin-top: 5px; }}
</style>
</head>
<body>
<h2>Real Dataset Samples (starvector/svg-icons-simple)</h2>
<div class="grid">
{chr(10).join(cells)}
</div>
</body>
</html>"""
    
    Path(out_file).write_text(html)
    print(f"Generated {out_file} with {n} real samples")


if __name__ == "__main__":
    generate_data_grid()
