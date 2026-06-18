"""Export utilities: SideNet training format and track YAML."""

from pathlib import Path
from typing import List

# Fixed cone bounding-box dimensions and heading for synthetic data
_DX = 0.200
_DY = 0.200
_DZ = 0.300
_HEADING = 0.000
_SCORE = 1.0


def frame_to_sidenet(cones) -> str:
    """Convert PerceptionCone list to SideNet training text format.

    Output per line: x y z dx dy dz heading score class_name
    Only ground_truth and gaussian_noise cones are included (false_positive skipped).
    """
    lines = []
    for c in cones:
        if c.source == "false_positive":
            continue
        cls = "Cone_Left" if "Left" in c.side else "Cone_Right"
        lines.append(
            f"{c.x:.4f} {c.y:.4f} {c.z:.4f} "
            f"{_DX:.3f} {_DY:.3f} {_DZ:.3f} {_HEADING:.3f} {_SCORE:.1f} {cls}"
        )
    return "\n".join(lines)


def sidenet_sequence_to_dir(sequence, output_dir) -> List[Path]:
    """Write all frames of a PerceptionSequence as SideNet training files.

    Creates: output_dir/{track_name}/cloud_0.txt, cloud_1.txt, ...
    Returns list of written file paths.
    """
    output_dir = Path(output_dir) / sequence.track_name
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = []
    for frame in sequence.frames:
        fname = output_dir / f"cloud_{frame.frame_id}.txt"
        text = frame_to_sidenet(frame.cones)
        fname.write_text(text)
        paths.append(fname)
    return paths


def export_track_yaml(track_dict: dict, output_path: Path | str) -> None:
    """Write a track dict to YAML file (strips centerline to save space)."""
    import yaml
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out = {k: v for k, v in track_dict.items()}
    if "track" in out and "centerline" in out["track"]:
        out = {
            "track": {k: v for k, v in out["track"].items() if k != "centerline"}
        }
    with open(output_path, "w") as f:
        yaml.safe_dump(out, f, default_flow_style=False, allow_unicode=True)
