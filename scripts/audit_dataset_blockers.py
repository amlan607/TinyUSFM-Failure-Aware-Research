"""Read-only local eligibility evidence, separate from training and approved manifests.

Outputs contain expert masks and must stay in the ignored, private reports directory.
Visual decisions are recorded separately; this program never certifies eligibility.
"""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.project_root.resolve(strict=True)
    out = (root / args.output).resolve()
    if not out.is_relative_to(root / "reports"):
        raise ValueError("Private outputs must stay under reports/")
    out.mkdir(parents=True, exist_ok=False)
    bus = root / "data/raw/BUS-UCLM Breast ultrasound lesion segmentation dataset/BUS-UCLM"
    with (bus / "INFO.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter=";"))
    selected = [row for row in rows if row["Doppler"] == "Yes"]
    ambiguous = [row for row in rows if row["Doppler"] not in {"Yes", "No"}]
    records = []
    for row in selected + ambiguous:
        ip, mp = bus / "images" / row["Image"], bus / "masks" / row["Image"]
        with Image.open(ip) as image, Image.open(mp) as mask:
            labels = np.array(mask)
            foreground = np.any(labels != 0, axis=-1)
            yy, xx = np.where(foreground)
            records.append(
                {
                    **row,
                    "patient_prefix": row["Image"].split("_")[0],
                    "image_sha256": sha(ip),
                    "mask_sha256": sha(mp),
                    "image_mode": image.mode,
                    "mask_mode": mask.mode,
                    "image_size_wh": list(image.size),
                    "mask_size_wh": list(mask.size),
                    "native_geometry_matches": image.size == mask.size,
                    "foreground_pixels": int(foreground.sum()),
                    "mask_bbox_xyxy_exclusive": None
                    if not len(xx)
                    else [int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1)],
                }
            )
    # Native-grid raw view and separate mask-outline overlay; no registration repair.
    for start in range(0, len(records), 2):
        canvas = Image.new("RGB", (1712, 1328), "white")
        draw = ImageDraw.Draw(canvas)
        draw.text(
            (8, 4),
            "PRE-SPLIT QC ONLY / LEFT RAW / RIGHT YELLOW=EXPERT MASK EDGE / NOT PREDICTIONS",
            fill="black",
        )
        for offset, record in enumerate(records[start : start + 2]):
            y = 26 + offset * 651
            name = record["Image"]
            draw.text(
                (8, y),
                f"{name} Doppler={record['Doppler']} Marks={record['Marks']} actual WH={record['image_size_wh']} mask WH={record['mask_size_wh']}",
                fill="black",
            )
            with (
                Image.open(bus / "images" / name) as image,
                Image.open(bus / "masks" / name) as mask,
            ):
                raw = image.convert("RGB")
                canvas.paste(raw, (0, y + 22))
                if image.size == mask.size:
                    binary = Image.fromarray(np.uint8(np.any(np.array(mask) != 0, axis=-1)) * 255)
                    eroded = binary.filter(ImageFilter.MinFilter(3))
                    edge = np.array(binary) != np.array(eroded)
                    overlay = np.array(raw)
                    overlay[edge] = (255, 255, 0)
                    canvas.paste(Image.fromarray(overlay), (856, y + 22))
                else:
                    draw.text(
                        (870, y + 45),
                        "UNALIGNED: mask shown on its own native grid; NO resize/repair",
                        fill="red",
                    )
                    canvas.paste(mask.convert("RGB"), (856, y + 60))
        canvas.save(out / f"bus_review_{start // 2 + 1:02d}.png")
    mismatches = []
    for row in rows:
        ip, mp = bus / "images" / row["Image"], bus / "masks" / row["Image"]
        with Image.open(ip) as image, Image.open(mp) as mask:
            if image.size != mask.size:
                mismatches.append(
                    {
                        "image": row["Image"],
                        "image_size_wh": list(image.size),
                        "mask_size_wh": list(mask.size),
                        "mode": image.mode,
                        "png_metadata": {k: str(v) for k, v in image.info.items()},
                        "image_sha256": sha(ip),
                        "mask_sha256": sha(mp),
                    }
                )
    mm_metadata = {}
    for name in ("OTU_2d", "OTU_3d"):
        directory = root / "data/raw" / name
        images = sorted((directory / "images").glob("*.JPG"))
        info = Counter()
        for path in images:
            with Image.open(path) as image:
                info.update(image.info.keys())
        # Only key names/counts are recorded. No incidental metadata identifiers copied.
        mm_metadata[name] = {
            "non_image_annotation_files": [
                p.relative_to(directory).as_posix()
                for p in directory.rglob("*")
                if p.is_file() and "images" not in p.parts and "annotations" not in p.parts
            ],
            "image_metadata_key_counts": dict(info),
        }
    payload = {
        "artifact_type": "pre_split_dataset_eligibility_evidence",
        "training_performed": False,
        "modality_review_is_expert_certification": False,
        "bus_doppler_yes": len(selected),
        "bus_doppler_yes_patients": len(
            {r["patient_prefix"] for r in records if r["Doppler"] == "Yes"}
        ),
        "bus_records": records,
        "dimension_mismatches": mismatches,
        "mmotu_metadata_inventory": mm_metadata,
        "source_hashes": {
            p.relative_to(root).as_posix(): sha(p) for p in sorted((root / "src").rglob("*.py"))
        },
        "proposal_path": "docs/Final_Report_3.pdf",
        "proposal_sha256": sha(root / "docs/Final_Report_3.pdf"),
    }
    (out / "local_evidence.json").write_text(
        json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8"
    )
    print(
        json.dumps({"output": str(out), "DopplerYes": len(selected), "mismatches": len(mismatches)})
    )


if __name__ == "__main__":
    main()
