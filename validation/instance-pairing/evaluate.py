"""Compare candidate-only association by image order, Molmo2-ER, and table geometry."""

import argparse
from collections import Counter
from itertools import combinations, permutations
import json
from pathlib import Path
import re
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pyrualean.openvl_geometry import calibrated_view

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "static-grounding"))
from structured import center_on_table

CAMERAS = ("cam_head", "cam_right_wrist")
MAX_DISTANCE_M = .075
MIN_MARGIN_M = .020
METHODS = ("left_to_right", "molmo", "table")


def load_masks(folder):
    with np.load(folder / "candidates.npz") as source:
        masks = []
        for prefix, camera, seed in zip(("H", "W"), CAMERAS, (17, 51), strict=True):
            items = source[camera]
            order = np.random.default_rng(seed + int(folder.name[:2])).permutation(len(items))
            masks.append({f"{prefix}{i}": items[j] for i, j in enumerate(order, 1)})
    return masks


def left_to_right(head, wrist):
    head_order, wrist_order = [
        sorted(masks, key=lambda key: np.median(np.nonzero(masks[key])[1]))
        for masks in (head, wrist)
    ]
    return dict(zip(head_order, wrist_order))


def table_match(head, wrist, views):
    head_xy, wrist_xy = [
        {key: center_on_table(mask, view) for key, mask in masks.items()}
        for masks, view in zip((head, wrist), views, strict=True)
    ]
    distances = {
        (h, w): float(np.linalg.norm(a - b))
        for h, a in head_xy.items() for w, b in wrist_xy.items()
        if a is not None and b is not None
    }
    assignments = [(0., ())]
    for size in range(1, min(len(head), len(wrist)) + 1):
        for heads in combinations(head, size):
            for wrists in permutations(wrist, size):
                pairs = tuple(zip(heads, wrists, strict=True))
                if all(distances.get(pair, np.inf) < MAX_DISTANCE_M for pair in pairs):
                    score = sum(MAX_DISTANCE_M - distances[pair] for pair in pairs)
                    assignments.append((score, pairs))
    best_score, best_pairs = max(assignments, key=lambda item: item[0])
    accepted = {}
    for pair in best_pairs:
        competing_score = max(score for score, pairs in assignments if pair not in pairs)
        if best_score - competing_score >= MIN_MARGIN_M:
            accepted[pair[0]] = pair[1]
    return accepted, {f"{h}:{w}": d for (h, w), d in distances.items()}


def overlay(path, masks):
    with Image.open(path) as source:
        image = source.convert("RGB")
    pixels = np.array(image)
    positions = {}
    for label, mask in masks.items():
        contour = mask & ~cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        pixels[contour] = (255, 230, 60)
        distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
        row, col = np.unravel_index(distance.argmax(), mask.shape)
        positions[label] = (int(col), int(row))
    image = Image.fromarray(pixels)
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 20)
    for label, xy in positions.items():
        left, top, right, bottom = draw.textbbox(xy, label, font=font, anchor="mm")
        draw.rectangle((left - 3, top - 2, right + 3, bottom + 2), fill="black")
        draw.text(xy, label, fill=(255, 230, 60), font=font, anchor="mm")
    return image


def parse_molmo(text, head, wrist):
    blocks = re.findall(r"\{[^{}]*\}", text)
    if len(blocks) != 1:
        return {}, None
    try:
        pairs = json.loads(blocks[0], object_pairs_hook=list)
    except json.JSONDecodeError:
        return {}, None
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)) or not set(keys) <= set(head):
        return {}, None
    values = [value for _, value in pairs if value is not None]
    if any(not isinstance(value, str) or value not in wrist for value in values):
        return {}, None
    if len(set(values)) != len(values):
        return {}, None
    return {key: value for key, value in pairs if value is not None}, sorted(set(head) - set(keys))


class Molmo:
    def __init__(self, weights):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(
            weights, local_files_only=True, trust_remote_code=True
        )
        self.model = AutoModelForImageTextToText.from_pretrained(
            weights, local_files_only=True, trust_remote_code=True,
            dtype=torch.bfloat16, device_map={"": "cuda:0"},
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                llm_int8_skip_modules=["model.vision_backbone", "lm_head"],
                bnb_4bit_compute_dtype=torch.bfloat16,
            ),
        ).eval()

    def predict(self, images, head, wrist):
        prompt = (
            "These two images are simultaneous views of the same stationary tabletop. "
            f"Image 1 has outlined mug candidates {', '.join(head) or 'none'}. "
            f"Image 2 has outlined mug candidates {', '.join(wrist) or 'none'}. "
            "Identify which outlined candidates are the same physical mug. Each Image 2 "
            "label may be used only once. An unlabelled mug is not a candidate. "
            "Return only one JSON object with each Image 1 label as a key. Its value is "
            "the corresponding Image 2 label as a string, or null if there is no matching "
            "label or you cannot tell."
        )
        message = [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            *[{"type": "image", "image": image} for image in images],
        ]}]
        inputs = self.processor.apply_chat_template(
            message, tokenize=True, add_generation_prompt=True, return_tensors="pt",
            return_dict=True,
        )
        inputs = {key: value.to("cuda:0") if self.torch.is_tensor(value) else value
                  for key, value in inputs.items()}
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=80, do_sample=False)
        return self.processor.tokenizer.decode(
            output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )


def wrist_variants(folder, wrist):
    yield folder.name, wrist
    if folder.name.endswith("-clean") and len(wrist) == 2:
        for removed in wrist:
            yield f"{folder.name[:2]}-drop-{removed}", {
                key: mask for key, mask in wrist.items() if key != removed
            }


def predict_dataset(root, weights):
    predictions = root / "predictions"
    predictions.mkdir(exist_ok=True)
    model = None
    for folder in sorted(root.glob("??-*")):
        head, wrist = load_masks(folder)
        metadata = json.loads((folder / "cameras.json").read_text())
        views = [calibrated_view(metadata[camera]) for camera in CAMERAS]
        for name, supplied_wrist in wrist_variants(folder, wrist):
            destination = predictions / f"{name}.json"
            if destination.exists():
                continue
            images = [overlay(folder / f"{camera}.png", masks)
                      for camera, masks in zip(CAMERAS, (head, supplied_wrist), strict=True)]
            if model is None:
                model = Molmo(weights)
            raw = model.predict(images, head, supplied_wrist)
            molmo, _ = parse_molmo(raw, head, supplied_wrist)
            table, distances = table_match(head, supplied_wrist, views)
            result = {
                "source": folder.name, "wrist_labels": list(supplied_wrist),
                "pairs": {"left_to_right": left_to_right(head, supplied_wrist),
                          "table": table},
                "molmo_raw": raw, "distances_m": distances,
            }
            destination.write_text(json.dumps(result, indent=2) + "\n")
            print(name, {**result["pairs"], "molmo": molmo}, flush=True)


def assign_ids(masks, truth):
    assignments = {}
    for key, mask in masks.items():
        ids = truth[mask]
        winners = [i for i in (0, 1) if (ids == i).sum() > len(ids) / 2]
        assignments[key] = winners[0] if winners else None
    return assignments


def score_dataset(root):
    expected = {
        name for folder in root.glob("??-*")
        for name, _ in wrist_variants(folder, load_masks(folder)[1])
    }
    predictions = sorted((root / "predictions").glob("*.json"))
    actual = {path.stem for path in predictions}
    if not expected or expected != actual:
        raise ValueError(f"Prediction coverage mismatch: missing {sorted(expected - actual)}, "
                         f"extra {sorted(actual - expected)}")
    rows = []
    invalid = []
    omitted = {}
    empty_heads = []
    for path in predictions:
        result = json.loads(path.read_text())
        folder = root / result["source"]
        head, wrist = load_masks(folder)
        wrist = {key: wrist[key] for key in result["wrist_labels"]}
        molmo, missing_keys = parse_molmo(result["molmo_raw"], head, wrist)
        if missing_keys is None:
            invalid.append(path.stem)
        elif missing_keys:
            omitted[path.stem] = missing_keys
        if not head:
            empty_heads.append(path.stem)
        with np.load(folder / "assessor.npz") as truth, np.load(
            root / f"{folder.name[:2]}-clean" / "assessor.npz"
        ) as clean:
            h_ids, w_ids = [assign_ids(masks, truth[camera]) for masks, camera in
                            zip((head, wrist), CAMERAS, strict=True)]
            wrist_image = truth[CAMERAS[1]]
            base_pixels = truth[f"{CAMERAS[1]}_bottom_pixels"]
            clean_pixels = clean[f"{CAMERAS[1]}_bottom_pixels"]
        condition = "drop" if "-drop-" in path.stem else folder.name.split("-")[1]
        reversed_order = False
        if len(head) == len(wrist) == 2 and set(h_ids.values()) == set(w_ids.values()) == {0, 1}:
            reversed_order = all(h_ids[h] != w_ids[w] for h, w in left_to_right(head, wrist).items())
        for label, instance in h_ids.items():
            counterpart = instance is not None and instance in w_ids.values()
            groups = ["all", condition]
            if reversed_order:
                groups.append(f"{condition}_reversed_order")
            if instance is None:
                groups.append("invalid_head_candidate")
            else:
                base_hidden = (
                    condition == "occluded" and clean_pixels[instance] >= 5
                    and base_pixels[instance] <= .10 * clean_pixels[instance]
                )
                visible = bool((wrist_image == instance).any())
                if base_hidden and visible:
                    groups.append("wrist_base_occluded")
                    if counterpart:
                        groups.append("wrist_base_occluded_with_candidate")
                if not counterpart and visible:
                    if condition == "drop":
                        groups.append("wrist_missing_visible_injected")
                    else:
                        groups.append("wrist_missing_visible_sam3")
                        if wrist:
                            groups.append("wrist_missing_visible_sam3_with_other_candidate")
                if condition == "clean" and counterpart and base_pixels[instance] >= 5:
                    groups.append("clean_base_visible_with_candidate")
            outcomes = {}
            for method, matching in {**result["pairs"], "molmo": molmo}.items():
                selected = matching.get(label)
                outcomes[method] = (
                    "unmatched" if selected is None else
                    "correct" if instance is not None and w_ids[selected] == instance else "wrong"
                )
            rows.append({
                "case": path.stem, "head": label, "instance": instance,
                "wrist_instance_ids": w_ids, "wrist_counterpart_present": counterpart,
                "wrist_base_pixels": int(base_pixels[instance]) if instance is not None else None,
                "groups": groups, "outcomes": outcomes,
            })
    groups = sorted({group for row in rows for group in row["groups"]})
    summary = {}
    for group in groups:
        subset = [row for row in rows if group in row["groups"]]
        totals = {}
        for method in METHODS:
            counts = Counter(row["outcomes"][method] for row in subset)
            totals[method] = {outcome: counts[outcome]
                              for outcome in ("correct", "wrong", "unmatched")}
        summary[group] = {
            "head_candidates": len(subset),
            "cases": len({row["case"] for row in subset}),
            "methods": totals,
        }
    output = {
        "cases": len(predictions),
        "invalid_molmo_responses": invalid, "molmo_responses_with_omissions": omitted,
        "cases_without_head_candidates": empty_heads, "summary": summary, "rows": rows,
    }
    (root / "results.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"invalid_molmo_responses": invalid, "summary": summary}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "score"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--weights", default="assets/multiview/molmo2-er")
    args = parser.parse_args()
    if args.stage == "predict":
        predict_dataset(args.root, args.weights)
    else:
        score_dataset(args.root)
