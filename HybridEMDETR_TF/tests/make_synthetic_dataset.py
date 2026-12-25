"""
Create a tiny synthetic IIG-style COCO dataset (grayscale 320x240 'infrared' frames with a soft
bright blob as a fake gas plume) so the whole pipeline can be smoke-tested without the real data.

    python tests/make_synthetic_dataset.py --out /tmp/iig_synth
Then point a config at it (see tests/smoke_test.sh).
"""
import os, json, argparse
import numpy as np
from PIL import Image


def make_split(root, name, n_scenes, per_scene, rng, start_id=0):
    images, anns = [], []
    img_id, ann_id = start_id, start_id * 10
    for s in range(n_scenes):
        scene = f"scene{s}"
        os.makedirs(os.path.join(root, "coco", "synth", scene), exist_ok=True)
        for k in range(per_scene):
            bg = rng.normal(120, 12, (240, 320)).clip(0, 255)
            n_obj = int(rng.integers(0, 3))            # includes images with NO objects
            boxes = []
            for _ in range(n_obj):
                w, h = int(rng.integers(30, 90)), int(rng.integers(30, 80))
                x, y = int(rng.integers(0, 320 - w)), int(rng.integers(0, 240 - h))
                yy, xx = np.mgrid[0:240, 0:320]
                blob = np.exp(-(((xx - x - w / 2) / (w / 2)) ** 2 + ((yy - y - h / 2) / (h / 2)) ** 2))
                bg = bg + 60 * blob
                boxes.append([x, y, w, h])
            rel = f"synth/{scene}/{scene}_{k:04d}.jpg"
            Image.fromarray(bg.clip(0, 255).astype(np.uint8)).save(os.path.join(root, "coco", rel))
            images.append({"id": img_id, "file_name": "hongwai/" + rel, "height": 240, "width": 320})
            for b in boxes:
                anns.append({"id": ann_id, "image_id": img_id, "category_id": 0, "bbox": b,
                             "area": b[2] * b[3], "iscrowd": 0})
                ann_id += 1
            img_id += 1
    return {"images": images, "annotations": anns, "categories": [{"id": 0, "name": "smoke"}]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/iig_synth")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    os.makedirs(os.path.join(a.out, "coco", "annotations"), exist_ok=True)
    train = make_split(a.out, "train", n_scenes=4, per_scene=10, rng=rng, start_id=0)
    test = make_split(a.out, "test", n_scenes=2, per_scene=6, rng=rng, start_id=1000)
    json.dump(train, open(os.path.join(a.out, "coco", "annotations", "all_train.json"), "w"))
    json.dump(test, open(os.path.join(a.out, "coco", "annotations", "all_test.json"), "w"))
    print("wrote", a.out, len(train["images"]), "train /", len(test["images"]), "test images")
