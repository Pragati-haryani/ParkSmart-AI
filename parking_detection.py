# ============================================================
# PARKSMART AI - FINAL AUTOMATIC PARKING DETECTION
# ============================================================
# YOLO detects available and occupied spaces.
# OpenCV removes overlapping boxes and draws the results.
# Gap analysis proposes missing spaces, but does not guess occupancy.

import cv2
import numpy as np
from PIL import Image


# 1. Calculate overlap between two rectangular bounding boxes
def overlap(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x2-x1) * max(0, y2-y1)
    area_a = (a[2]-a[0]) * (a[3]-a[1])
    area_b = (b[2]-b[0]) * (b[3]-b[1])
    return intersection / max(1, area_a + area_b - intersection)


# 2. Detect parking spaces in the full image and overlapping tiles
def detect_spaces(image, detector, high_detail=True):
    image = np.asarray(image.convert("RGB"))
    height, width = image.shape[:2]
    regions = [(0, 0, width, height, 1920)]

    # Overlapping tiles make small, distant spaces easier to detect.
    if high_detail:
        tw, th = round(width * .62), round(height * .62)
        for y in sorted({0, height-th}):
            for x in sorted({0, width-tw}):
                regions.append((x, y, x+tw, y+th, 1280))

    boxes, scores, labels = [], [], []
    classes = {"space-empty": "Available", "space-occupied": "Occupied"}

    for left, top, right, bottom, size in regions:
        tile = image[top:bottom, left:right]
        prediction = detector.predict(
            source=Image.fromarray(tile), imgsz=size,
            conf=.25, max_det=1000, verbose=False
        )[0]

        for box, score, class_id in zip(
            prediction.boxes.xyxy.cpu().numpy(),
            prediction.boxes.conf.cpu().numpy(),
            prediction.boxes.cls.cpu().numpy()
        ):
            name = prediction.names[int(class_id)]
            if name not in classes:
                continue
            x1, y1, x2, y2 = map(float, box)
            # Ignore boxes cut off by an internal tile boundary.
            if ((left > 0 and x1 < 3) or
                (top > 0 and y1 < 3) or
                (right < width and x2 > right-left-3) or
                (bottom < height and y2 > bottom-top-3)):
                continue
            x1, y1 = max(0, round(x1+left)), max(0, round(y1+top))
            x2, y2 = min(width, round(x2+left)), min(height, round(y2+top))
            if x2 <= x1 or y2 <= y1:
                continue
            boxes.append([x1, y1, x2-x1, y2-y1])
            scores.append(float(score))
            labels.append(classes[name])

    if not boxes:
        return []

    # Remove duplicate boxes from overlapping regions.
    indices = cv2.dnn.NMSBoxes(boxes, scores, .25, .50)
    detections = []
    for i in np.asarray(indices).reshape(-1):
        x, y, w, h = boxes[int(i)]
        detections.append({
            "box": [x, y, x+w, y+h],
            "status": labels[int(i)],
            "score": scores[int(i)],
            "source": "YOLO"
        })
    return detections


# 3. Find possible missing spaces between detected slots
def find_gaps(detections, image_shape):
    height, width = image_shape[:2]
    existing = [d["box"] for d in detections]
    candidates = []

    # Vertical spaces form horizontal rows; horizontal spaces form columns.
    for axis in (0, 1):
        rows = []
        slots = []
        for box in existing:
            x1, y1, x2, y2 = box
            w, h = x2-x1, y2-y1
            if axis == 0 and h < w:
                continue
            if axis == 1 and w <= h:
                continue
            center = np.array([(x1+x2)/2, (y1+y2)/2])
            size = np.array([w, h])
            slots.append((center, size))

        other = 1-axis
        # Group similar-size boxes in aligned rows.
        for center, size in sorted(slots, key=lambda s: s[0][other]):
            possible = []
            for row in rows:
                rc = np.median([s[0] for s in row], axis=0)
                rs = np.median([s[1] for s in row], axis=0)
                ratio = size / rs
                distance = abs(center[other]-rc[other])
                if distance <= .35*min(size[other], rs[other]) and np.all((ratio >= .65) & (ratio <= 1.55)):
                    possible.append((distance, row))
            if possible:
                min(possible, key=lambda p: p[0])[1].append((center, size))
            else:
                rows.append([(center, size)])

        for row in rows:
            if len(row) < 3:
                continue
            row.sort(key=lambda s: s[0][axis])
            typical_size = float(np.median([s[1][axis] for s in row]))
            distances = np.diff([s[0][axis] for s in row])
            # Estimate pitch from normal adjacent spaces in that row.
            normal = distances[(distances >= .72*typical_size) &
                               (distances <= 1.45*typical_size)]
            if len(normal) == 0:
                continue
            pitch = float(np.median(normal))
            for (a, sa), (b, sb) in zip(row, row[1:]):
                distance = b[axis]-a[axis]
                steps = int(round(distance / pitch))
                # Only propose bounded gaps of 1 to 4 spaces.
                if not 2 <= steps <= 5 or abs(distance/steps-pitch) > .18*pitch:
                    continue
                if np.any(np.maximum(sa,sb)/np.minimum(sa,sb) > 1.5):
                    continue
                for k in range(1, steps):
                    fraction = k / steps
                    center = a + (b-a)*fraction
                    size = sa + (sb-sa)*fraction
                    size[axis] = min(size[axis], distance/steps*.96)
                    x1, y1 = np.rint(center-size/2).astype(int)
                    x2, y2 = np.rint(center+size/2).astype(int)
                    box = [int(x1), int(y1), int(x2), int(y2)]
                    if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
                        continue
                    if any(overlap(box, old) > .15 for old in existing + candidates):
                        continue
                    candidates.append(box)

    # A geometrical gap may be a space, island or walkway.
    # Never label the candidate as available without visual evidence.
    return [{"box": b, "status": "Uncertain", "score": None,
             "source": "Gap analysis"} for b in candidates]


# 4. Draw predictions and calculate the parking report
def analyze_parking(image, detector, high_detail=True):
    original = np.asarray(image.convert("RGB"))
    detections = detect_spaces(image, detector, high_detail)
    gaps = find_gaps(detections, original.shape)
    all_spaces = detections + gaps
    result = original.copy()
    colors = {"Available": (0, 220, 90), "Occupied": (245, 45, 55),
              "Uncertain": (255, 210, 0)}
    thickness = max(2, round(max(original.shape[:2])/600))

    for i, item in enumerate(all_spaces, 1):
        x1, y1, x2, y2 = item["box"]
        color = colors[item["status"]]
        cv2.rectangle(result, (x1,y1), (x2,y2), color, thickness)
        item["slot"] = i

    available = sum(d["status"] == "Available" for d in detections)
    occupied = sum(d["status"] == "Occupied" for d in detections)
    return {
        "image": result, "spaces": all_spaces,
        "available": available, "occupied": occupied,
        "uncertain": len(gaps), "detected": len(detections),
        "availability": 100*available/len(detections) if detections else None
    }


# 5. Optional academic demonstration of the custom CNN
# This is a separate single-space classifier, not an auto slot detector.
# The original CNN already has a Rescaling(1./255) layer.
def classify_crop(image, cnn):
    crop = cv2.resize(np.asarray(image.convert("RGB")), (64, 64))
    score = float(np.asarray(cnn.predict(crop[None, ...], verbose=0)).ravel()[0])
    return score
