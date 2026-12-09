"""Small evaluation helpers."""
def box_iou_xyxy(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x2-x1) * max(0, y2-y1)
    area_a = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def greedy_iou_matching(predicted_boxes, ground_truth_boxes, threshold=0.5):
    """One-to-one greedy matching sorted by descending IoU."""
    candidates = []
    for pi, pbox in enumerate(predicted_boxes):
        for gi, gbox in enumerate(ground_truth_boxes):
            score = box_iou_xyxy(pbox, gbox)
            if score >= threshold:
                candidates.append((score, pi, gi))
    candidates.sort(reverse=True)
    used_p, used_g, matches = set(), set(), []
    for score, pi, gi in candidates:
        if pi not in used_p and gi not in used_g:
            used_p.add(pi); used_g.add(gi)
            matches.append({"prediction_index": pi, "ground_truth_index": gi, "iou": score})
    return matches
