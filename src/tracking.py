"""One-to-one bounding-box matching between consecutive camera frames."""


def intersection_over_union(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    intersection = max(0, min(ax+aw, bx+bw)-max(ax, bx)) * max(0, min(ay+ah, by+bh)-max(ay, by))
    union = aw*ah + bw*bh - intersection
    return intersection / union if union > 0 else 0.0


class FaceTracker:
    """Maintain short-lived track IDs; unmatched faces start with fresh state."""

    def __init__(self, min_iou=0.3):
        if not 0 < min_iou <= 1:
            raise ValueError("min_iou must be in (0, 1]")
        self.min_iou = min_iou
        self.boxes = {}
        self.next_id = 0

    def update(self, faces):
        faces = [tuple(map(int, box)) for box in faces]
        candidates = sorted(
            ((intersection_over_union(old, box), track_id, i)
             for track_id, old in self.boxes.items() for i, box in enumerate(faces)),
            reverse=True,
        )
        assigned = {}
        used_tracks = set()
        for score, track_id, i in candidates:
            if score < self.min_iou:
                break
            if track_id not in used_tracks and i not in assigned:
                assigned[i] = track_id
                used_tracks.add(track_id)
        for i in range(len(faces)):
            if i not in assigned:
                assigned[i] = self.next_id
                self.next_id += 1
        self.boxes = {assigned[i]: box for i, box in enumerate(faces)}
        return [(assigned[i], box) for i, box in enumerate(faces)]
