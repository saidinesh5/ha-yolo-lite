"""Area of Interest (ROI) parsing, point-in-ROI filtering, and crop bounding box helpers."""
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class RegionOfInterest:
    """
    Normalized [0.0 .. 1.0] Region of Interest.
    Supports either a rectangle (4-point polygon) or arbitrary N-point polygon.
    """

    points: tuple[tuple[float, float], ...]
    is_full_frame: bool = False

    def bounding_rect(self) -> tuple[float, float, float, float]:
        xs = [p[0] for p in self.points]
        ys = [p[1] for p in self.points]
        return (min(xs), min(ys), max(xs), max(ys))

    def contains_point(self, x: float, y: float) -> bool:
        if self.is_full_frame:
            return True
        # Ray-casting point-in-polygon algorithm
        inside = False
        pts = self.points
        n = len(pts)
        j = n - 1
        for i in range(n):
            xi, yi = pts[i]
            xj, yj = pts[j]
            intersects = ((yi > y) != (yj > y)) and (
                x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-12) + xi
            )
            if intersects:
                inside = not inside
            j = i
        return inside

    def contains_box(self, x1: float, y1: float, x2: float, y2: float) -> bool:
        """
        Return True if the detection's bottom-center OR center lies inside the ROI.
        Checking bottom-center matches where a person's feet or vehicle's tires sit.
        """
        if self.is_full_frame:
            return True
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        return self.contains_point(cx, y2) or self.contains_point(cx, cy)


FULL_FRAME_ROI = RegionOfInterest(
    points=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
    is_full_frame=True,
)


def _clamp01(val: float) -> float:
    return max(0.0, min(1.0, val))


def parse_roi(spec: Optional[str]) -> RegionOfInterest:
    """
    Parse a normalized ROI string:
      - Empty / None -> full frame
      - Rectangle: "x1, y1, x2, y2"  (e.g. "0.1, 0.25, 0.9, 1.0")
      - Polygon:   "x1,y1; x2,y2; x3,y3; x4,y4"
    """
    text = (spec or "").strip()
    if not text:
        return FULL_FRAME_ROI

    if ";" in text:
        pts: list[tuple[float, float]] = []
        for token in text.split(";"):
            token = token.strip()
            if not token:
                continue
            parts = [p.strip() for p in token.split(",")]
            if len(parts) != 2:
                raise ValueError(f"Invalid polygon point '{token}' (expected 'x,y')")
            pts.append((_clamp01(float(parts[0])), _clamp01(float(parts[1]))))
        if len(pts) < 3:
            raise ValueError("Polygon ROI requires at least 3 points")
        return RegionOfInterest(points=tuple(pts), is_full_frame=False)

    parts = [p.strip() for p in text.split(",") if p.strip()]
    if len(parts) != 4:
        raise ValueError(
            "Rectangle ROI must have 4 comma-separated values: 'x1, y1, x2, y2' (0.0 to 1.0)"
        )
    x1, y1, x2, y2 = (_clamp01(float(v)) for v in parts)
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Rectangle ROI requires x2 > x1 and y2 > y1")
    if x1 == 0.0 and y1 == 0.0 and x2 == 1.0 and y2 == 1.0:
        return FULL_FRAME_ROI
    return RegionOfInterest(
        points=((x1, y1), (x2, y1), (x2, y2), (x1, y2)),
        is_full_frame=False,
    )
