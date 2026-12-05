"""Distance-to-position evaluation for Galaxy cubic rails, in source units."""

from bisect import bisect_right
import math


class RailPart:
    def __init__(self, controls):
        if any(not math.isfinite(value) for point in controls for value in point):
            raise ValueError("rail controls must be finite")
        self.start, first, last, self.end = controls
        self.linear = all(abs(a - b) <= 0.1 for a, b in zip(self.start, first)) and all(
            abs(a - b) <= 0.1 for a, b in zip(last, self.end)
        )
        self.delta = tuple(b - a for a, b in zip(self.start, self.end))
        self.derivative = tuple((3 * (b - a), 6 * (c - 2 * b + a), 3 * (d - 3 * c + 3 * b - a))
                                for a, b, c, d in zip(*controls))
        self.length = math.hypot(*self.delta) if self.linear else self.arc_length(1.0)

    def speed(self, at):
        return math.hypot(*(a + at * (b + at * c) for a, b, c in self.derivative))

    def arc_length(self, end):
        # BezierRailPart::getLength uses 20 subintervals, half-weight endpoints
        # and truncates the result to a multiple of 1/1024 source unit.
        step = end / 20
        odd = sum(self.speed(i * step) for i in range(1, 20, 2))
        even = sum(self.speed(i * step) for i in range(2, 20, 2))
        length = (0.5 * (self.speed(0) + self.speed(end)) + 4 * odd + 2 * even) * step / 3
        return math.floor(length * 1024) / 1024

    def position(self, distance):
        if distance <= 0:
            return self.start
        if distance >= self.length:
            return self.end
        t = distance / self.length
        if self.linear:
            return tuple(a + t * d for a, d in zip(self.start, self.delta))
        for _ in range(5):
            error = distance - self.arc_length(t)
            if abs(error) <= 0.01:
                break
            speed = self.speed(t)
            if speed == 0:
                t = float(error > 0)
            else:
                t = min(1.0, max(0.0, t + error / speed))
        return tuple(origin + t * (a + t * (b / 2 + t * c / 3))
                     for origin, (a, b, c) in zip(self.start, self.derivative))


def clipping_center(controls, interval, transform):
    """Sample the source rail in arc-length steps and find its world-space AABB centre."""
    if not math.isfinite(interval) or interval <= 0:
        raise ValueError("rail clipping requires a positive finite interval")
    parts = [RailPart(part) for part in controls]
    ends = [0.0]
    for part in parts:
        ends.append(ends[-1] + part.length)
    total = ends[-1]
    if not math.isfinite(total) or total <= 1e-12:
        raise ValueError("rail clipping requires finite, non-degenerate segments")
    samples = [transform(parts[0].start), transform(parts[-1].end)]
    for index in range(1, int(total / interval)):
        distance = index * interval
        part = bisect_right(ends, distance) - 1
        samples.append(transform(parts[part].position(distance - ends[part])))
    return [(min(axis) + max(axis)) / 2 for axis in zip(*samples)]
