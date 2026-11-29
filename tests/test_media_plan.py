from __future__ import annotations

from pathlib import Path

import pytest

from app.media import (
    DEFAULT_TAIL_SECONDS,
    MAX_PHOTO_SECONDS,
    MAX_STRETCH,
    PlanRejected,
    TimelineItem,
    plan_timeline,
)

T = 0.6
FPS = 30


def cut_frames(plan) -> int:
    t_frames = round(plan.transition_seconds * plan.fps)
    return sum(i.frames for i in plan.items) - (len(plan.items) - 1) * t_frames


def assert_synced(plan, narration: float, tail: float = DEFAULT_TAIL_SECONDS) -> None:
    expected = round((narration + tail) * FPS)
    assert cut_frames(plan) == expected
    assert plan.total_frames == expected
    assert plan.total_duration == pytest.approx(expected / FPS)


def test_photos_fill_the_narration():
    items = [TimelineItem("video", Path("a.mp4"), natural_duration=6),
             TimelineItem("photo", Path("b.png")),
             TimelineItem("video", Path("c.mp4"), natural_duration=6),
             TimelineItem("photo", Path("d.png"), requested_duration=4)]
    plan = plan_timeline(items, 25.0, T, fps=FPS)
    assert_synced(plan, 25.0)
    assert all(i.planned_duration >= 1.5 for i in plan.items)
    assert all(i.stretch == 1.0 and i.freeze_seconds == 0 for i in plan.items if i.kind == "video")
    assert [i.transition is not None for i in plan.items] == [False, True, True, True]


def test_explicit_photo_durations_keep_their_proportions():
    items = [TimelineItem("video", Path("a.mp4"), natural_duration=5),
             TimelineItem("photo", Path("b.png"), requested_duration=2),
             TimelineItem("photo", Path("c.png"), requested_duration=6)]
    plan = plan_timeline(items, 14.0, T, fps=FPS)
    assert_synced(plan, 14.0)
    b, c = plan.items[1].planned_duration, plan.items[2].planned_duration
    assert c / b == pytest.approx(3.0, rel=0.05)


def test_videos_are_trimmed_when_too_long():
    items = [TimelineItem("video", Path("a.mp4"), natural_duration=10),
             TimelineItem("video", Path("b.mp4"), natural_duration=10)]
    plan = plan_timeline(items, 12.0, T, fps=FPS)
    assert_synced(plan, 12.0)
    assert any("trimmed" in n for n in plan.notes)


def test_small_gap_is_closed_by_slowing_clips():
    items = [TimelineItem("video", Path("a.mp4"), natural_duration=5),
             TimelineItem("video", Path("b.mp4"), natural_duration=5)]
    plan = plan_timeline(items, 9.5, T, fps=FPS)
    assert_synced(plan, 9.5)
    assert all(1.0 < i.stretch <= MAX_STRETCH for i in plan.items)
    assert all(i.freeze_seconds == 0 for i in plan.items)


def test_larger_gap_uses_stretch_then_hold():
    items = [TimelineItem("video", Path("a.mp4"), natural_duration=5),
             TimelineItem("video", Path("b.mp4"), natural_duration=5)]
    plan = plan_timeline(items, 11.5, T, fps=FPS)
    assert_synced(plan, 11.5)
    assert all(i.stretch == pytest.approx(MAX_STRETCH) for i in plan.items)
    assert all(i.freeze_seconds > 0 for i in plan.items)


def test_videos_stretch_when_photos_are_maxed_out():
    items = [TimelineItem("video", Path("a.mp4"), natural_duration=8), TimelineItem("photo", Path("b.png"))]
    plan = plan_timeline(items, 8 + MAX_PHOTO_SECONDS + 0.2, T, fps=FPS)
    assert_synced(plan, 8 + MAX_PHOTO_SECONDS + 0.2)
    assert plan.items[1].planned_duration == pytest.approx(MAX_PHOTO_SECONDS, abs=1 / FPS)
    assert plan.items[0].stretch > 1.0


def test_rejects_when_visuals_cannot_cover_narration():
    with pytest.raises(PlanRejected, match="Generate about"):
        plan_timeline([TimelineItem("video", Path("a.mp4"), natural_duration=4)], 30.0, T, fps=FPS)


def test_rejects_when_photos_would_be_too_long():
    items = [TimelineItem("video", Path("a.mp4"), natural_duration=4), TimelineItem("photo", Path("b.png"))]
    with pytest.raises(PlanRejected, match="Generate about"):
        plan_timeline(items, 40.0, T, fps=FPS)


def test_rejects_when_timeline_is_far_too_long():
    items = [TimelineItem("photo", Path(f"{i}.png")) for i in range(10)]
    items.insert(0, TimelineItem("video", Path("a.mp4"), natural_duration=10))
    with pytest.raises(PlanRejected, match="Remove some items"):
        plan_timeline(items, 5.0, T, fps=FPS)


@pytest.mark.parametrize("narration", [7.31, 19.987, 33.333, 38.5])
def test_any_narration_length_is_matched_to_the_frame(narration):
    items = [TimelineItem("video", Path("a.mp4"), natural_duration=6.04),
             TimelineItem("photo", Path("b.png")),
             TimelineItem("video", Path("c.mp4"), natural_duration=7.97),
             TimelineItem("photo", Path("d.png"), requested_duration=3)]
    plan = plan_timeline(items, narration, T, tail_seconds=0.6, fps=FPS)
    assert_synced(plan, narration, 0.6)
