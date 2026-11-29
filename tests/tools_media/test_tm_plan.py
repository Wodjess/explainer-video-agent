"""plan_timeline, property-style: many seeded random mixes of clip lengths, photo counts and
narration lengths, checked against an independent feasibility oracle. Also the actionable decline
messages and frame bookkeeping. tests/test_media_plan.py covers the hand-picked cases.

Oracle: with n items and transition t, a cut is at least ``1.5*n - (n-1)*t`` long (every clip
trimmed and every photo shrunk to 1.5 s; the generated clips are >= 2 s) and at most
``sum(1.1*clip + 1.5) + 12*photos - (n-1)*t`` (clips 10 % slower plus a 1.5 s hold, photos 12 s).
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass
from pathlib import Path

import pytest

from app.media import (
    MAX_FREEZE_SECONDS,
    MAX_PHOTO_SECONDS,
    MAX_STRETCH,
    MIN_ITEM_SECONDS,
    TRANSITIONS,
    PlanRejected,
    TimelineItem,
    _fit_photos,
    plan_timeline,
)

EPS = 1e-9


@dataclass
class Mix:
    fps: int
    transition: float
    tail: float
    clips: list[float]
    photos: list[float | None]  # requested durations (None = auto-fit)

    @property
    def n(self) -> int:
        return len(self.clips) + len(self.photos)

    @property
    def t_frames(self) -> int:
        return round(self.transition * self.fps) if self.n > 1 else 0

    @property
    def t(self) -> float:
        return self.t_frames / self.fps

    def shortest(self) -> float:
        return MIN_ITEM_SECONDS * self.n - (self.n - 1) * self.t

    def longest(self) -> float:
        return (sum(MAX_STRETCH * d + MAX_FREEZE_SECONDS for d in self.clips) + MAX_PHOTO_SECONDS * len(self.photos)
                - (self.n - 1) * self.t)

    def items(self, rng: random.Random) -> list[TimelineItem]:
        items = [TimelineItem("video", Path(f"clip{i}.mp4"), natural_duration=d) for i, d in enumerate(self.clips)]
        items += [TimelineItem("photo", Path(f"photo{i}.png"), requested_duration=r) for i, r in enumerate(self.photos)]
        rng.shuffle(items)
        return items

    def plan(self, narration: float, rng: random.Random):
        return plan_timeline(self.items(rng), narration, self.transition, tail_seconds=self.tail, fps=self.fps)

    def target_frames(self, narration: float) -> int:
        return round((narration + self.tail) * self.fps)


def random_mix(rng: random.Random) -> Mix:
    return Mix(
        fps=rng.choice([24, 25, 30]),
        transition=rng.choice([0.3, 0.5, 0.6, 1.0]),
        tail=rng.choice([0.0, 0.3, 0.6, 1.0]),
        clips=[round(rng.uniform(2.0, 10.0), 3) for _ in range(rng.randint(1, 5))],
        # requested photo durations within a 1:6 range (skewed requests are covered by the tests below)
        photos=[None if rng.random() < 0.5 else round(rng.uniform(2.0, 12.0), 2) for _ in range(rng.randint(0, 4))],
    )


def plan_unless_known_drift_bug(mix: Mix, narration: float, rng: random.Random):
    """Plan a feasible mix. The frame-rounding drift bug this helper used to tolerate is fixed, so
    every decline of a feasible mix is re-raised and fails the test."""
    return mix.plan(narration, rng)


def feasible_cases(seed: int, count: int):
    """``count`` random mixes with a narration comfortably inside the feasible range."""
    rng = random.Random(seed)
    produced = 0
    while produced < count:
        mix = random_mix(rng)
        margin = 3 / mix.fps
        low, high = mix.shortest() + margin, mix.longest() - margin
        narration = rng.uniform(low, high) - mix.tail if high > low else 0.0
        if narration < 0.5:
            continue
        produced += 1
        yield mix, narration, rng


def footage(seconds: int) -> list[float]:
    """``seconds`` of new footage as clips of at most 10 s (what the agent can generate)."""
    count = max(math.ceil(seconds / 10), 1)
    return [seconds / count] * count


# --------------------------------------------------------------------------------------------
# feasible mixes
# --------------------------------------------------------------------------------------------
def test_feasible_mixes_are_planned_to_the_exact_frame():
    planned = known_bug = 0
    for mix, narration, rng in feasible_cases(20261129, 400):
        plan = plan_unless_known_drift_bug(mix, narration, rng)
        if plan is None:
            known_bug += 1
            continue
        target = mix.target_frames(narration)
        assert plan.total_frames == target
        assert sum(it.frames for it in plan.items) - (mix.n - 1) * mix.t_frames == target
        assert plan.total_duration == pytest.approx(target / mix.fps)
        assert plan.transition_seconds == pytest.approx(mix.t)
        drift = (mix.n / 2 + 1) / mix.fps  # frame rounding the last item absorbs
        for i, it in enumerate(plan.items):
            assert it.frames >= 1 and it.planned_duration == pytest.approx(it.frames / mix.fps)
            assert it.planned_duration >= MIN_ITEM_SECONDS - 1 / mix.fps - EPS, (mix, i)
            if it.kind == "video":
                assert 1.0 <= it.stretch <= MAX_STRETCH + EPS
                assert 0.0 <= it.freeze_seconds <= MAX_FREEZE_SECONDS + EPS
                # a clip is never asked to cover more than it can show slowed down and held
                assert it.planned_duration <= it.natural_duration * it.stretch + it.freeze_seconds + drift, (mix, i)
            else:
                assert it.planned_duration <= MAX_PHOTO_SECONDS + drift
            assert it.transition == (None if i == 0 else TRANSITIONS[(i - 1) % len(TRANSITIONS)])
        planned += 1
    assert planned >= 0.9 * 400 and planned + known_bug == 400


def test_every_feasible_mix_is_planned():
    for mix, narration, rng in feasible_cases(20261129, 400):
        assert mix.plan(narration, rng).total_frames == mix.target_frames(narration)


def test_photos_absorb_the_difference_so_clips_keep_their_natural_length():
    rng = random.Random(4242)
    checked = 0
    while checked < 200:
        mix = random_mix(rng)
        if not mix.photos:
            continue
        margin = 3 / mix.fps
        base = sum(mix.clips) - (mix.n - 1) * mix.t
        low = base + MIN_ITEM_SECONDS * len(mix.photos) + margin
        high = base + MAX_PHOTO_SECONDS * len(mix.photos) - margin
        narration = rng.uniform(low, high) - mix.tail
        if narration < 0.5:
            continue
        plan = mix.plan(narration, rng)
        assert plan.total_frames == mix.target_frames(narration)
        for it in plan.items:
            if it.kind == "video":
                assert (it.stretch, it.freeze_seconds) == (1.0, 0.0)
                if it is not plan.items[-1]:
                    assert abs(it.planned_duration - it.natural_duration) <= 0.5 / mix.fps + EPS
        assert not any("slower" in note or "hold" in note for note in plan.notes)
        checked += 1


# --------------------------------------------------------------------------------------------
# infeasible mixes: the decline says what to do, and doing it works
# --------------------------------------------------------------------------------------------
def test_too_little_material_is_declined_with_the_missing_seconds():
    rng = random.Random(77)
    for _ in range(200):
        mix = random_mix(rng)
        narration = mix.longest() + rng.uniform(0.2, 40.0) - mix.tail
        with pytest.raises(PlanRejected) as exc:
            mix.plan(narration, rng)
        message = str(exc.value)
        found = re.search(r"^The narration lasts ([\d.]+)s but the timeline can only cover ([\d.]+)s .* Generate "
                          r"about (\d+)s more material \(video segments or photos\) and call finalize_video again\.$",
                          message)
        assert found, message
        target = mix.target_frames(narration) / mix.fps
        assert float(found[1]) == pytest.approx(narration, abs=0.051)
        assert float(found[2]) == pytest.approx(mix.longest(), abs=0.051)
        assert abs(int(found[3]) - (target - mix.longest() + 2)) <= 0.5 + EPS

        # following the advice makes the timeline fit
        bigger = Mix(mix.fps, mix.transition, mix.tail, mix.clips + footage(int(found[3])), mix.photos)
        plan = plan_unless_known_drift_bug(bigger, narration, rng)
        assert plan is None or plan.total_frames == mix.target_frames(narration)


def test_too_much_material_is_declined_with_the_excess():
    rng = random.Random(99)
    checked = 0
    while checked < 200:
        mix = random_mix(rng)
        narration = mix.shortest() - rng.uniform(0.2, 10.0) - mix.tail
        if narration < 0.3:
            continue
        with pytest.raises(PlanRejected) as exc:
            mix.plan(narration, rng)
        message = str(exc.value)
        found = re.search(r"^The timeline is ([\d.]+)s longer than the ([\d.]+)s narration even after trimming every "
                          r"clip to 1\.5s and every photo to 1\.5s\. Remove some items \(or write a longer narration\) "
                          r"and call finalize_video again\.$", message)
        assert found, message
        target = mix.target_frames(narration) / mix.fps
        assert float(found[1]) == pytest.approx(mix.shortest() - target, abs=0.051)
        assert float(found[2]) == pytest.approx(narration, abs=0.051)

        # following the advice (drop photos first, keep at least one clip) makes the timeline fit
        smaller = Mix(mix.fps, mix.transition, mix.tail, list(mix.clips), list(mix.photos))
        while smaller.shortest() > target + EPS and smaller.n > 1:
            (smaller.photos if smaller.photos else smaller.clips).pop()
        if smaller.shortest() <= target - 3 / mix.fps:
            plan = plan_unless_known_drift_bug(smaller, narration, rng)
            assert plan is None or plan.total_frames == mix.target_frames(narration)
        checked += 1


# --------------------------------------------------------------------------------------------
# edge cases
# --------------------------------------------------------------------------------------------
def test_empty_timeline_and_silent_narration_are_declined():
    clip = TimelineItem("video", Path("a.mp4"), natural_duration=4.0)
    with pytest.raises(PlanRejected, match=r"^The timeline is empty\.$"):
        plan_timeline([], 5.0, 0.6)
    for narration in (0.0, -1.0):
        with pytest.raises(PlanRejected, match=r"^The narration has no duration\.$"):
            plan_timeline([clip], narration, 0.6)


def test_an_item_too_short_to_show_is_declined():
    clip = TimelineItem("video", Path("a.mp4"), natural_duration=1.2)
    with pytest.raises(PlanRejected, match=r"^Timeline item 0 \(video\) would only be on screen for 1\.20s\. "
                                           r"Use fewer items or longer clips\.$"):
        plan_timeline([clip], 0.6, 0.6, tail_seconds=0.6, fps=30)


def test_long_transitions_need_longer_items():
    items = [TimelineItem("video", Path(f"{i}.mp4"), natural_duration=2.1) for i in range(2)]
    with pytest.raises(PlanRejected, match=r"Timeline item 0 \(video\) would only be on screen for 2\.10s"):
        plan_timeline(items, 1.6, 2.0, tail_seconds=0.6, fps=30)  # each item must outlast the 2 s xfade + 0.2 s


def test_a_single_item_has_no_transition_overlap():
    plan = plan_timeline([TimelineItem("video", Path("a.mp4"), natural_duration=5.0)], 4.4, 0.6, tail_seconds=0.6,
                         fps=30)
    assert plan.transition_seconds == 0 and plan.items[0].frames == 150 and plan.items[0].transition is None


def test_default_transitions_cycle_and_explicit_ones_are_kept():
    items = [TimelineItem("video", Path(f"{i}.mp4"), natural_duration=3.0) for i in range(12)]
    items[3].transition = "radial"
    plan = plan_timeline(items, 12 * 3.0 - 11 * 0.6 - 0.6, 0.6, tail_seconds=0.6, fps=30)
    assert plan.items[0].transition is None
    assert [it.transition for it in plan.items[1:]] == [
        "radial" if i == 3 else TRANSITIONS[(i - 1) % len(TRANSITIONS)] for i in range(1, 12)]


def test_transition_length_is_rounded_to_whole_frames():
    items = [TimelineItem("video", Path(f"{i}.mp4"), natural_duration=4.0) for i in range(3)]
    plan = plan_timeline(items, 10.0, 0.3, tail_seconds=0.6, fps=25)  # 7.5 frames -> 8
    assert plan.transition_seconds == pytest.approx(8 / 25)
    assert sum(it.frames for it in plan.items) - 2 * 8 == round(10.6 * 25)


def test_notes_and_visual_length_before_sync():
    clips = [TimelineItem("video", Path(f"{i}.mp4"), natural_duration=5.0) for i in range(2)]
    plan = plan_timeline(clips, 11.5, 0.6, tail_seconds=0.6, fps=30)
    assert plan.visual_seconds_before_sync == pytest.approx(5 + 5 - 0.6)
    assert plan.notes == ["Clips play 10.0% slower to match the narration.",
                          "Clips hold their last frame for 0.85s to match the narration."]

    items = [TimelineItem("video", Path("a.mp4"), natural_duration=5.0),
             TimelineItem("photo", Path("b.png"), requested_duration=3.0)]
    plan = plan_timeline(items, 10.0, 0.6, tail_seconds=0.6, fps=30)
    assert plan.visual_seconds_before_sync == pytest.approx(5 + 3 - 0.6)
    assert plan.items[1].planned_duration == pytest.approx(10.6 + 0.6 - 5.0)
    assert plan.notes == ["Photo durations were rescaled to match the narration."]


# --------------------------------------------------------------------------------------------
# bugs
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("weights,total", [([20, 20, 1], 25.0), ([30, 30, 30, 0.1, 0.1], 50.0)])
def test_fit_photos_fills_exactly_the_time_it_is_given(weights, total):
    photos = [TimelineItem("photo", Path(f"p{i}.png"), requested_duration=w) for i, w in enumerate(weights)]
    _fit_photos(photos, total)
    assert sum(p.planned_duration for p in photos) == pytest.approx(total)
    assert all(MIN_ITEM_SECONDS <= p.planned_duration <= MAX_PHOTO_SECONDS for p in photos)


def test_skewed_photo_requests_do_not_decline_a_feasible_timeline():
    mix = Mix(30, 0.6, 0.6, [4.0], [20.0, 20.0, 1.0])
    assert mix.shortest() < 27.2 < mix.longest()  # 26.6 s narration + 0.6 s tail fits comfortably
    items = [TimelineItem("video", Path("a.mp4"), natural_duration=4.0),
             *(TimelineItem("photo", Path(f"p{i}.png"), requested_duration=r) for i, r in enumerate(mix.photos))]
    plan = plan_timeline(items, 26.6, 0.6, tail_seconds=0.6, fps=30)  # PlanRejected: item 3 ... 1.00s
    assert all(it.planned_duration >= MIN_ITEM_SECONDS - 1 / 30 for it in plan.items)


def test_the_last_clip_is_not_asked_to_cover_lost_photo_time():
    items = [TimelineItem("video", Path("a.mp4"), natural_duration=4.0),
             *(TimelineItem("photo", Path(f"p{i}.png"), requested_duration=r)
               for i, r in enumerate([30, 30, 30, 0.1, 0.1])),
             TimelineItem("video", Path("b.mp4"), natural_duration=4.0)]
    plan = plan_timeline(items, 53.8, 0.6, tail_seconds=0.6, fps=30)
    last = plan.items[-1]
    assert last.planned_duration <= last.natural_duration * last.stretch + last.freeze_seconds + 1 / 30


def test_rounding_drift_does_not_decline_a_feasible_timeline():
    mix = Mix(30, 0.6, 0.6, [2.4, 4.6, 6.2, 2.2], [None])
    assert mix.shortest() + 1 < 9.8 < sum(mix.clips) - 4 * 0.6 - 1  # well inside the feasible range
    items = [TimelineItem("video", Path(f"c{i}.mp4"), natural_duration=d) for i, d in enumerate(mix.clips)]
    items.append(TimelineItem("photo", Path("p.png")))
    plan = plan_timeline(items, 9.2, 0.6, tail_seconds=0.6, fps=30)
    assert plan.total_frames == round(9.8 * 30)
