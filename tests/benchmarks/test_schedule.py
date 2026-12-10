from benchmarks.replay import Burst, plan_sends


def test_seed_repeats_the_arrivals_and_shuffled_image_order() -> None:
    first = plan_sends(rate=100, duration_seconds=2, seed=41, image_count=10)

    assert first == plan_sends(rate=100, duration_seconds=2, seed=41, image_count=10)
    other = plan_sends(rate=100, duration_seconds=2, seed=42, image_count=10)
    assert first[0].scheduled_at_seconds != other[0].scheduled_at_seconds
    assert [entry.image_index for entry in first[:10]] != [
        entry.image_index for entry in other[:10]
    ]
    assert sorted(entry.image_index for entry in first[:10]) == list(range(10))
    assert sorted(entry.image_index for entry in first[10:20]) == list(range(10))
    assert sorted({entry.scheduled_at_seconds for entry in first}) == [
        entry.scheduled_at_seconds for entry in first
    ]
    assert 0 < first[0].scheduled_at_seconds < first[-1].scheduled_at_seconds < 2


def test_bursty_replay_only_schedules_arrivals_in_active_windows() -> None:
    schedule = plan_sends(
        rate=100,
        duration_seconds=2,
        seed=41,
        image_count=10,
        burst=Burst(on_seconds=0.1, off_seconds=0.4),
    )

    for start in (0, 0.5, 1, 1.5):
        assert any(start <= entry.scheduled_at_seconds < start + 0.1 for entry in schedule)
    assert all(entry.scheduled_at_seconds % 0.5 < 0.1 for entry in schedule)
