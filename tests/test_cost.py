import pytest

from promptrec.cost import RenderMeter


def test_counts_renders_and_time():
    m = RenderMeter()
    with m.image("a"):
        m.render(lambda p: p.upper(), "x")
        m.render(lambda: None, n=4)
    with m.image("b"):
        pass
    assert [(r["image_id"], r["renders"]) for r in m.records] == [("a", 5), ("b", 0)]
    assert all(r["seconds"] >= 0 for r in m.records)


def test_render_outside_image_and_nesting_fail():
    m = RenderMeter()
    with pytest.raises(RuntimeError):
        m.render(lambda: None)
    with pytest.raises(RuntimeError):
        with m.image("a"):
            with m.image("b"):
                pass


def test_failed_image_not_recorded():
    m = RenderMeter()
    with pytest.raises(ZeroDivisionError):
        with m.image("a"):
            m.render(lambda: 1 / 0)
    assert m.records == []


def test_sync_called():
    calls = []
    m = RenderMeter(sync=lambda: calls.append(1))
    with m.image("a"):
        pass
    assert len(calls) == 2
