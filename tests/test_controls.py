import numpy as np

from src.controls.drawing import VirtualCanvas
from src.controls.mouse import VirtualMouse
from src.controls.system import SystemController
from tests.conftest import hand_data, make_hand


def test_mouse_moves_and_stays_inside_screen(backend):
    mouse = VirtualMouse(backend)
    hand = hand_data(make_hand(index=True))
    for t in range(10):
        mouse.update(hand, now=t * 0.03)
    moves = [c for c in backend.calls if c[0] == "moveTo"]
    assert moves
    assert all(5 <= x <= 1914 and 5 <= y <= 1074 for _, x, y in moves)


def test_pinch_clicks_once_with_cooldown(backend):
    mouse = VirtualMouse(backend, click_cooldown=0.5)
    point, pinch = hand_data(make_hand(index=True)), hand_data(make_hand(index=True, pinch=True))
    mouse.update(point, now=0.0)
    mouse.update(pinch, now=0.1)
    for t in (0.15, 0.2, 0.25):                       # holding the pinch must not repeat the click
        mouse.update(pinch, now=t)
    assert backend.calls.count(("click",)) == 1
    mouse.update(point, now=0.3)
    mouse.update(pinch, now=0.35)                     # new pinch inside the cooldown -> blocked
    assert backend.calls.count(("click",)) == 1
    mouse.update(point, now=0.7)
    mouse.update(pinch, now=0.8)                      # after the cooldown -> allowed
    assert backend.calls.count(("click",)) == 2


def test_fist_pauses_cursor(backend):
    mouse = VirtualMouse(backend)
    assert "Paused" in mouse.update(hand_data(make_hand()), now=0.0)
    assert not [c for c in backend.calls if c[0] == "moveTo"]


def test_canvas_draw_erase_clear_save(tmp_path):
    canvas = VirtualCanvas(640, 480, tmp_path)
    for k in range(6):
        h = make_hand(index=True)
        h[8, 0] = 0.3 + 0.05 * k
        canvas.update(hand_data(h), "Pointing Finger", now=k * 0.03)
    assert canvas.canvas.any()
    path = canvas.save()
    assert path.exists() and path.suffix == ".png"
    canvas.reset_stroke()
    assert canvas.update(hand_data(make_hand(index=True)), "Open Palm", now=10.0).startswith("Hold")
    assert canvas.update(hand_data(make_hand(index=True)), "Open Palm", now=11.6) == "Canvas cleared"
    assert not canvas.canvas.any()


def test_canvas_colour_change_has_cooldown(tmp_path):
    canvas = VirtualCanvas(save_dir=tmp_path)
    hand = hand_data(make_hand(index=True, pinky=True))
    canvas.update(hand, "Rock Sign", now=5.0)
    canvas.update(hand, "Rock Sign", now=5.2)
    assert canvas.color_idx == 1


def test_system_volume_scroll_swipe_shortcut(backend):
    sc = SystemController(backend, shortcuts={"OK Sign": ["playpause"]})
    up = hand_data(make_hand(thumb="up"))
    assert sc.update(up, "Thumbs Up", now=1.0) == "Volume up"
    assert ("press", "volumeup") in backend.calls

    peace = make_hand(index=True, middle=True)
    sc.update(hand_data(peace), "Peace Sign", now=2.0)
    moved = peace.copy()
    moved[8, 1] -= 0.1
    moved[12, 1] -= 0.1                               # hand moves up -> scroll up
    sc.update(hand_data(moved), "Peace Sign", now=2.1)
    assert any(c[0] == "scroll" and c[1] > 0 for c in backend.calls)

    palm = make_hand(index=True, middle=True, ring=True, pinky=True, thumb="out")
    for k in range(6):
        p = palm.copy()
        p[0, 0] = 0.3 + 0.1 * k                        # fast left-to-right swipe
        sc.update(hand_data(p), "Open Palm", now=3.0 + 0.05 * k)
    assert ("press", "right") in backend.calls

    ok = hand_data(make_hand(middle=True, ring=True, pinky=True, pinch=True))
    assert sc.update(ok, "OK Sign", now=10.0).startswith("Hold")
    assert sc.update(ok, "OK Sign", now=11.0) == "Shortcut: playpause"
    assert backend.calls.count(("press", "playpause")) == 1
