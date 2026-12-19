from helpers import run_all
import mytracker

def close(a, b):
    return abs(a - b) < 1e-6


def test_identical_boxes():
    assert close(mytracker.iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)


def test_far_boxes():
    assert close(mytracker.iou([0, 0, 10, 10], [100, 100, 110, 110]), 0.0)


def test_touching_edges_do_not_overlap():
    assert close(mytracker.iou([0, 0, 10, 10], [10, 0, 20, 10]), 0.0)


def test_half_overlap():
    # перетин 5x10 = 50, об'єднання 100 + 100 - 50 = 150, IoU = 1/3
    assert close(mytracker.iou([0, 0, 10, 10], [5, 0, 15, 10]), 1 / 3)


def test_box_inside_box():
    # мала рамка 5x5 = 25 повністю в великій 10x10 = 100, IoU = 0.25
    assert close(mytracker.iou([0, 0, 10, 10], [2, 2, 7, 7]), 0.25)


def test_order_does_not_matter():
    a, b = [0, 0, 10, 10], [3, 4, 15, 12]
    assert close(mytracker.iou(a, b), mytracker.iou(b, a))


if __name__ == "__main__":
    run_all(globals())
