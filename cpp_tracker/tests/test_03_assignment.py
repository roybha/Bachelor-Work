from helpers import dets, run_all
import mytracker

def box(x1, x2, score=0.9):
    """Рамка висотою 10 від x1 до x2."""
    return (x1, 0, x2, 10, score, 0)

def test_greedy_trap_both_tracks_survive():
    """Два треки і дві детекції, IoU між ними:

              d1    d2
        A    0.60  0.40
        B    0.50  0.00

    Жадібно: A бере d1 (0.60), B лишається без пари, а d2 стає "новим об'єктом".
    Правильно: A бере d2, B бере d1, тоді обидва треки живі (0.40 + 0.50 > 0.60).
    """
    tracker = mytracker.Tracker()

    A = box(0, 10)
    B = box(5.833, 15.833)
    first = tracker.update(dets([A, B]))
    id_a, id_b = int(first[0][0]), int(first[1][0])

    d1 = box(2.5, 12.5)
    d2 = box(-4.286, 5.714)
    second = tracker.update(dets([d1, d2]))

    ids = sorted(int(r[0]) for r in second)
    assert ids == sorted([id_a, id_b]), f"очікували старі ID {id_a, id_b}, отримали {ids}"


def test_assignment_function_simple():
    # Рядок 0 хоче стовпець 0, рядок 1 хоче стовпець 1
    cost = [[0.1, 0.9],
            [0.9, 0.1]]
    assert mytracker.solve_assignment(cost, 0.5) == [0, 1]


def test_assignment_picks_best_total():
    cost = [[0.4, 0.6],
            [0.5, 1.0]]
    # Жадібно: рядок 0 взяв би стовпець 0 (0.4), а рядок 1 лишився б ні з чим.
    # Найкраща сума: рядок 0 -> стовпець 1 (0.6) і рядок 1 -> стовпець 0 (0.5).
    assert mytracker.solve_assignment(cost, 0.8) == [1, 0]


def test_assignment_rejects_expensive_pairs():
    cost = [[0.9]]
    assert mytracker.solve_assignment(cost, 0.5) == [-1]


def test_assignment_more_rows_than_columns():
    cost = [[0.2],
            [0.1],
            [0.3]]
    result = mytracker.solve_assignment(cost, 0.5)
    assert result == [-1, 0, -1]


def test_assignment_empty():
    assert mytracker.solve_assignment([], 0.5) == []
    assert mytracker.solve_assignment([[], []], 0.5) == [-1, -1]


if __name__ == "__main__":
    run_all(globals())
