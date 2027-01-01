"""
Метрики стабільності треків за записами пайплайна (без розмітки треків).

Пайплайн повертає для кожного кадру запис із масивом `tracks` форми (M, 7):
id, x1, y1, x2, y2, score, cls. З послідовності таких записів видно, наскільки
стабільно трекер тримає об'єкти. Ідеальний трекер дає один ID на один об'єкт
від першої до останньої появи. Типові збої:
  - об'єкт втрачається і з'являється знову з новим ID (зростає кількість ID, трек переривається);
  - на кадрі виникає випадковий трек, який зникає за кілька кадрів (короткі треки).

Показники (функція track_stats):
  frames                кількість кадрів
  unique_ids            скільки різних ID побачено за весь запис
  tracks_per_frame      середня кількість треків на кадрі
  mean_track_length     скільки кадрів у середньому живе один ID
  median_track_length   те саме, медіана (менше залежить від окремих довгих треків)
  fragmented_percent    частка ID, які зникали і з'являлися знову (є розриви в кадрах)
  short_percent         частка ID, що прожили менше за short_frames кадрів (за замовчуванням 10)

Без розмітки ці числа не говорять, чи ID правильні, лише чи стабільні. Точніше порівняння
з еталонним запуском дає функція compare_with_reference (додається в наступному підетапі).
"""
import numpy as np
SHORT_FRAMES = 10

def track_histories(records):
    """Для кожного ID повертає відсортований список номерів кадрів, на яких він був на виході."""
    frames_by_id = {}
    for position, record in enumerate(records):
        for row in np.asarray(record["tracks"]).reshape(-1, 7):
            frames_by_id.setdefault(int(row[0]), []).append(position)
    return frames_by_id

def track_stats(records, short_frames=SHORT_FRAMES):
    """Показники стабільності треків за списком записів пайплайна."""
    histories = track_histories(records)
    lengths = np.array([len(f) for f in histories.values()], dtype=float)
    # розрив: між сусідніми появами ID пропущено хоча б один кадр
    fragmented = sum(1 for f in histories.values() if np.any(np.diff(f) > 1))
    n = len(histories)
    tracks_total = sum(len(np.asarray(r["tracks"]).reshape(-1, 7)) for r in records)
    return {
        "frames": len(records),
        "unique_ids": n,
        "tracks_per_frame": tracks_total / len(records) if records else 0.0,
        "mean_track_length": float(lengths.mean()) if n else 0.0,
        "median_track_length": float(np.median(lengths)) if n else 0.0,
        "fragmented_percent": 100.0 * fragmented / n if n else 0.0,
        "short_percent": 100.0 * float((lengths < short_frames).sum()) / n if n else 0.0,
    }
