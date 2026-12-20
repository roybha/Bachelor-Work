// Трекер зіставляє рамки сусідніх кадрів за IoU
#pragma once

#include <vector>
#include "box.hpp"
#include "kalman.hpp"

// Те, що повертає детектор YOLO для одного об'єкта на кадрі
struct Detection {
    Box box;
    float score; // впевненість детектора від 0 до 1
    int cls; // номер класу від 0 до 3
};

// Один відстежуваний об'єкт
struct Track {
    int id; // номер, що не міняєтсья, допоки трек живе
    BoxKalman kf; // остання відома рамка
    float score;
    int cls;
    int missed; // скільки кадрів поспіль для цього треку не було детекції

    Box box() const { return kf.box(); }  // поточна оцінка рамки
};

class Tracker {
public:
    // iou_thresh: мінімальний IoU, щоб вважати, що це той самий об'єкт
    // max_missed: через скільки кадрів без детекції трек видаляється
    Tracker(float iou_thresh = 0.3f, int max_missed = 30);

    // Обробляє один кадр. вертає треки, де знайдена детекція на цьому кадрі
    std::vector<Track> update(const std::vector<Detection>& dets);

private:
    std::vector<Track> tracks_; // усі "живі" треки
    int next_id_; // номер, що отримає наступний трек
    float iou_thresh_;
    int max_missed_;
};
