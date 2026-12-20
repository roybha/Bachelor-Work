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

// Стан треку
enum TrackState {
    TRACKED,  // трек знайшов детекцію на останньому кадрі
    LOST,     // трек тимчасово загубився, чекаємо, чи з'явиться знову
    REMOVED   // трек видалено
};

// Один відстежуваний об'єкт
struct Track {
    int id; // номер, що не міняєтсья, допоки трек живе
    BoxKalman kf; // остання відома рамка
    TrackState state;
    bool confirmed;   // true, якщо трек вже показуємо на виході (див. update)
    float score;
    int cls;
    int last_frame;   // номер кадру, на якому трек востаннє знайшов детекцію

    Box box() const { return kf.box(); }  // поточна оцінка рамки
};

class Tracker {
public:
    // high_thresh: детекції з score >= high_thresh вважаємо "впевненими"
    // low_thresh:  детекції з score <= low_thresh відкидаємо зовсім
    // match_dist:  межа "відстані" (1 - IoU * score) для першого зіставлення
    // buffer:      скільки кадрів загублений трек чекає на відновлення
    Tracker(float high_thresh = 0.5f, float low_thresh = 0.1f,
            float match_dist = 0.8f, int buffer = 30);

    // Обробляє один кадр. вертає треки, де знайдена детекція на цьому кадрі
    std::vector<Track> update(const std::vector<Detection>& dets);

    // Кадр, на якому детектор НЕ запускався (пропуск кадрів): треки просто
    // "їдуть" далі за прогнозом фільтра Калмана.
    std::vector<Track> predict();

    // Забути всі треки і почати нумерацію з 1 (наприклад, для нового відео).
    void reset();


private:
    void predict_all_tracks();
    void remove_old_tracks();
    std::vector<Track> confirmed_tracks() const;
    void start_track(const Detection& det);
    void apply_detection(Track& track, const Detection& det);
    std::vector<Track> tracks_; // усі "живі" треки
    int frame_;                  // номер поточного кадру
    int next_id_; // номер, що отримає наступний трек
    float high_thresh_;
    float low_thresh_;
    float match_dist_;
    int buffer_;
};
