#include "tracker.hpp"
#include "assignment.hpp"

Tracker::Tracker(float iou_thresh, int max_missed)
    : next_id_(1), iou_thresh_(iou_thresh), max_missed_(max_missed) {}

std::vector<Track> Tracker::update(const std::vector<Detection>& dets) {
    // 0. Нове: кожен трек "переміщуємо" туди, де за прогнозом він має бути
    //    на цьому кадрі.
    for (size_t i = 0; i < tracks_.size(); i++) {
        tracks_[i].kf.predict();
    }

    // 1. Таблиця цін: cost[i][j] = 1 - IoU між треком i і детекцією j.
    //    Чим більше рамки перекриваються, тим менша ціна.
    std::vector<std::vector<double>> cost(tracks_.size(),
                                          std::vector<double>(dets.size()));
    for (size_t i = 0; i < tracks_.size(); i++) {
        Box predicted = tracks_[i].box();
        for (size_t j = 0; j < dets.size(); j++) {
            cost[i][j] = 1.0 - iou(predicted, dets[j].box);
        }
    }

    // 2. Підбираємо пари. Приймаємо тільки ті, де IoU >= iou_thresh_.
    std::vector<int> match = solve_assignment(cost, 1.0 - iou_thresh_);

    // 3. Оновлюємо треки за знайденими парами
    std::vector<bool> used(dets.size(), false);
    for (size_t i = 0; i < tracks_.size(); i++) {
        Track& track = tracks_[i];
        int j = match[i];
        if (j >= 0) {
            track.kf.update(dets[j].box);  // виправляємо прогноз за детекцією
            track.score = dets[j].score;
            track.cls = dets[j].cls;
            track.missed = 0;
            used[j] = true;
        } else {
            track.missed++;
        }
    }

    // 4. Детекції без пари - нові об'єкти
    for (size_t j = 0; j < dets.size(); j++) {
        if (!used[j]) {
            Track t;
            t.id = next_id_;
            t.kf.init(dets[j].box);
            t.score = dets[j].score;
            t.cls = dets[j].cls;
            t.missed = 0;
            next_id_++;
            tracks_.push_back(t);
        }
    }

    // 5. Видаляємо треки, які занадто довго не знаходили детекцію
    std::vector<Track> alive;
    for (size_t i = 0; i < tracks_.size(); i++) {
        if (tracks_[i].missed <= max_missed_) {
            alive.push_back(tracks_[i]);
        }
    }
    tracks_ = alive;

    // 6. Віддаємо тільки треки, які знайшли детекцію на цьому кадрі
    std::vector<Track> result;
    for (size_t i = 0; i < tracks_.size(); i++) {
        if (tracks_[i].missed == 0) {
            result.push_back(tracks_[i]);
        }
    }
    return result;
}