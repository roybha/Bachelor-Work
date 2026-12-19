#include "tracker.hpp"

Tracker::Tracker(float iou_thresh, int max_missed)
    : next_id_(1), iou_thresh_(iou_thresh), max_missed_(max_missed) {}

std::vector<Track> Tracker::update(const std::vector<Detection>& dets) {
    // used[j] = true, якщо детекцію j вже віддали якомусь треку
    std::vector<bool> used(dets.size(), false);

    // 1. Для кожного треку шукаємо найкращу вільну детекцію
    for (size_t i = 0; i < tracks_.size(); i++){
        Track& track = tracks_[i];

        int best_j = -1;
        float best_iou = iou_thresh_; // гірші за поріг не розглядаємо
        for (size_t j = 0; j < dets.size(); j++){
            if(used[j]){
                continue;
            }
            float value = iou(track.box, dets[j].box);
            if (value > best_iou) {
                best_iou = value;
                best_j = (int)j;
            }
        }

        if (best_j >= 0){
            // Знайдено: оновлюємо трек даними детекції
            track.box = dets[best_j].box;
             track.score = dets[best_j].score;
            track.cls = dets[best_j].cls;
            track.missed = 0;
            used[best_j] = true;
        } else {
            track.missed++;
        }
    }

        // 2. Детекції, які ніхто не завбрав є новими об'єктами
        for (size_t j = 0; j < dets.size(); j++){
            if (!used[j]) {
                Track t;
                t.id = next_id_;
                t.box = dets[j].box;
                t.score = dets[j].score;
                t.cls = dets[j].cls;
                t.missed = 0;
                next_id_++;
                tracks_.push_back(t);
            }
        }

        // 3. Видаляємо треки, що занадто довго не знаходили детекцію
        std::vector<Track> alive;
        for (size_t i = 0; i < tracks_.size(); i++){
            if (tracks_[i].missed <= max_missed_) {
                alive.push_back(tracks_[i]);
            }
        }
        tracks_ = alive;

        // 4. Віддаємо тільки ті треки, що знайшли детекцію на цьому кадрі
        std::vector<Track> result;
        for (size_t i = 0; i < tracks_.size(); i++){
            if(tracks_[i].missed == 0){
                result.push_back(tracks_[i]);
            }
        }
        return result;
}