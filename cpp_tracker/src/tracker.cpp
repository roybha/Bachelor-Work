#include "tracker.hpp"
#include "assignment.hpp"


// Зіставляє вибрані треки з вибраними детекціями.
//   track_idx - номери треків у tracks (з яких беремо участь)
//   det_idx   - номери детекцій у dets
//   max_dist  - пари з "відстанню" більшою за це число не приймаються
//   use_score - чи враховувати score детекції (слабка детекція = менша довіра)
// "Відстань" пари = 1 - IoU (або 1 - IoU * score).
//
// Повертає масив довжини track_idx.size(): для кожного треку - позиція
// детекції у списку det_idx, або -1, якщо пари немає.
static std::vector<int> match_tracks(const std::vector<Track>& tracks,
                                     const std::vector<int>& track_idx,
                                     const std::vector<Detection>& dets,
                                     const std::vector<int>& det_idx,
                                     double max_dist, bool use_score) {
    std::vector<std::vector<double>> cost(track_idx.size(),
                                          std::vector<double>(det_idx.size()));
    for (size_t a = 0; a < track_idx.size(); a++) {
        Box predicted = tracks[track_idx[a]].box();
        for (size_t b = 0; b < det_idx.size(); b++) {
            const Detection& det = dets[det_idx[b]];
            double overlap = iou(predicted, det.box);
            if (use_score) {
                overlap = overlap * det.score;
            }
            cost[a][b] = 1.0 - overlap;
        }
    }
    return solve_assignment(cost, max_dist);
}

// Tracker

Tracker::Tracker(float high_thresh, float low_thresh, float match_dist, int buffer)
    : frame_(0),
      next_id_(1),
      high_thresh_(high_thresh),
      low_thresh_(low_thresh),
      match_dist_(match_dist),
      buffer_(buffer) {}

// Створює новий трек за детекцією.
void Tracker::start_track(const Detection& det) {
    Track t;
    t.id = next_id_;
    next_id_++;
    t.kf.init(det.box);
    t.state = TRACKED;
    // На першому кадрі показуємо треки одразу. Далі новий трек стає
    // підтвердженим тільки після другої знайденої детекції: так хибні
    // одноразові спрацювання не потрапляють на вихід.
    t.confirmed = (frame_ == 1);
    t.score = det.score;
    t.cls = det.cls;
    t.last_frame = frame_;
    tracks_.push_back(t);
}

// Трек знайшов детекцію: виправляємо прогноз і оновлюємо дані.
void Tracker::apply_detection(Track& track, const Detection& det) {
    track.kf.update(det.box);
    track.state = TRACKED;  // якщо був LOST, трек відновився
    track.confirmed = true;
    track.score = det.score;
    track.cls = det.cls;
    track.last_frame = frame_;
}

std::vector<Track> Tracker::update(const std::vector<Detection>& dets) {
    frame_++;

    // 1. Прогноз руху: кожен трек "переміщуємо" туди, де він має бути.
    predict_all_tracks();

    // 2. Розділяємо детекції на впевнені (high) і слабкі (low).
    //    Зовсім слабкі (score <= low_thresh_) відкидаємо.
    std::vector<int> high, low;
    for (size_t j = 0; j < dets.size(); j++) {
        if (dets[j].score >= high_thresh_) {
            high.push_back((int)j);
        } else if (dets[j].score > low_thresh_) {
            low.push_back((int)j);
        }
    }

    // 3. Розділяємо треки на "основні" (підтверджені активні та загублені)
    //    і "нові" (ще не підтверджені).
    std::vector<int> main_tracks, new_tracks;
    for (size_t i = 0; i < tracks_.size(); i++) {
        if (tracks_[i].state == TRACKED && !tracks_[i].confirmed) {
            new_tracks.push_back((int)i);
        } else {
            main_tracks.push_back((int)i);
        }
    }

    // 4. ПЕРШЕ зіставлення: основні треки і впевнені детекції.
    std::vector<int> match1 = match_tracks(tracks_, main_tracks, dets, high, match_dist_, true);
    std::vector<bool> high_used(high.size(), false);
    std::vector<int> unmatched_tracks;  // активні треки без пари
    for (size_t k = 0; k < main_tracks.size(); k++) {
        Track& track = tracks_[main_tracks[k]];
        if (match1[k] >= 0) {
            apply_detection(track, dets[high[match1[k]]]);
            high_used[match1[k]] = true;
        } else if (track.state == TRACKED) {
            unmatched_tracks.push_back(main_tracks[k]);
        }
    }

    // 5. ДРУГЕ зіставлення: активні треки без пари і СЛАБКІ детекції.
    //    Слабка детекція зазвичай означає, що об'єкт частково прихований,
    //    тож краще продовжити існуючий трек, ніж загубити його.
    std::vector<int> match2 = match_tracks(tracks_, unmatched_tracks, dets, low, 0.5, false);
    for (size_t k = 0; k < unmatched_tracks.size(); k++) {
        Track& track = tracks_[unmatched_tracks[k]];
        if (match2[k] >= 0) {
            apply_detection(track, dets[low[match2[k]]]);
        } else {
            track.state = LOST;  // не знайшли жодної детекції: трек загубився
        }
    }

    // 6. Нові (непідтверджені) треки і впевнені детекції, що лишилися.
    std::vector<int> high_left;
    for (size_t k = 0; k < high.size(); k++) {
        if (!high_used[k]) {
            high_left.push_back(high[k]);
        }
    }
    std::vector<int> match3 = match_tracks(tracks_, new_tracks, dets, high_left, 0.7, true);
    std::vector<bool> left_used(high_left.size(), false);
    for (size_t k = 0; k < new_tracks.size(); k++) {
        Track& track = tracks_[new_tracks[k]];
        if (match3[k] >= 0) {
            apply_detection(track, dets[high_left[match3[k]]]);  // тепер він підтверджений
            left_used[match3[k]] = true;
        } else {
            track.state = REMOVED;  // з'явився на один кадр і зник: імовірно, помилка детектора
        }
    }

    // 7. Нові об'єкти: впевнені детекції, які нікому не дісталися.
    //    Для створення треку вимагаємо трохи вищий score (high_thresh + 0.1).
    for (size_t k = 0; k < high_left.size(); k++) {
        if (!left_used[k] && dets[high_left[k]].score >= high_thresh_ + 0.1f) {
            start_track(dets[high_left[k]]);
        }
    }

    // 8. Видаляємо загублені треки
    remove_old_tracks();

    // 9. На вихід віддаємо підтверджені треки, які знайшли детекцію зараз.
    return confirmed_tracks();
}

// Кадр без детекції: тільки прогноз руху.
std::vector<Track> Tracker::predict() {
    frame_++;
    predict_all_tracks();
    remove_old_tracks();
    return confirmed_tracks();
}

void Tracker::reset() {
    tracks_.clear();
    frame_ = 0;
    next_id_ = 1;
}

// спільні кроки

// Кожен трек "переміщуємо" туди, де він має бути на цьому кадрі.
// (Для загублених треків висота не змінюється, бо ми не знаємо, чи вона
// росте, чи зменшується.)
void Tracker::predict_all_tracks() {
    for (size_t i = 0; i < tracks_.size(); i++) {
        if (tracks_[i].state != TRACKED) {
            tracks_[i].kf.h.vel = 0.0;
        }
        tracks_[i].kf.predict();
    }
}

// Видаляємо загублені треки, які чекали довше за buffer_ кадрів,
// і всі позначені як REMOVED.
void Tracker::remove_old_tracks() {
    std::vector<Track> alive;
    for (size_t i = 0; i < tracks_.size(); i++) {
        Track& track = tracks_[i];
        if (track.state == LOST && frame_ - track.last_frame > buffer_) {
            track.state = REMOVED;
        }
        if (track.state != REMOVED) {
            alive.push_back(track);
        }
    }
    tracks_ = alive;
}

// Підтверджені треки, які зараз активні (не загублені).
std::vector<Track> Tracker::confirmed_tracks() const {
    std::vector<Track> result;
    for (size_t i = 0; i < tracks_.size(); i++) {
        if (tracks_[i].state == TRACKED && tracks_[i].confirmed) {
            result.push_back(tracks_[i]);
        }
    }
    return result;
}