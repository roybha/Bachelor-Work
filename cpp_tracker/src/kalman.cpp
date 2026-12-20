// kalman.cpp
#include "kalman.hpp"

// Скільки шуму допускаємо відносно висоти об'єкта. Це значення з оригінального
// ByteTrack: чим більший об'єкт, тим більша абсолютна похибка у пікселях.
static const double POS_WEIGHT = 1.0 / 20;
static const double VEL_WEIGHT = 1.0 / 160;

// Kalman1D
void Kalman1D::init(double z, double pos_std, double vel_std) {
    pos = z;
    vel = 0.0;
    p_pp = pos_std * pos_std;
    p_pv = 0.0;
    p_vp = 0.0;
    p_vv = vel_std * vel_std;
}

void Kalman1D::predict(double pos_noise_std, double vel_noise_std) {
    // Нова оцінка: просто зсуваємося на швидкість
    pos = pos + vel;

    // Невпевненість росте (формула F * P * F^T + шум для рівномірного руху)
    double new_pp = p_pp + p_pv + p_vp + p_vv + pos_noise_std * pos_noise_std;
    double new_pv = p_pv + p_vv;
    double new_vp = p_vp + p_vv;
    double new_vv = p_vv + vel_noise_std * vel_noise_std;
    p_pp = new_pp;
    p_pv = new_pv;
    p_vp = new_vp;
    p_vv = new_vv;
}

void Kalman1D::update(double z, double meas_noise_std) {
    // S - загальна невпевненість "прогноз + вимір"
    double s = p_pp + meas_noise_std * meas_noise_std;

    // Коефіцієнти довіри до виміру (від 0 до 1):
    // чим більша невпевненість прогнозу, тим більше k_pos і тим сильніше
    // оцінка "стрибає" до виміру.
    double k_pos = p_pp / s;
    double k_vel = p_vp / s;

    double innovation = z - pos;  // наскільки вимір відрізняється від прогнозу
    pos = pos + k_pos * innovation;
    vel = vel + k_vel * innovation;

    // Після виправлення невпевненість зменшується
    double new_pp = p_pp - k_pos * p_pp;
    double new_pv = p_pv - k_pos * p_vp;
    double new_vp = p_vp - k_vel * p_pp;
    double new_vv = p_vv - k_vel * p_vp;
    p_pp = new_pp;
    p_pv = new_pv;
    p_vp = new_vp;
    p_vv = new_vv;
}

// BoxKalman
// Рамка -> числа cx, cy, a, h
static void box_to_numbers(const Box& box, double& cx, double& cy, double& a, double& h) {
    double w = box.x2 - box.x1;
    h = box.y2 - box.y1;
    cx = box.x1 + w / 2;
    cy = box.y1 + h / 2;
    if (h < 1e-6) {
        h = 1e-6;  // щоб не ділити на нуль
    }
    a = w / h;
}

void BoxKalman::init(const Box& box) {
    double x, y, ratio, height;
    box_to_numbers(box, x, y, ratio, height);

    // Початкова невпевненість залежить від висоти об'єкта
    double pos_std = 2 * POS_WEIGHT * height;
    double vel_std = 10 * VEL_WEIGHT * height;
    cx.init(x, pos_std, vel_std);
    cy.init(y, pos_std, vel_std);
    h.init(height, pos_std, vel_std);
    a.init(ratio, 1e-2, 1e-5);  // співвідношення сторін майже не змінюється
}

void BoxKalman::predict() {
    double height = h.pos;  // розмір шуму беремо від поточної висоти
    double pos_noise = POS_WEIGHT * height;
    double vel_noise = VEL_WEIGHT * height;
    cx.predict(pos_noise, vel_noise);
    cy.predict(pos_noise, vel_noise);
    h.predict(pos_noise, vel_noise);
    a.predict(1e-2, 1e-5);
}

void BoxKalman::update(const Box& box) {
    double x, y, ratio, height;
    box_to_numbers(box, x, y, ratio, height);

    double meas_noise = POS_WEIGHT * h.pos;  // довіра до детекції (від висоти ДО оновлення)
    cx.update(x, meas_noise);
    cy.update(y, meas_noise);
    h.update(height, meas_noise);
    a.update(ratio, 1e-1);
}

Box BoxKalman::box() const {
    double w = a.pos * h.pos;
    Box result;
    result.x1 = (float)(cx.pos - w / 2);
    result.y1 = (float)(cy.pos - h.pos / 2);
    result.x2 = (float)(cx.pos + w / 2);
    result.y2 = (float)(cy.pos + h.pos / 2);
    return result;
}
