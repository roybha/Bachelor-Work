// Рамка об'єкта і функція IoU
#pragma once

#include <algorithm>

// Рамка лівий верхній кут (х1, у1) і правий нижній (х2, у2)
struct Box {
    float x1;
    float y1;
    float x2;
    float y2;
};

// Площа рамки, якщо ширина чи висота менше/рівні 0, то площа = 0
inline float box_area(const Box& b) {
    float w = b.x2 - b.x1;
    float h = b.y2 - b.y1;
    if (w <= 0 || h <= 0) {
        return 0.0f;
    }
    return w * h;
}

// ІоU - площа перетину / площа об'єднання
// 0 - рамки не перетинаються
// 1 - рамки збігаються
inline float iou(const Box& a, const Box& b) {
    // Перетин це теж прямокутник, знаходимо його кути.
    float left = std::max(a.x1, b.x1);
    float top = std::max(a.y1, b.y1);
    float right = std::min(a.x2, b.x2);
    float bottom = std::min(a.y2, b.y2);

    float inter_w = right - left;
    float inter_h = bottom - top;
    if (inter_w <= 0 || inter_h <= 0) {
        return 0.0f;  // перетину немає
    }

    float inter_area = inter_w * inter_h;
    float union_area = box_area(a) + box_area(b) - inter_area;
    if (union_area <= 0) {
        return 0.0f;
    }
    return inter_area / union_area;
}