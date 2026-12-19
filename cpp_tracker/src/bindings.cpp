// "Міст" між Python i C++ (pybind11)
// Описано, які функції і класи з С++ доступні у Python
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <vector>
#include "box.hpp"

namespace py = pybind11;

// iou([x1,y1,x2,y2],[x1,y1,x2,y2]) -> число від 0 до 1
float py_iou(const std::vector<float>& a, const std::vector<float>& b){
    if(a.size() != 4 || b.size() != 4){
      throw std::invalid_argument("рамка має складатися з 4 чисел");
    }
    Box box_a = {a[0], a[1], a[2], a[3]};
    Box box_b = {b[0], b[1], b[2], b[3]};
    return iou(box_a, box_b);
}

PYBIND11_MODULE(mytracker, m) {
    m.doc() = "Простий трекер об'єктів";
    m.def("iou", &py_iou, "IoU двох рамок");
}
