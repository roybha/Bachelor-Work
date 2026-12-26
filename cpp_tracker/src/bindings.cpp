// "Міст" між Python i C++ (pybind11)
// Описано, які функції і класи з С++ доступні у Python
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <vector>
#include "assignment.hpp"
#include "box.hpp"
#include "tracker.hpp"

namespace py = pybind11;

//Масив numpy з float32
using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;

//  IoU ([x1,y1,x2,y2],[x1,y1,x2,y2]) -> число від 0 до 1
float py_iou(const std::vector<float>& a, const std::vector<float>& b){
    if(a.size() != 4 || b.size() != 4){
      throw std::invalid_argument("рамка має складатися з 4 чисел");
    }
    Box box_a = {a[0], a[1], a[2], a[3]};
    Box box_b = {b[0], b[1], b[2], b[3]};
    return iou(box_a, box_b);
}

// перетворення numpy <-> C++
// Масив форми (N, 6): x1, y1, x2, y2, score, cls -> список Detection
std::vector<Detection> array_to_detections(FloatArray arr) {
    std::vector<Detection> dets;
    if (arr.size() == 0) {
        return dets;
    }
    if(arr.ndim() != 2 || arr.shape(1) != 6){
        throw std::invalid_argument("очікується масив форми (N, 6)");
    }
    auto a = arr.unchecked<2>();
    for(py::ssize_t i = 0; i < arr.shape(0); i++){
        Detection d;
        d.box = Box {a(i, 0), a(i, 1), a(i, 2), a(i, 3)};
        d.score = a(i, 4);
        d.cls = (int)a(i, 5);
        dets.push_back(d);
    }
    return dets;
}

// Список Track -> масив форми (M, 7): id, x1, y1, x2, y2, score, cls
py::array_t<float> tracks_to_array(const std::vector<Track>& tracks) {
    py::array_t<float> arr({(py::ssize_t)tracks.size(), (py::ssize_t)7});
    auto r = arr.mutable_unchecked<2>();
    for (size_t i = 0; i < tracks.size(); i++){
        const Track& t = tracks[i];
        r(i, 0) = (float)t.id;
        Box b = t.box();
        r(i, 1) = b.x1;
        r(i, 2) = b.y1;
        r(i, 3) = b.x2;
        r(i, 4) = b.y2;
        r(i, 5) = t.score;
        r(i, 6) = (float)t.cls;
    }
    return arr;
}
// Обгортка, що приймає і вертає масиви numpy
class PyTracker {
public:
    PyTracker(float high_thresh, float low_thresh, float match_dist, int buffer)
        : tracker_(high_thresh, low_thresh, match_dist, buffer) {}
    py::array_t<float> update(FloatArray dets) {
        return tracks_to_array(tracker_.update(array_to_detections(dets)));
    }
    // Кадр без детектора
    py::array_t<float> predict() { return tracks_to_array(tracker_.predict()); }

    void reset() { tracker_.reset(); }
    PyTracker copy() const {return *this;}
private:
    Tracker tracker_;
};

PYBIND11_MODULE(mytracker, m) {
    m.doc() = "Простий трекер об'єктів";
    m.def("iou", &py_iou, "IoU двох рамок");
    m.def("solve_assignment", &solve_assignment, py::arg("cost"), py::arg("max_cost"),
          "Підбір пар з мінімальною сумою цін (угорський алгоритм)");

    py::class_<PyTracker>(m, "Tracker")
         .def(py::init<float, float, float, int>(), py::arg("high_thresh") = 0.5f,
             py::arg("low_thresh") = 0.1f, py::arg("match_dist") = 0.8f,
             py::arg("buffer") = 30)
        .def("update", &PyTracker::update, py::arg("dets"))
        .def("predict", &PyTracker::predict)
        .def("reset", &PyTracker::reset)
        .def("copy", &PyTracker::copy, "Незалежна копія трекера з усім станом")
        .def("__copy__", &PyTracker::copy)
        .def("__deepcopy__", [](const PyTracker& t, py::dict) { return t; });
}
