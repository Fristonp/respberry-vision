#include "kalman_filter.hpp"

void AlphaBetaFilter::predict(double dt) {
    x += v * dt;
}

void AlphaBetaFilter::update(double measurement, double dt) {
    if (!initialized) {
        x = measurement;
        v = 0.0;
        initialized = true;
        return;
    }
    double innovation = measurement - x;
    x += alpha * innovation;
    if (dt > 0.0) {
        v += (beta / dt) * innovation;
    }
}

void AlphaBetaFilter::reset() {
    x = 0.0;
    v = 0.0;
    initialized = false;
}
