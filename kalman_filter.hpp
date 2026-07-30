#pragma once

struct AlphaBetaFilter {
    double x = 0.0;   // position (cm)
    double v = 0.0;   // velocity (cm/s)
    double alpha = 0.4;
    double beta  = 0.05;
    bool   initialized = false;

    void predict(double dt);
    void update(double measurement, double dt);
    void reset();
};
