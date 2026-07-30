#pragma once

#include <string>
#include <cstdint>
#include <termios.h>

// Frame flags
constexpr uint8_t FLAG_VALID          = 0x01;
constexpr uint8_t FLAG_CALIBRATED     = 0x02;
constexpr uint8_t FLAG_TRACKING_LOST  = 0x04;

class Serial {
public:
    Serial();
    ~Serial();

    bool open(const std::string &port, int baudrate = 9600);
    void close();
    bool isOpen() const { return fd_ >= 0; }

    int  readChar();       // returns byte (0-255) or -1 if nothing available
    void writeChar(char c);
    void write3digit(int num);  // send as 3 ASCII digits, e.g. 42 → "042"

    struct Frame {
        float    x_cm;
        float    confidence;
        uint32_t timestamp_us;
        float    v_cm_s;
        uint8_t  flags;
    };

    bool sendFrame(const Frame &f);

private:
    int fd_ = -1;
};
