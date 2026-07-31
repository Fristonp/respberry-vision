#pragma once

#include <string>
#include <cstdint>
#include <termios.h>

// V2 Frame flags
constexpr uint8_t FLAG_VALID       = 0x01;  // bit0: valid frame (ball detected or filter initialized)
constexpr uint8_t FLAG_REAL_DETECT = 0x02;  // bit1: 1=real detection / 0=filter prediction

// V2 Frame: 13 bytes @ 50Hz
// [AA 55] [seq:u16 LE] [timestamp_ms:u32 LE] [x_0.1mm:i16 LE] [confidence:u8] [flags:u8] [crc8:u8]
// CRC-8 (poly=0x07 init=0x00) over bytes [2..11] (seq..flags, 10 bytes)

class Serial {
public:
    Serial();
    ~Serial();

    bool open(const std::string &port, int baudrate = 115200);
    void close();
    bool isOpen() const { return fd_ >= 0; }

    int  readChar();       // returns byte (0-255) or -1 if nothing available
    void writeChar(char c);
    void write3digit(int num);  // send as 3 ASCII digits, e.g. 42 -> "042"

    // V2 protocol
    struct FrameV2 {
        uint16_t seq          = 0;
        uint32_t timestamp_ms = 0;
        int16_t  x_0_1mm      = 0;   // position in 0.1mm, signed, LE
        uint8_t  confidence   = 0;   // 0-100
        uint8_t  flags        = 0;   // bit0=valid, bit1=real_detect
    };

    bool sendFrameV2(const FrameV2 &f);

    // Legacy (kept for backward compat)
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
    void writeBytes(const void *data, size_t len);
    static uint8_t crc8(const uint8_t *data, size_t len);
};
