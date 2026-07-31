#include "serial.hpp"

#include <fcntl.h>
#include <unistd.h>
#include <cstring>
#include <stdexcept>
#include <iostream>
#include <chrono>

Serial::Serial()  = default;
Serial::~Serial() { close(); }

bool Serial::open(const std::string &port, int baudrate) {
    fd_ = ::open(port.c_str(), O_RDWR | O_NOCTTY | O_NDELAY);
    if (fd_ < 0) {
        std::cerr << "Cannot open serial port: " << port << std::endl;
        return false;
    }

    // Non-blocking reads with 0.1s timeout
    fcntl(fd_, F_SETFL, 0);

    termios options{};
    tcgetattr(fd_, &options);

    speed_t speed = B115200;
    switch (baudrate) {
        case 4800:   speed = B4800;   break;
        case 9600:   speed = B9600;   break;
        case 19200:  speed = B19200;  break;
        case 38400:  speed = B38400;  break;
        case 57600:  speed = B57600;  break;
        case 115200: speed = B115200; break;
        default:     speed = B115200; break;
    }
    cfsetispeed(&options, speed);
    cfsetospeed(&options, speed);

    options.c_cflag |= (CLOCAL | CREAD);
    options.c_cflag &= ~PARENB;        // no parity
    options.c_cflag &= ~CSTOPB;        // 1 stop bit
    options.c_cflag &= ~CSIZE;
    options.c_cflag |= CS8;            // 8 data bits
    options.c_cflag &= ~CRTSCTS;       // no hardware flow control

    options.c_lflag &= ~(ICANON | ECHO | ECHOE | ISIG);  // raw input
    options.c_iflag &= ~(IXON | IXOFF | IXANY);           // no software flow control
    options.c_oflag &= ~OPOST;

    // Read timeout: 1 decisecond
    options.c_cc[VMIN]  = 0;
    options.c_cc[VTIME] = 1;

    tcsetattr(fd_, TCSANOW, &options);
    tcflush(fd_, TCIOFLUSH);

    std::cout << "Serial connected: " << port << " @ " << baudrate << " baud" << std::endl;
    return true;
}

void Serial::close() {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

int Serial::readChar() {
    unsigned char buf;
    int n = read(fd_, &buf, 1);
    if (n <= 0) return -1;
    return buf;
}

void Serial::writeChar(char c) {
    if (fd_ >= 0) write(fd_, &c, 1);
}

void Serial::writeBytes(const void *data, size_t len) {
    if (fd_ >= 0) write(fd_, data, len);
}

void Serial::write3digit(int num) {
    if (num < 0) num = 0;
    if (num > 999) num = 999;
    writeChar(static_cast<char>('0' + (num / 100) % 10));
    writeChar(static_cast<char>('0' + (num / 10) % 10));
    writeChar(static_cast<char>('0' + (num % 10)));
}

// CRC-8, poly=0x07, init=0x00, no reflect, no final XOR
uint8_t Serial::crc8(const uint8_t *data, size_t len) {
    uint8_t crc = 0x00;
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int bit = 0; bit < 8; ++bit) {
            if (crc & 0x80)
                crc = (crc << 1) ^ 0x07;
            else
                crc <<= 1;
        }
    }
    return crc;
}

// V2 protocol: 13-byte binary frame
bool Serial::sendFrameV2(const FrameV2 &f) {
    if (fd_ < 0) return false;

    uint8_t buf[13];

    // Sync header
    buf[0] = 0xAA;
    buf[1] = 0x55;

    // seq (uint16 LE)
    buf[2] = f.seq & 0xFF;
    buf[3] = (f.seq >> 8) & 0xFF;

    // timestamp_ms (uint32 LE)
    buf[4] = f.timestamp_ms & 0xFF;
    buf[5] = (f.timestamp_ms >> 8) & 0xFF;
    buf[6] = (f.timestamp_ms >> 16) & 0xFF;
    buf[7] = (f.timestamp_ms >> 24) & 0xFF;

    // x_0.1mm (int16 LE)
    buf[8] = f.x_0_1mm & 0xFF;
    buf[9] = (f.x_0_1mm >> 8) & 0xFF;

    // confidence (uint8)
    buf[10] = f.confidence;

    // flags (uint8)
    buf[11] = f.flags;

    // CRC-8 over bytes [2..11] (seq through flags, 10 bytes)
    buf[12] = crc8(&buf[2], 10);

    writeBytes(buf, 13);
    return true;
}

// Legacy protocol (kept for backward compatibility)
bool Serial::sendFrame(const Frame &f) {
    if (fd_ < 0) return false;

    unsigned char buf[19];

    buf[0] = 0xAA;
    buf[1] = f.flags;

    memcpy(&buf[2],  &f.x_cm, 4);
    memcpy(&buf[6],  &f.confidence, 4);
    memcpy(&buf[10], &f.timestamp_us, 4);
    memcpy(&buf[14], &f.v_cm_s, 4);

    unsigned char crc = 0;
    for (int i = 0; i < 18; ++i) crc ^= buf[i];
    buf[18] = crc;

    writeBytes(buf, 19);
    return true;
}
