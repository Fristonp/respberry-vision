#include "serial.hpp"

#include <fcntl.h>
#include <unistd.h>
#include <cstring>
#include <stdexcept>
#include <iostream>

Serial::Serial()  = default;
Serial::~Serial() { close(); }

bool Serial::open(const std::string &port, int baudrate) {
    fd_ = ::open(port.c_str(), O_RDWR | O_NOCTTY | O_NDELAY);
    if (fd_ < 0) {
        std::cerr << "无法打开串口: " << port << std::endl;
        return false;
    }

    // Non-blocking reads with 0.1s timeout
    fcntl(fd_, F_SETFL, 0);

    termios options{};
    tcgetattr(fd_, &options);

    speed_t speed = B9600;
    switch (baudrate) {
        case 4800:   speed = B4800;   break;
        case 9600:   speed = B9600;   break;
        case 19200:  speed = B19200;  break;
        case 38400:  speed = B38400;  break;
        case 57600:  speed = B57600;  break;
        case 115200: speed = B115200; break;
        default:     speed = B9600;   break;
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

    std::cout << "已连接 " << port << std::endl;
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

void Serial::write3digit(int num) {
    if (num < 0) num = 0;
    if (num > 999) num = 999;
    writeChar(static_cast<char>('0' + (num / 100) % 10));
    writeChar(static_cast<char>('0' + (num / 10) % 10));
    writeChar(static_cast<char>('0' + (num % 10)));
}

bool Serial::sendFrame(const Frame &f) {
    if (fd_ < 0) return false;

    unsigned char buf[19];

    // Sync byte
    buf[0] = 0xAA;

    // Flags
    buf[1] = f.flags;

    // x_cm (float32 LE)
    memcpy(&buf[2], &f.x_cm, 4);

    // confidence (float32 LE)
    memcpy(&buf[6], &f.confidence, 4);

    // timestamp_us (uint32 LE)
    memcpy(&buf[10], &f.timestamp_us, 4);

    // v_cm_s (float32 LE)
    memcpy(&buf[14], &f.v_cm_s, 4);

    // CRC8 = XOR of preceding 18 bytes
    unsigned char crc = 0;
    for (int i = 0; i < 18; ++i) {
        crc ^= buf[i];
    }
    buf[18] = crc;

    ssize_t written = write(fd_, buf, 19);
    return (written == 19);
}
