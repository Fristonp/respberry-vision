# Raspberry Pi Ball Vision

基于 OpenCV 的树莓派小球位置检测与串口输出程序。当前版本针对双 USB
摄像头场景进行了优化：新摄像头负责视觉处理，原摄像头可独立用于网页推流和录像。

## 当前配置

| 项目 | 默认值 |
| --- | --- |
| 视觉摄像头 | `usb-Generic_USB_CAMERA_EP.20CC54K01-video-index0` |
| 分辨率 | 640×480 |
| 摄像头采集帧率 | 60 FPS（MJPEG） |
| 串口 | `/dev/ttyAMA5`，115200 baud |
| 曝光 | 14 ms |
| 增益 | 80 |
| 亮度 | 20 |
| 背光补偿 | 2 |
| α-β 滤波 | alpha=0.25，beta=0.005 |
| 静止死区 | 最大 0.03 cm（0.3 mm） |
| 串口发送频率 | 50 Hz |

> 摄像头的 `/dev/v4l/by-id/` 名称与硬件有关。更换摄像头后需要修改
> `scripts/run_ball_tracker.sh` 和 `ball_tracker.cpp` 中的默认路径。

## 功能

- 沿标定轴线输出带正负号的 X 位置；
- 预测位置附近的小窗口跟踪，丢失后自动扩大搜索范围；
- 主检测失败时使用多轮救援检测和轮廓回退；
- 独立采集线程只保留最新帧，处理跟不上时主动丢弃旧帧；
- 三帧中值滤波、α-β 运动滤波和随速度变化的自适应死区；
- 轴线、中心零点和 ±5 cm 比例校准；
- 50 Hz 二进制串口输出；
- 支持无界面的 headless 运行模式。

## 依赖与编译

推荐使用 Raspberry Pi OS，并安装 CMake、C++ 编译器和 OpenCV：

```bash
sudo apt update
sudo apt install -y build-essential cmake libopencv-dev v4l-utils
```

在项目目录执行：

```bash
cd /home/abc/raspberry-pi-vision
./scripts/build.sh Release
```

生成的主程序为 `build/ball_tracker`。

## 运行

图形界面模式：

```bash
./scripts/run_ball_tracker.sh
```

无界面模式：

```bash
./scripts/run_ball_tracker.sh -H
```

常用参数：

```text
-c DEVICE   摄像头设备路径或编号
-p PATH     串口路径
-b N        波特率
-H          无界面模式
-R          强制重新进行两点轴线标定
-a N        Alpha 滤波增益
-B N        Beta 滤波增益
--axis-cfg  指定标定文件
-h          显示帮助
```

例如指定摄像头和串口：

```bash
./build/ball_tracker \
  -c /dev/v4l/by-id/usb-Generic_USB_CAMERA_EP.20CC54K01-video-index0 \
  -p /dev/ttyAMA5
```

## 标定

标定结果默认保存在 `~/.ballance_axis.cfg`，该文件不会提交到 Git。

### 1. 轴线标定

运行时添加 `-R`：

```bash
./scripts/run_ball_tracker.sh -R
```

按照窗口提示分别记录轴线上 A、B 两点，然后输入 A 到 B 的实际距离。轴线方向由
A 指向 B，并决定 X 的正负方向。

### 2. 中心零点标定

1. 把球放在机械中心并保持静止；
2. 点击 `Ball Tracker` 窗口，使其获得键盘焦点；
3. 按 `C`；
4. 程序采集 15 个有效位置并取平均；
5. 出现 `CENTER SAVED` 后，该位置即为 `X=0`。

此操作只更新中心，不改变轴线角度和厘米比例。

### 3. ±5 cm 比例标定

1. 把球放在准确的 `-5 cm` 位置；
2. 按 `S` 并保持静止，等待第一组 15 帧采样完成；
3. 把球移动到准确的 `+5 cm` 位置；
4. 再按一次 `S` 并保持静止；
5. 出现 `SCALE SAVED` 后完成。

程序使用两点之间的 10 cm 已知距离计算 `cm/px`，并保留现有中心零点。

### 运行快捷键

| 按键 | 功能 |
| --- | --- |
| `C` | 校准中心零点 |
| `S` | 开始/继续 ±5 cm 比例校准 |
| `r` | 重置运动滤波器 |
| `Esc` | 退出程序 |

## 串口协议

V2 数据帧固定为 13 字节：

```text
[AA 55] [seq:u16 LE] [timestamp_ms:u32 LE]
[x:i16 LE] [confidence:u8] [flags:u8] [crc8:u8]
```

- `seq`：递增序号；
- `timestamp_ms`：毫秒时间戳；
- `confidence`：0–100；
- `flags bit0`：位置有效；
- `flags bit1`：真实检测标志；
- `crc8`：对 `seq` 到 `flags` 的 10 字节计算 CRC-8，poly=0x07。

当前树莓派和 STM32 固件采用以下位置约定：

```text
raw_x = round(x_cm × 1000)
x_cm  = raw_x / 1000.0
```

因此当前实际分辨率是 0.01 mm。源码中的历史字段名 `x_0_1mm` 与当前固件约定不一致，
修改倍率前必须同步检查 STM32 解码代码。`int16_t` 对应的位置范围约为 ±32.767 cm。

## 项目结构

```text
ball_tracker.cpp       主程序、采集线程、滤波、标定与显示
ball_detector.*        小球检测与跟踪窗口
axis_detector.*        轴线检测、投影及标定文件
camera.*               V4L2/OpenCV 摄像头配置
kalman_filter.*        Alpha-Beta 位置速度滤波器
serial.*               串口和 V2 帧协议
scripts/               编译、运行和桌面快捷方式脚本
build/                 本机构建产物（Git 忽略）
backups/               本地历史备份（Git 忽略）
```

## 桌面快捷方式

执行：

```bash
./scripts/setup_desktop.sh
```

也可以直接使用树莓派桌面上的“最新版视觉处理（新摄像头 60FPS）”。

## 常见问题

### 摄像头无法打开

```bash
v4l2-ctl --list-devices
ls -l /dev/v4l/by-id/
```

确认新摄像头没有被其他视觉进程占用。原摄像头推流与新摄像头视觉处理可以并行运行。

### 串口无法打开

确认 `/dev/ttyAMA5` 已启用，并确保当前用户属于 `dialout` 组：

```bash
groups
ls -l /dev/ttyAMA5
```

### 画面卡顿或延迟增加

程序会主动丢弃旧帧以降低控制延迟，因此诊断日志中出现 `dropped` 不一定是故障。
摄像头为 60 FPS，而视觉算法实际处理帧率会随检测复杂度变化。

### 欠压或降频

```bash
vcgencmd get_throttled
```

`0x0` 表示本次启动后未检测到欠压或降频。双摄像头运行时建议使用稳定的 5.1 V
电源和短、粗的供电线。
