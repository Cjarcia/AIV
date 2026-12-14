# AIV: Autonomous Improving Vehicle

ECE 528L Final Project, Fall 2026
Cristian Garcia

<img src="images/robot_front.jpg" alt="Front view of the robot with the LD19 lidar mounted on a wooden deck above the MSP432 LaunchPad" width="420">

## Project Overview

AMV is the TI-RSLK MAX robot from the lab kit with two parts added: an LD19 2D lidar on top and an HC-05 Bluetooth module. The robot streams 360° lidar scans to a laptop, I drive it with the keyboard and record what the lidar saw alongside the key I was pressing, and a small neural network trained on those recordings learns to drive it.

The question behind the project: can a robot learn obstacle avoidance by copying a human driver instead of following hand-written if-else rules? This approach is called behavior cloning. The model learns when to turn and which way to turn from about 17,000 recorded scans of my own driving.

The work is split between three machines:

- **MSP432P401R (on the robot):** reads the lidar, drives the motors, handles the bump switches and runs the safety stop. Everything time-critical stays here.
- **Laptop (Python):** shows the live scan in 3D, sends driving commands, records training data and runs the trained model in autopilot mode.
- **Desktop (RTX 3070):** trains the model with PyTorch.

### Hardware

| Part | Role |
|---|---|
| TI MSP-EXP432P401R LaunchPad | Main microcontroller, ARM Cortex-M4F at 48 MHz |
| TI-RSLK MAX chassis (Pololu Romi) | Two 120:1 gearmotors, two DRV8838 motor drivers, six bump switches |
| LDROBOT LD19 | 2D lidar, 360° scan at 10 Hz, UART output at 230400 baud |
| HC-05 | Bluetooth Classic module using the Serial Port Profile (SPP), shows up on the laptop as a COM port |
| Laptop | Runs the viewer, recording and autopilot scripts |
| Desktop with RTX 3070 | Model training |

## System Architecture

<img src="images/robot_angle.jpg" alt="The robot from an angle showing the lidar deck, the LaunchPad and the wheels" width="360">

### Block diagram

```mermaid
flowchart LR
    LD19["LD19 lidar<br/>360°, 10 Hz"] -- "UART 230400" --> A2

    subgraph MSP["MSP432P401R"]
        A2["EUSCI_A2<br/>RX interrupt"]
        A3["EUSCI_A3<br/>HC-05 link"]
        A0["EUSCI_A0<br/>printf debug"]
        LOOP["Main loop<br/>parse, send, drive"]
        TA0["Timer_A0<br/>PWM"]
        P4["Port 4<br/>bump interrupts"]
    end

    A3 <-- "UART 115200" --> HC05["HC-05"]
    HC05 <-- "Bluetooth SPP" --> LAPTOP["Laptop<br/>3D view, recording, autopilot"]
    TA0 --> MOTORS["2 × DRV8838<br/>left / right motor"]
    BUMPS["6 bump switches"] --> P4
    LAPTOP -- "CSV recordings" --> DESKTOP["Desktop RTX 3070<br/>PyTorch training"]
    DESKTOP -- "trained model" --> LAPTOP
```

### How one scan moves through the system

```mermaid
sequenceDiagram
    participant L as LD19
    participant I as ISR (EUSCI_A2)
    participant M as Main loop
    participant A as Laptop app
    participant N as Neural net
    L->>I: byte, about every 57 µs
    I->>M: ring buffer (1024 B)
    M->>M: LD19_Process(): header, CRC8, 12 points
    M->>M: full rotation → 360 bins
    M->>A: Send_Lidar_Frame(), 148 B over HC-05
    A->>A: FrameReader.feed()
    A->>N: probs(72 distances)
    N-->>A: e.g. LEFT 72%
    A->>A: decide(): 3 frames agree?
    A->>M: "LEFT\n" over HC-05
    M->>M: Motor_Left()
```

This loop runs about ten times a second.

### Design choices

**Super loop with interrupts, no RTOS.** The robot has three things happening at once: lidar bytes arriving, Bluetooth commands arriving and bump switches getting hit. Each interrupt only grabs data or sets a flag, and the main loop does the slow work (parsing, printing, driving). That kept the timing simple enough that an RTOS wasn't needed.

**Lidar bytes go into a ring buffer from an RX interrupt.** At 230400 baud the LD19 sends a byte about every 57 µs and never stops. Polling would lose bytes any time the main loop was busy with a `printf` or a delay. `EUSCIA2_IRQHandler()` copies each byte into a 1024-byte ring buffer and returns, and `LD19_Process()` decodes packets from the buffer whenever the main loop gets to it.

**Each scan is shrunk to 72 values before it goes over Bluetooth.** The MSP432 keeps a full 360-bin scan (one distance per degree), but sends only 72 values, one per 5°, keeping the closest reading in each group. A frame is 148 bytes. At 10 frames per second that is 1,480 bytes/s, which does not fit through the HC-05's default 9600 baud (960 bytes/s), so the module was reconfigured to 115200 baud, where a frame takes about 13 ms.

**Binary frames up, text commands down.** Lidar frames are binary to keep them small. Commands from the laptop are plain text lines (`FORWARD`, `LEFT`, `RIGHT`, `STOP`), so the whole link could be tested by typing into PuTTY before any Python was written. Both travel over the same Bluetooth connection.

**Safety stays on the microcontroller.** The robot stops on its own if it is driving forward and something comes within 250 mm of the front, and the bump switches trigger a back-up-and-turn routine. Neither depends on the laptop or the model, so they still work if Bluetooth drops or the model makes a bad call.

**The model trains on the GPU but runs on the laptop in plain numpy.** The network is small (72 → 32 → 16 → 3, 2,915 weights), so the laptop does not need PyTorch to run it.

## Interfaces and Peripherals

| Peripheral | Used for | Settings |
|---|---|---|
| EUSCI_A2 (UART) | LD19 lidar, receive only | 230400 baud, RX interrupt, NVIC IRQ 18, priority 2 |
| EUSCI_A3 (UART) | HC-05 Bluetooth | 115200 baud, polled (only read when a byte is waiting) |
| EUSCI_A0 (UART) | `printf` to the PC over USB | 115200 baud, debugging only |
| Timer_A0 | Motor PWM, two channels | Period of 15,000 counts |
| Port 4 GPIO | Six bump switches | Pull-ups, edge-triggered interrupts |
| Ports 2, 3, 5 GPIO | RGB LED, motor direction and motor sleep | Outputs |
| Clock system | CPU and peripheral clocks | MCLK 48 MHz, SMCLK 12 MHz (clocks all three UARTs) |

### Lidar baud rate

All UARTs run from the 12 MHz SMCLK. For the lidar:

$$N = \frac{12{,}000{,}000}{230{,}400} = 52.08$$

Since $N > 16$, the UART uses oversampling mode, with the values from the baud rate table in the MSP432 Technical Reference Manual:

| Register field | Value |
|---|---|
| UCOS16 | 1 |
| UCBRx (`BRW`) | $\lfloor 52.08 / 16 \rfloor = 3$ |
| UCBRFx | $\lfloor (3.255 - 3) \times 16 \rfloor = 4$ |
| UCBRSx | 0x02 (from the fractional part 0.083) |
| `MCTLW` | 0x0241 |

### Pin connections

| Pin | Connected to | Function |
|---|---|---|
| P3.2 | LD19 Tx (white wire) | UCA2RXD, lidar data in |
| P9.6 | HC-05 TXD | UCA3RXD, commands in |
| P9.7 | HC-05 RXD | UCA3TXD, frames out |
| P2.6 / P2.7 | Right / left motor | PWM, TA0.3 / TA0.4 |
| P5.5 / P5.4 | Right / left motor | Direction |
| P3.6 / P3.7 | Right / left motor | Sleep (enable) |
| P4.0, 4.2, 4.3, 4.5, 4.6, 4.7 | Bump switches | Inputs with interrupts, active low |
| P1.2 / P1.3 | USB to PC | UCA0, `printf` |
| 5 V / GND | LD19 (green / yellow) and HC-05 | Power from the motor board's 5 V rail |
| GND | LD19 PWM (black wire) | Holds the lidar at its default 10 Hz spin |

On this lidar the black wire is the PWM speed input, not ground. Grounding it keeps the motor at the built-in 10 Hz speed.

<img src="images/robot_wiring.jpg" alt="Close-up of the jumper wires from the LD19 and HC-05 plugged into the LaunchPad header" width="360">

### LD19 packet format

Each packet is 47 bytes, little-endian, and holds 12 measurements:

| Bytes | Field |
|---|---|
| 0–1 | Header `0x54`, length byte `0x2C` |
| 2–3 | Rotation speed (degrees per second) |
| 4–5 | Start angle (0.01° units) |
| 6–41 | 12 × (distance in mm, 2 bytes; intensity, 1 byte) |
| 42–43 | End angle (0.01° units) |
| 44–45 | Timestamp (ms) |
| 46 | CRC8, polynomial 0x4D |

### Robot-to-laptop frame format

Sent by `Send_Lidar_Frame()` once per rotation:

| Bytes | Field |
|---|---|
| 0–1 | Start marker `0xAA 0x55` |
| 2 | Count (72) |
| 3–146 | 72 distances in mm, `uint16`, little-endian. Bin 0 is straight ahead, bins go clockwise in 5° steps |
| 147 | Checksum: sum of bytes 2–146, low 8 bits |

## Software

### MSP432 firmware (C, Code Composer Studio)

| File | What it does |
|---|---|
| `main.c` | Main loop: decodes lidar scans, sends frames, reads commands, runs the lidar safety stop and collision handling |
| `src/LD19_Lidar.c` | LD19 driver: EUSCI_A2 setup, RX interrupt, ring buffer, packet parser, CRC check, 360-bin scan |
| `src/BLE_UART.c` | HC-05 driver on EUSCI_A3 (the file keeps its Lab 4 name): init with a baud rate argument, send and receive, line reading |
| `src/Motor.c`, `src/Timer_A0_PWM.c` | Motor direction, sleep and PWM |
| `src/Bumper_Switches.c` | Bump switch setup and Port 4 interrupt |
| `src/EUSCI_A0_UART.c` | `printf` over USB |
| `src/Clock.c`, `src/CortexM.c`, `src/GPIO.c`, `src/SysTick_Interrupt.c` | Course support drivers |

Main functions worth knowing:

- `EUSCIA2_IRQHandler()` stores each lidar byte in the ring buffer and returns.
- `LD19_Process()` finds packets in the buffer, checks the CRC and returns 1 when a full rotation is ready.
- `LD19_Get_Sector_Min(center, half_width)` returns the closest reading within a range of angles. `LD19_Get_Sector_Min(0, 20)` is the front distance used by the safety stop.
- `Send_Lidar_Frame()` packs the latest scan into a 148-byte frame and sends it to the HC-05.
- `Bumper_Switches_Handler()` sets the collision flag and stops the motors. It ignores further hits until `Handle_Collision()` finishes, because the switches bounce and each bounce fires the interrupt again.
- `HC05_Configure()` is a one-time setup routine. With `CONFIGURE_HC05` set to 1 and the HC-05 in AT mode, it sends `AT+UART=115200,0,0`.

### Laptop and desktop (Python, `laptop/` folder)

| File | What it does |
|---|---|
| `ld19_viewer.py` | 2D viewer for the lidar on its USB adapter. Used to test the lidar before writing any C |
| `ld19_3d.py` | RViz-style 3D viewer for the lidar on its USB adapter |
| `robot_link.py` | First version of the Bluetooth app with a 2D view |
| `robot_link_3d.py` | Main app: live 3D view over Bluetooth, keyboard driving, recording, autopilot |
| `train_model.py` | Training script in numpy (CPU) |
| `train_model_torch.py` | Same training in PyTorch on the GPU, exports the same file format |
| `autopilot_model.npz` | The trained model loaded by `robot_link_3d.py` |

Main functions worth knowing:

- `FrameReader.feed()` splits the Bluetooth byte stream into binary lidar frames and text lines from the robot. It syncs on `0xAA 0x55`, checks the checksum and skips forward one byte at a time after a bad frame.
- `Autopilot.probs()` runs the network on one frame using the same preprocessing as training.
- `Autopilot.decide()` only sends a new command once three frames in a row agree, which stops the robot from flickering between commands.
- `load_recording()` cleans a recording: it drops frames right after a lidar dropout, frames with too many empty readings, and STOP and BACKWARD rows (the autopilot only steers).
- `with_mirror()` flips every scan left to right and swaps LEFT and RIGHT, doubling the data and balancing my turns.
- `train_net()` trains the network with the Adam optimizer and class weights so the rarer turn commands still count.

### Running it

Install the Python packages once:

```bash
py -m pip install pyserial numpy matplotlib pyqtgraph PyOpenGL PyQt5
```

1. Flash the CCS project to the LaunchPad with `CONFIGURE_HC05` set to 0.
2. Pair the HC-05 with the laptop (PIN 1234) and find its **Outgoing** COM port under More Bluetooth settings → COM Ports.
3. Run the app with that port:
   ```bash
   py robot_link_3d.py COM8
   ```
4. Click the 3D view, then use the keys:

| Key | Action |
|---|---|
| ↑ ↓ ← → or W A S D | Drive |
| Space | Stop (also turns autopilot off) |
| R | Start or stop recording to `drive_<date>_<time>.csv` |
| P | Autopilot on or off |
| G | Turn the robot's LED green (link test) |
| Q | Quit (sends STOP first) |

To retrain after adding recordings, put the clean CSV files in a `data` folder and run either:

```bash
py train_model.py data                          # CPU, numpy
py -3.12 train_model_torch.py data --balance 0.7  # GPU, PyTorch
```

Then copy the new `autopilot_model.npz` next to `robot_link_3d.py`.

## Testing and Verification

Each stage was tested before the next one was added, so a failure could only come from the newest part.

| Stage | How it was tested | Result |
|---|---|---|
| LD19 alone | `ld19_viewer.py` over the lidar's USB adapter | 10 Hz scans, 0 CRC errors, room outline visible |
| Lidar driver on the MSP432 | Distances printed to PuTTY over USB, hand held in front of the lidar | Front reading fell from about 2,400 mm to about 260 mm with the hand in front. The overflow counter stopped rising after startup |
| Bluetooth link | Frame and error counters in the 3D app | 10.2 frames/s, 0 bad frames, `OK:` replies to every command |
| HC-05 baud change | `HC05_Configure()` output in PuTTY | Module read back 115200 |
| Recordings | Rate, gaps and empty angles checked per file before training | Found two hardware problems (below) |
| Model | Leave-one-recording-out testing | Results below |

<img src="images/putty_lidar.png" alt="PuTTY output from the MSP432 listing front, left, right and back distances, with the front value dropping when a hand covers the lidar" width="520">

### Problems found and fixed

- **Lidar blind spot.** Checking the recordings angle by angle showed the lidar returned nothing between 90° and 135° most of the time. Something next to the lidar was blocking that side. Moving the wiring and the HC-05 below the lidar's scan plane fixed it, and the recordings made before the fix were left out of training.
- **Lidar dropouts from low batteries.** Some recordings had gaps of up to 13 seconds that started right after motor commands. When the motors started, weak batteries let the 5 V rail sag and the lidar restarted. Fresh batteries fixed it, and `load_recording()` skips the frames around any remaining gaps.
- **Bump switch bounce.** The collision routine kept getting cut short because every bounce fired the interrupt again and stopped the motors mid-backup. The handler now ignores new hits until the current collision has been handled.
- **Wrong labels after a safety stop.** When the robot stopped itself, the recording still said FORWARD, which would have taught the model to drive into walls. The app now records STOP when the robot reports `Lidar stop` or `Collision handled`.

### Model results

The model is tested by holding out one whole recording at a time and training on the rest. Frames a tenth of a second apart are nearly identical, so a random split would put almost the same scans in both the training and test sets and inflate the score.

Trained on 10 recordings (16,862 usable frames) with `--balance 0.7`:

| Metric | Result |
|---|---|
| Commands that match mine on unseen recordings | 68% (random guessing: 33%) |
| Balanced accuracy across FORWARD, LEFT, RIGHT | 51% |
| Turns in the same direction I turned | 65% (coin flip: 50%) |

How often each of us turned, by distance to the nearest object ahead:

<img src="images/results_turn_rate.png" alt="Bar chart: under 400 mm I turned 43% of the time and the model 70%; 400 to 700 mm, 18% and 33%; 700 to 1200 mm, 15% and 13%; over 1200 mm, 12% and 4%" width="560">

| Nearest object ahead | I turned | Model turns |
|---|---|---|
| Under 400 mm | 43% | 70% |
| 400–700 mm | 18% | 33% |
| 700–1200 mm | 15% | 13% |
| Over 1200 mm | 12% | 4% |

The model drives straight when the path is clear and turns more as obstacles get closer. Up close it is more cautious than I was, which was tuned on purpose with the class weighting. Its turn direction matches mine 65% of the time. When I checked my own recordings, I turned away from the closer side only 65–84% of the time, so the model is about as consistent as the driving it learned from.

## Project Demonstration

<img src="images/app_3d.png" alt="The laptop app's 3D view showing the robot at the center of a floor grid with lidar points around it and a side panel with distances, command, frame rate and error count" width="640">

### Videos

- [Demo: driving with the live lidar view](https://youtu.be/4dASwALXF4s)
