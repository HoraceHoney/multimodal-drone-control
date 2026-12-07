# 7-Inch Long-Endurance Cinema Deadcat — BOM, Wiring & ArduCopter Guide

Complete build checklist pairing the parametric airframe in [cad/README.md](../cad/README.md) with **ArduCopter** and your offboard multimodal control stack in [main.py](../main.py).

---

## 1. Printable Bill of Materials (BOM)

| Qty | Subsystem | Recommended Part / Spec | Est. Weight | Est. Cost (USD) | Notes |
|---|---|---|---|---|---|
| 1 | **Carbon Frame** | Custom CNC 7" Deadcat from [deadcat_frame.scad](../cad/deadcat_frame.scad) (5.5 mm arms, 2.5 mm bottom, 2.0 mm mid/top) + M3 standoffs (`25 mm`) & 12.9-grade M3 hardware | ~210 g | $45–$75 | Includes straps & hardware |
| 4 | **Prop Guards (Print)** | 3D-printed from [prop_guard.scad](../cad/prop_guard.scad) (PA12-CF / PETG-CF / stiff 98A TPU) + 8× M3×10 mm bolts | ~95 g | ~$5 | Removable outdoors |
| 3 | **Mounts (Print)** | [dual_cam_mount.scad](../cad/dual_cam_mount.scad) (95A TPU) + [belly_tof_pod.scad](../cad/belly_tof_pod.scad) (PETG/TPU) | ~28 g | ~$3 | Vibration-isolated front + belly skid |
| 4 | **Motors** | **2806.5 ~1300 KV** (6S, 16×16 mm M3 pattern, e.g., BrotherHobby Avenger / iFlight XING2 / T-Motor Velox) | ~184 g | $80–$110 | Smooth torque for 7" bi-blades |
| 4 | **Propellers** | **7×3.5×2 (7035) Bi-Blade** Glass-Nylon (e.g., HQProp 7×3.5×2 or Gemfan 7035-2) + 1 spare set | ~24 g | $8 | Balance props before cinema runs |
| 1 | **Flight Controller** | **Matek H743-SLIM V3** (30.5×30.5 mm, dual IMU, Baro, ≥7 UARTs, silicone grommets) | ~10 g | $70–$85 | Flashed with `ArduCopter` (`MatekH743`) |
| 1 | **4-in-1 ESC** | **50A–55A 6S BLHeli_32 / AM32** (30.5×30.5 mm, current sensor + TLM) + **1000 µF 35V Low-ESR Cap** | ~22 g | $45–$65 | Solder cap directly across XT60/ESC pads |
| 1 | **GPS + Compass** | **M10 GPS + QMC5883L / IST8310 Compass** (e.g., Matek M10Q-5883 or HGLRC M100-5883) + 45 mm mast | ~12 g | $22–$30 | Elevated at rear `-96 mm` away from VTX |
| 1 | **Indoor Flow + ToF** | **MicoAir MTF-01** (Optical Flow + 8 m ToF LiDAR) | ~4 g | $25–$30 | Set protocol to `mav-apm` (`mav_id=200`) |
| 1 | **RC Safety Link** | **ExpressLRS (ELRS) 2.4 GHz Diversity RX** (e.g., RadioMaster RP3) + ELRS TX Radio | ~5 g | $20 (RX) | Always-on manual/Loiter override |
| 1 | **CV Analog Cam** | **19×19 mm Micro Analog FPV Cam** (e.g., Caddx Ratel 2, NTSC) | ~6 g | $25–$30 | Streams frames for YOLOv8/MediaPipe |
| 1 | **Analog VTX + RX** | **5.8 GHz 25–400 mW VTX** (IRC Tramp/SmartAudio) + **USB UVC 5.8 GHz Receiver** for laptop | ~16 g (air) | $45–$60 | Plugs into laptop as standard webcam |
| 1 | **MAVLink Radio** | **SiK Telemetry Radio V3** (915 MHz Americas / 433 MHz EU-Asia, 100–500 mW air+ground pair) | ~16 g (air) | $35–$50 | Bidirectional MAVLink (`57600` baud) |
| 1 | **Cinema Camera** | **GoPro Hero 11/12/13 or DJI Osmo Action 4/5** (records 4K locally to SD card) | ~155 g | *(user-owned)* | Decoupled from CV stream |
| 1–2 | **Battery Pack** | **6S1P 21700 Molicel P45B (4500 mAh, 45A CDR)** or P50B (5000 mAh) + XT60 + 2× Kevlar straps | ~435 g | $55–$75 | **Must** be high-CDR (≥40A) cells |

**Weight & Endurance Summary:**
- **Dry Weight:** ~760 g (with prop guards) / ~665 g (without prop guards)
- **AUW (with 6S1P P45B):** ~1,195 g (with guards) / ~1,100 g (outdoors, no guards)
- **Estimated Cinema Flight Time:** ~28–33 min (with guards) / ~32–36+ min (outdoors, no guards)

---

## 2. Matek H743-SLIM V3 Pin-by-Pin Wiring Map

> **Important ArduPilot Rule:** On the `MatekH743` target, logical `SERIALx` numbers in Mission Planner/QGC do **not** match the silkscreen `UART` numbers! Use this exact table:

| Peripheral | FC Physical Port / Pads | ArduPilot Port | Protocol / Baud | Power Rail |
|---|---|---|---|---|
| **4-in-1 ESC (M1–M4 + VBAT + Curr)** | 8-pin JST-SH ESC Header (`S1–S4`, `G`, `Vbat`, `Curr`, `Rx4`) | `SERIAL6` (`UART4` RX4 for ESC TLM) | DShot600 (`S1–S4`), ESC TLM = `16` | Battery `VBAT` |
| **SiK Telemetry Radio** *(MAVLink)* | **UART7** (`TX7`, `RX7`, `CTS7`, `RTS7`, `5V`, `G`) | `SERIAL1` | `PROTOCOL = 2` (MAVLink2), `BAUD = 57` | `5V` BEC (≥1A) |
| **M10 GPS + Compass** | **UART2** (`TX2`, `RX2`) + **I2C1** (`DA1`, `CL1`) | `SERIAL3` | `PROTOCOL = 5` (GPS), Auto-baud | `4V5` / `5V` |
| **MicoAir MTF-01** *(Flow + ToF)* | **UART3** (`TX3`, `RX3`) | `SERIAL4` | `PROTOCOL = 1` (MAVLink1), `BAUD = 115` | `5V` |
| **ELRS 2.4 GHz Receiver** *(CRSF)* | **UART6** (`TX6`, `RX6`) | `SERIAL7` | `PROTOCOL = 23` (RCIN), set `BRD_ALT_CONFIG = 1` if needed | `4V5` (powered on USB too!) |
| **5.8 GHz Analog VTX + Cam** | `CAM` pad + `VTX` pad + **UART8** (`TX8` for Tramp/SmartAudio) | `SERIAL5` | `PROTOCOL = 3` (SmartAudio) or `4` (Tramp) | `9V` / `Vx` filtered BEC |

*Note:* Always cross **TX → RX** and **RX → TX** on every UART connection (ESC telemetry `TLM` goes to `RX4` only).

---

## 3. Pre-Flight Hardware & Bench Checklist

1. **Smoke Stopper First:** Power on for the first time through a current-limiting smoke stopper **with propellers removed**.
2. **MTF-01 Pre-Config:** Connect MTF-01 via USB-TTL to **MicoAssistant**, set protocol to **`mav-apm`**, and set `mav_id = 200` (avoids MAVLink ID conflict on ArduPilot 4.5+).
3. **Motor Order & Spin Direction (ArduCopter Quad-X):**
   - **M1 (Front-Right):** CCW
   - **M2 (Rear-Left):** CCW
   - **M3 (Front-Left):** CW
   - **M4 (Rear-Right):** CW
   - Verify spin direction in Mission Planner *Motor Test* (props off!), then confirm **Deadcat motor mixing** via `FRAME_CLASS = 1`, `FRAME_TYPE = 1` (or custom `12`/Betaflight X / Deadcat motor factor tuning if CG is shifted).
4. **Calibrations:**
   - Accelerometer (6-axis level & orientation)
   - Compass (outdoor away from rebar/power lines; verify heading matches physical nose)
   - Radio calibration + Flight Mode switch (`LOITER`, `ALT_HOLD`, `GUIDED`)
   - EKF Source Switch (`RC7_OPTION = 90`: Low = Outdoor GPS `EK3_SRC1`, High = Indoor Optical Flow `EK3_SRC2`)
   - Battery Voltage & Current Monitor (`BATT_MONITOR = 4`, calibrated with multimeter + wattmeter)
5. **Li-Ion Voltage Safety (Crucial!):**
   - Unlike LiPo (3.5 V/cell empty), **6S Molicel P45B Li-Ion** runs safely down to ~3.0–3.2 V/cell under load:
     - `BATT_LOW_VOLT = 19.8` (3.30 V/cell — triggers RTL/Land warning)
     - `BATT_CRT_VOLT = 18.6` (3.10 V/cell — forces immediate Land)
   - Also update `safety.low_battery_pct` in [config/default.yaml](../config/default.yaml) to match your telemetry scale.

---

## 4. Connecting to Your `Drone cam` Software Stack

1. **Plug in hardware on laptop:**
   - **USB UVC 5.8 GHz Receiver** → appears as a Windows webcam device (`camera.source: 1` or `2` in [config/default.yaml](../config/default.yaml)).
   - **SiK Ground Telemetry Radio** → appears as a Windows COM port (e.g. `COM5` at `57600` baud).
2. **Important `config/default.yaml` adjustments for live flight:**
   - Set `backend.type: "mavlink"`
   - Set `camera.flip_horizontal: false` *(never mirror live FPV frames—mirroring reverses yaw control!)*
   - Forward the COM port to UDP `14540` (via MAVProxy: `mavproxy.py --master=COM5,57600 --out=udp:127.0.0.1:14540`) **or** set `backend.mavlink_url: "COM5"` (with baud update in `MavlinkBackend`).
3. **Test Ladder (Never skip steps):**
   - **Step A:** Props off on bench → verify `LOCAL_POSITION_NED` + `SYS_STATUS` heartbeat and `GUIDED` mode switch.
   - **Step B:** Manual `LOITER` flight outdoors (no CV control) → tune hover throttle (`MOT_THST_HOVER`) and verify ~28–33 min endurance & jello-free GoPro footage.
   - **Step C:** Hover in `GUIDED` with finger on RC `LOITER` override switch → test gentle voice/gesture nudges at `0.4 m/s`.
   - **Step D:** Enable `CV_TRACKER` follow mode in open space before trying indoor Optical Flow mode.
