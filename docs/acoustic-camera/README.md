# Acoustic camera: stage 1 design study

An acoustic camera shows where a sound comes from, on top of a camera image. This study is for a
camera with 32 to 64 digital MEMS microphones around a video camera. An FPGA reads the
microphones. A laptop, and later a Jetson Orin Nano, makes the image. The device only listens.

Nothing is built or measured. All array results are from a simulation. Prices were read on the
web on the day of the study.

## Result

| Item | Recommendation |
|---|---|
| Layout | 64 microphones, multi-arm spiral, 7 arms, 0.3 m diameter |
| Design band | 2 kHz to 12 kHz (an assumption; change it if your sources are different) |
| Microphone | Knowles SPH0641LU4H-1, PDM, 3.072 MHz clock, 48 kHz audio |
| Front end | ECP5-85F evaluation board (you have it) and an FT232H module on USB 2.0 |
| Stage 2 | Buy a 16-microphone USB array (miniDSP UMA-16) and write the software first |

The positions are in [results/recommended_layout_mm.csv](results/recommended_layout_mm.csv).

## Microphone layouts

![Seven layouts of 64 microphones in a 0.3 m circle](figures/layouts.png)

*64 microphones, 0.3 m diameter. The dashed circle (25 mm radius) is the space for the camera. The
square grid does not obey this limit.*

The model is narrowband and far field, with identical isotropic microphones. It has no board
diffraction. The camera half angle is 35 degrees (an assumption). The highest side lobe is the
highest level outside the main lobe for each source and look direction in that field of view.
Thus it includes grating lobes. 0 dB means a false image as strong as the true source.

![Beam width and highest side lobe against frequency](figures/metrics.png)

*Simulation, 64 microphones, 0.3 m diameter. A line has a gap where the main lobe fills the whole
area.*

![Point spread function of three layouts at three frequencies](figures/psf.png)

*Beam power for one source, against the difference between the look direction and the source
direction. Dark areas away from the centre are false images.*

| Layout (64, 0.3 m) | Width at 4 kHz | Width at 12 kHz | Highest side lobe, 2 to 12 kHz |
|---|---|---|---|
| Square grid, 30 mm pitch | 19° | 6° | 0 dB (grating lobes from 8 kHz) |
| Cross | 19° | 7° | -5.4 dB |
| Single ring | 12° | 4° | -7.9 dB |
| Three rings | 15° | 5° | -8.7 dB |
| Sunflower | 17° | 6° | -8.7 dB |
| One-arm log spiral | 24° | 8° | -9.6 dB |
| Multi-arm spiral | 19° | 7° | -12.4 dB |

The multi-arm spiral is the only layout with an optimised shape. A search tried 6 arm counts,
17 spiral angles and 3 radius rules. The other layouts have no search, so the comparison favours
the spiral. The arms follow the Underbrink type of spiral.

The next table gives the highest side lobe from 2 to 12 kHz for the best spiral of each size.

| Microphones | 0.2 m | 0.3 m | 0.4 m |
|---|---|---|---|
| 32 | -10.1 dB | -7.8 dB | -7.6 dB |
| 48 | -12.5 dB | -10.9 dB | -9.6 dB |
| 64 | -14.8 dB | -12.4 dB | -11.1 dB |

- **64 and not 48 or 32.** More microphones give lower side lobes. The added cost is small, but
  the board has more work.
- **0.3 m and not 0.2 m.** At 4 kHz the beam is 19° wide, and at 0.2 m it is 27° wide. The price
  is 2.4 dB of side lobe level.
- **Above 12 kHz** the side lobes of the recommended layout are -7.6 dB to -7.7 dB. The search did
  not use these frequencies.
- **Below 2 kHz** the beam is wider than 38°. An array of this size cannot separate sources there.
- **Weak sources.** With delay-and-sum, a side lobe can hide a source that is approximately 12 dB
  weaker than the strongest one. CLEAN-SC or DAMAS can help. This study does not test them.

### Two effects that change the software

**Near field.** The far-field distance of this array at 12 kHz is approximately 6 m. A plane-wave
beamformer loses 2.8 dB at 1 m and 12 kHz, and 11.8 dB at 0.5 m
([results/near_field.csv](results/near_field.csv)). The software must use spherical delays and a
focus distance that you set.

**Microphone errors.** The table gives the result of 100 random trials with the source at the edge
of the field of view ([results/tolerance.csv](results/tolerance.csv)).

| Errors (uniform, plus or minus) | Side lobe at 6 kHz, 95th percentile |
|---|---|
| None | -12.5 dB |
| 1 dB, 3°, 0.2 mm | -12.0 dB |
| 3 dB, 10°, 0.5 mm | -11.0 dB |

The error sizes are assumptions. The simulation samples this table on a coarser grid.

### Where the phasorSum kernel fits

The point spread function is the phasorSum sum, with `k_m = -p_m` in metres and
`x_n = du_n f / c`. One kernel call holds all frequencies of a layout. A test compares the kernel
with NumPy. The layout search uses NumPy, because it starts many small problems.

The kernel does not fit the live camera in its present form:

- It takes one `mu` vector for each call. The live image needs one vector for each frequency and
  each frame.
- It copies all data on each call.
- Its phase is `k . x`. A spherical delay is a distance for each pair of microphone and point.

The live software needs a new batched kernel that uses a table of focus delays.

## Front end

    64 PDM microphones      ECP5-85F board                  host (laptop, then Jetson)
    32 data lines    --->   PDM capture, CIC filter, FIR    --> USB --> FFT, beamformer
    clock            <---   decimation, frame counter           camera --> overlay
                            FIFO --> FT232H module

- **PDM capture.** Two microphones share one data line. One drives it on the rising edge and the
  other on the falling edge.
- **Clock.** One 3.072 MHz source in the FPGA, with a buffer for each 8 microphones and series
  resistors. At 3.072 MHz the SPH0641LU4H-1 is in its ultrasonic mode. Its standard mode stops at
  2.475 MHz.
- **Filters.** A CIC filter and a FIR filter decimate by 64. All 64 channels share the multipliers
  and the block RAM. The ECP5-85F has enough of both by a rough estimate, but no code is
  synthesised.
- **Test mode.** Make the FPGA able to send a counter and a raw PDM stream of a few channels. This
  lets you find lost data and check the filters on the laptop.
- **Link.** USB 2.0 through an FT232H module in synchronous 245 FIFO mode. FTDI gives a maximum of
  [40 MB/s](https://ftdichip.com/?p=2145). This mode needs the module EEPROM and the D2XX call
  ([TN 167](https://www.ftdichip.com/old2020/support/Documents/TechnicalNotes/TN_167_FIFO_Basics.pdf)).
- **Not the on-board FTDI.** The
  [user guide](https://static6.arrow.com/aropdfconversion/45531f9daed107aae57dd974fd803db5b2f11b5f/fpga-eb-02017-1-3-ecp5-evaluation-board.pdf)
  shows the UART resistors as not installed (read through a search summary).

CAUTION: Check the bank voltage of each header pin in the user guide before you connect a
microphone. The maximum supply of the microphone is 3.6 V. This study could not open the pin
tables.

CAUTION: The FIFO interface has a 60 MHz clock. Keep these wires short. Long loose jumper wires
can cause lost or wrong data.

### Data rates

| Stream (64 channels) | Rate |
|---|---|
| Raw PDM, 3.072 MHz | 24.6 MB/s |
| Raw PDM, 4.8 MHz | 38.4 MB/s (too near the USB limit) |
| 48 kHz, 24 bit packed | 9.2 MB/s |
| 96 kHz, 24 bit packed | 18.4 MB/s |

Send 48 kHz audio. The band above 24 kHz (for example, ultrasonic air leaks) is a different
design. It needs a closer microphone pitch and a new layout study.

### Compute load on the host

This is an estimate. It uses 96 x 72 directions, 64 microphones and an FFT of 1024 samples with
no overlap. The band of 2 to 12 kHz has 213 bins. The load is 4.4 x 10^9 terms each second. The phasorSum
kernel did 5.4 x 10^8 terms in 2.3 ms on the laptop GPU, which was under other load. That is
approximately 50 times the need. **No Jetson figure exists.** Measure it before you buy more for
it. The Jetson also needs its own build of the FTDI driver (ARM64).

## Ready USB array for stage 2

The [miniDSP UMA-16 v2](https://www.minidsp.com/products/usb-audio-interface/uma-16-microphone-array)
has 16 microphones in a 4 x 4 grid at 42 mm
([manual](https://www.minidsp.com/images/documents/UMA16%20User%20Manual.pdf)). It is a USB audio
class 2 device, up to 48 kHz
([product brief](https://www.minidsp.com/images/documents/Product%20Brief-UMA16%20v2.pdf)).

| | UMA-16 (bought) | Recommended array (built) |
|---|---|---|
| Microphones, size | 16, 126 mm square | 64, 300 mm circle |
| Beam width at 4 kHz | 28° | 19° |
| Highest side lobe at 2 to 4 kHz | -11.3 dB | -12.4 dB |
| Highest side lobe at 5 to 20 kHz | 0 dB (grating lobes) | -7.6 dB or lower |
| Work before the first image | software only | board, FPGA code, driver, calibration |
| Price | US$199 (from a search summary) | CA$349 for 100 microphones, plus boards with no quote |

The UMA-16 values are from the same simulation
([results/usb_array_16.csv](results/usb_array_16.csv)). Buy it for stage 2. You can then write and
check the capture, calibration, beamformer and overlay software on real data before any hardware
work. Its useful band for a trusted image is below approximately 5 kHz.

[Acoular](https://github.com/acoular/acoular) (BSD licence) is a useful reference for the results.
One [issue report](https://github.com/acoular/acoular/issues/671) says that its UMA-16 geometry
file is mirrored for the v2 board. Check the channel order with a tap test.

## Parts list

"Page" means that the study read the seller page. "Search" means that only a search summary gave
the value, and it can be old. Check each value again before an order. No order was made.

| Part | Quantity | Price | Stock | Checked |
|---|---|---|---|---|
| [UMA-16 v2 USB array](https://www.minidsp.com/products/usb-audio-interface/uma-16-microphone-array) (stage 2) | 1 | US$199 | in stock | Search; page refused |
| USB camera module, for example [Arducam 1080p](https://www.arducam.com/product/arducam-1080p-low-light-low-distortion-usb-camera-module-with-microphone/) | 1 | US$39.99 | not known | Search; page refused; field of view not known |
| [PDM microphone breakout](https://www.adafruit.com/product/3492) (first bring-up) | 4 to 8 | US$4.95 | in stock | Page |
| [FT232H module](https://www.digikey.ca/en/products/detail/adafruit-industries-llc/2264/5761217) | 1 | CA$22.50 | 1,111 | Page |
| [SPH0641LU4H-1](https://www.digikey.ca/en/products/detail/knowles/SPH0641LU4H-1/423-1402-1-ND/5332430) | 64 plus spares | CA$5.90 (1), CA$3.49 (100) | 52,741 | Page |
| [Jetson Orin Nano Super kit](https://www.sparkfun.com/nvidia-jetson-orin-nano-developer-kit.html) (stage 5) | 1 | US$399 | in stock | Page |
| [ECP5 evaluation board](https://www.latticesemi.com/Products/DevelopmentBoardsAndKits/ECP5EvaluationBoard) | owned | none | none | not applicable |
| Microphone board and assembly (4 layers, approximately 300 mm) | 5 boards | **no quote** | | Not checked |
| Clock buffers, resistors, capacitors, connectors, ribbon cable | | **not priced** | | Not checked |
| Power supply for the board, stand, camera mount | | **not priced** | | Not checked |
| Reference: sound level calibrator or a class 2 meter | 1 | **not priced** | | Not checked |

Notes on the microphone choice:

- The [TDK T5838](https://www.digikey.ca/en/products/detail/tdk-invensense/MMICT5838-00-012/16903861)
  has a better signal-to-noise ratio (68 dB against 64.3 dB). DigiKey Canada showed no stock, with
  a date in February 2027 for more.
- The TDK ICS-41350 is "not recommended for new designs" (search).
- The Infineon IM73D122 showed a 39-week lead time (search).
- The breakout module has a different microphone. Use it only to test the capture logic.
- The microphone has its port on the bottom (check the data sheet). The board then needs a hole
  below each microphone, and the board face points at the source.

A quote for a large board with 64 assembled microphones is the largest unknown cost. A 300 mm
board can cost much more than a small one. An alternative is one central board and 7 narrow arm
boards. Get both quotes in stage 4.

## Stages

| Stage | Work of the software or agent | What you do by hand | Exit test |
|---|---|---|---|
| 1. Design study | this document | Choose band, size and budget | You accept the layout |
| 2. Software with the USB array | capture, delay-and-sum, overlay, camera calibration, on the laptop | Order and plug in the array and camera. Fix them on one plate. Play test tones. Measure distances with a tape | A speaker shows at its true place in the image |
| 3. FPGA front end, 8 microphones | PDM capture, filters, FIFO, host driver | Solder headers, wire the modules, use a scope on the clock, load the bitstream | No lost frames in 10 minutes. Same audio as a reference |
| 4. 64-microphone board | generated, sectioned schematic, then layout | Review them, get quotes, order, inspect, power up with a current limit | All 64 channels give a signal in the correct order |
| 5. Jetson | batched kernel, ARM64 driver, live image | Set up the Jetson, connect the cables, mount all parts | A stated frame rate that you measure |
| 6. Calibration and measurement | calibration from known sources, test reports | Place the speaker, measure angles and distances, record conditions | The table below is complete |

## Risks

- **Board size and cost.** No quote exists. Ask for quotes before you complete the layout.
- **LGA microphones.** Solder by hand is not practical. Use factory assembly. Flux or wash liquid
  in the port damages a microphone, so do not wash the board.
- **FIFO timing** on jumper wires. A small adapter board can be necessary.
- **FPGA pins.** The pin count of the headers and their voltages are not checked against 32 data
  lines plus the FIFO bus.
- **Reflections** from walls, the table and the board itself give false sources.
- **The camera and the array have different viewpoints.** The error changes with distance.
  Calibrate at the distances that you use.
- **Jetson price and speed.** The price went from US$249 to US$399 in 2026
  ([source](https://physicalailab.io/en/jetson-orin-nano-super-developer-kit-price-whats-in-the-box/)),
  and the speed for this task is not measured.
- **Privacy.** The device records audio. Do not record persons without their consent.

## Claims that need a measurement

Do not state any of these before the measurement. State the frequency, distance, room and number
of trials with each result.

| Claim | How to measure it |
|---|---|
| Direction error in degrees | Speaker at known angles across the field of view, several frequencies and distances |
| Beam width | Scan of one source. Compare with the simulation |
| Highest side lobe | One source in a room with few reflections (or outdoors) |
| Separation of two sources | Two speakers with independent noise, smaller angle until one peak |
| Level range between two sources | Lower one speaker in steps |
| Sound level in dB SPL | Calibrator or reference meter. Without it, show relative levels only |
| Channel phase and gain spread | One source on the axis at a long distance, or a sweep for each channel |
| Overlay error in pixels | Small speaker with a visible marker |
| Frame rate and delay | Timestamps in software, and a video of a click |

## Run the simulation again

You need Python 3.11 or later with NumPy, Matplotlib and pytest. Build phasorSum first (see the
main README). Without the GPU, use `--backend numpy`.

    cd docs/acoustic-camera/sim
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 python3 study.py     # approximately 6 minutes
    python3 figures.py
    python3 -m pytest -q .

The values in this document are from `study.py` on a laptop with an RTX 5070 Laptop GPU. Each
random draw has a fixed seed.
