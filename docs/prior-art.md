# Prior art

Surveyed in December 2026 from the project pages and papers. Nothing listed here has been installed or tested. None of the projects read states that it drives 0–100 % valves exposed as ESPHome covers.

## Pretrained model

**[GenTL](https://github.com/fabianraisch/GenTL)** ([paper](https://arxiv.org/html/2501.13703)) predicts room temperature 4 hours ahead from the past 24 hours.

- A PyTorch model of about 3.7 MB with its scalers. The README states an MIT licence.
- Inputs: heating signal (0 to 1), outdoor temperature, diffuse and direct sunlight, room temperature.
- It has to be fine-tuned on your own house.
- It was trained on simulated houses with an ideal heater, so it has never seen floor heating lag or water temperature.
- It is a recurrent network, better run on a PC than on an ESP32.

Possible use: a third point of comparison. Its files can run code when loaded, so load the weights with PyTorch's weights-only mode and inspect the scalers before opening them.

## Home Assistant controllers

These learn their own model and adjust setpoints.

| Project | Fit | Caveat |
|---|---|---|
| [RoomMind](https://github.com/snazzybean/roommind) | Learns each room and accounts for sun | Its direct valve mode is for radiator valves, not covers |
| [HeatPilot](https://github.com/nic6911/ha-predictive-heating) | Made for underfloor heating, can start from Home Assistant history | Very new; does not say it can read InfluxDB |

## Libraries and frameworks

- **[DarkGreyBox](https://github.com/czagoni/darkgreybox):** fits simple thermal models to your data. Check the licence, as the page shows both GPL and MIT.
- **[DDMPC](https://github.com/RWTH-EBC/DDMPC)** (RWTH Aachen, MIT): a framework for data-driven predictive control with several predictor types. It has no pretrained model, its examples use building simulators, and it cannot run on an ESP32. Worth another look to optimize many zones together.
