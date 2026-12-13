# Models compared with tanh and PI

December 2026. **Simulation only**: no controller here has been tested in a real room, except that the linear formula and tanh have run in this house.

All controllers drive the same simulated floor heated rooms under the same conditions: 3 runs of 1000 rooms, 14 days each, a decision every 15 minutes, 0.05 °C of sensor noise. Reproduce with `python model/compare.py` after `controller.py`, `calibrate.py` and `valve.py`.

## Synthetic weather

Random winters, with night setback in half of the rooms.

| Controller | Mean error °C | Within 0.5 °C | Above target on average | Heat vs tanh | Valve travel per day |
|---|---|---|---|---|---|
| tanh 0.70 | 0.99 | 48 % | +0.05 °C | baseline | 2.36 |
| tanh 2.0 | 0.92 | 55 % | +0.26 °C | +1.8 % | 4.12 |
| PI | 0.90 | 55 % | +0.30 °C | +2.4 % | 1.95 |
| Old linear formula | 1.22 | 27 % | +0.74 °C | +5.0 % | 2.24 |
| Valve model from real records | 0.97 | 52 % | +0.12 °C | +0.6 % | 3.57 |
| Simulated-room model, 4 inputs | 0.92 | 56 % | +0.15 °C | +1.0 % | 4.79 |
| **Simulated-room model, with heating need** | **0.85** | **58 %** | +0.12 °C | +1.5 % | 2.00 |
| The same, tuned to this home's rooms | 0.90 | 58 % | +0.17 °C | +1.2 % | 2.46 |

## Measured weather and targets

Outdoor temperature, sunshine and thermostat targets recorded from 2025/26 on, applied to the same kind of simulated rooms.

| Controller | Mean error °C | Within 0.5 °C | Above target on average | Heat vs tanh | Valve travel per day |
|---|---|---|---|---|---|
| tanh 0.70 | 1.34 | 48 % | -0.05 °C | baseline | 2.19 |
| tanh 2.0 | 1.24 | 58 % | +0.14 °C | +1.7 % | 4.22 |
| PI | 1.23 | 58 % | +0.21 °C | +2.4 % | 1.70 |
| Old linear formula | 1.53 | 28 % | +0.59 °C | +4.8 % | 1.97 |
| Valve model from real records | 1.32 | 54 % | +0.04 °C | +0.8 % | 3.90 |
| Simulated-room model, 4 inputs | 1.26 | 59 % | +0.05 °C | +1.0 % | 5.09 |
| **Simulated-room model, with heating need** | **1.21** | **60 %** | +0.05 °C | +1.7 % | 2.05 |
| The same, tuned to this home's rooms | 2.19 | 55 % | -1.12 °C | -8.4 % | 2.38 |

## What it shows

- **Only the model with the heating need beats PI**, and by little: 0.85 against 0.90 °C, 0.02 °C on measured weather. It also needs no more valve movement than PI or tanh.
- **tanh 0.70 uses the least heat** of the usable controllers, but keeps rooms within 0.5 °C less often. PI and tanh 2.0 get more comfort for about 2 % more heat.
- **The valve model from real records** beats tanh 0.70 by little and does not reach PI. It moves the valves much more: it reacts steeply, so sensor noise becomes movement.
- **The 4-input simulated-room model** moves the valves twice as much as tanh.
- **Do not use the model tuned to this home's rooms.** The fitted rooms did not predict better than "no change", and on measured targets it runs more than 1 °C cold. Its low heat use comes from that.
- The old linear formula is the worst: it kept the valve half open at target.

## Limits

- The rooms are a simple two-mass model, not a real house.
- One training run per model.
- The valve movement ignores the minimum movement setting of the controller, which would reduce it.
- Figures elsewhere in this repository come from other test sets and differ. In particular [valve-study.md](valve-study.md) scored without sensor noise, so its valve travel is lower.
- The forecast model is not listed: it predicts temperature and does not drive a valve. See [model-study.md](model-study.md).
