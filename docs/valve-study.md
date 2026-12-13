# Valve model study

December 2026. A model that predicts the valve opening from real records. Reproduce with `python model/valve.py`.

## The problem

`data/raw_data` holds no valve openings, and the control formulas in use are what should be improved on. So each recorded step is corrected with hindsight:

```text
best opening = applied opening + gain * (target - margin - room temperature some hours later)
```

A room that ended up too cold should have been opened more. The applied opening is calculated from the formula in use at the time (linear before October 2024, then tanh).

Training uses 2022/23 to 2024/25. Whether the result controls better cannot be read from records, so it is scored in **simulated rooms**, the room model of `controller.py`, which is never used to train it.

## Choosing the inputs

With 1 h ahead, gain 2 and no margin, average of two sets of simulated rooms:

| Inputs | Mean error °C | Within 0.5 °C | Valve travel per day |
|---|---|---|---|
| 30: present values, 48 h of history, clock | 0.924 | 55.8 % | 1.60 |
| 26: without the clock | 0.927 | 55.6 % | 1.66 |
| 10: present values and past room temperature | 0.933 | 55.3 % | 1.87 |
| **4: present values only** | **0.933** | **55.3 %** | 1.97 |

History adds almost nothing here, so the model takes the four present values: outdoor temperature, solar radiation, room temperature and target.

## Choosing the correction

18 settings were tried (1 or 3 h ahead, gain 0.5, 1 or 2, margin 0, 0.25 or 0.5 °C). The rule, set before the run: among those that average within 0.15 °C of the target, take the lowest error. It chose **1 h ahead, gain 2, margin 0.25 °C**. An earlier search without margin had also tried 6 h and gain 3.

## Result

600 simulated rooms not used for the choice, 12 days:

| Controller | Mean error °C | Within 0.5 °C | Above target on average | Heat used vs tanh | Valve travel per day |
|---|---|---|---|---|---|
| tanh 0.70 | 0.98 | 48 % | +0.07 °C | | 1.16 |
| PI | 0.91 | 55 % | +0.29 °C | +2.1 % | 1.06 |
| Model copying the formulas (no correction) | 1.06 | 43 % | +0.29 °C | +1.3 % | 1.21 |
| **Model with hindsight** | **0.97** | **52 %** | **+0.13 °C** | **+0.6 %** | **1.62** |

Opening by how much the room is too cold (outdoor 2 °C, 50 W/m², room 21 °C):

| Too cold by | 0 °C | 0.25 °C | 0.5 °C | 1 °C |
|---|---|---|---|---|
| Model | 1 % | 10 % | 44 % | 98 % |
| tanh 0.70 | 0 % | 17 % | 34 % | 60 % |

## Reading the result

- The hindsight correction helps: without it the model does worse than tanh.
- The gain over tanh is small, and **PI does at least as well** with less valve movement.
- The output depends mostly on the gap to the target; weather changes it little.
- Each setting was trained once for the search. Results differ noticeably between training runs, so small differences in these tables mean little.
- Simulation only: it has not controlled a real room.
- These tests had no sensor noise. With noise, this model moves the valves far more: see [comparison.md](comparison.md).
