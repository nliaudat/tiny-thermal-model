# Data and evaluation

## Data needed, per zone

| Signal | Use |
|---|---|
| Room temperature | What is predicted |
| Target temperature | Judging comfort |
| Valve position (0–100 %) | Heating input |
| Water supply temperature | How much heat an open valve gives |
| Outdoor temperature | Heat loss |
| Solar radiation | Free heat |

With Home Assistant and InfluxDB, check for changes of entity or field names over time. A valve can move from a `sensor` position to the `current_position` field of a `cover`, and the export has to join both.

## Main risk: data recorded under control

Under normal control, a valve opens mostly when the room is cold. A model can learn that an open valve goes with low temperatures, and get the effect of the valve wrong.

- Vary the valve openings deliberately in one zone for a few weeks, within comfortable limits.
- Before trusting a model, check that opening the valve more never lowers its predicted temperature.
- One or two heating seasons in one house hold few independent situations, so keep the model very small.

## Pitfalls when preparing data

- **Do not build the target from the inputs.** A valve position computed from the temperature error only teaches the model that formula.
- **Do not leak the answer** into the inputs, for example through a feature derived from the value to predict.
- **Do not fill long gaps.** Forward-filling after resampling invents data, such as whole summers of flat values.
- **Split by time**, never by shuffled rows: test on days after or apart from the training days.

## Evaluation

Compare on unseen days, for each horizon:

1. "The temperature stays as it is."
2. A simple thermal (RC) model with a handful of parameters.
3. The neural network.

Keep the network only if it clearly beats the other two.

## Measuring savings

Without a flow meter or heat meter, real kWh cannot be calculated. A relative indicator per day or week still works:

- **Heating effort:** sum over time of valve opening × (supply temperature − room temperature)
- **Weather demand:** sum over the same time of (room temperature − outdoor temperature)
- **Indicator:** effort ÷ demand. Lower means less heating for the same weather

Compare periods with similar sunshine, and read the indicator together with how close the room stayed to its target. Otherwise heating less always looks better.
