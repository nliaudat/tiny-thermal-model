# Baseline data

Measurements of one house with water-based floor heating, published so that the results in this repository can be reproduced.

| | |
|---|---|
| Period | July 2022 to December 2026, one value per minute |
| Rooms | bathroom, bedroom, dining (an open living area), office |
| Times | UTC |

## Licence

[CC BY 4.0](LICENSE). Credit: Nicolas Liaudat, https://github.com/nliaudat/tiny-thermal-model. The code of the repository is under [MIT](../LICENSE).

## Files

`raw_data/*.csv.gz`, compressed CSV without a header line, two columns: time and value.

| File | Content |
|---|---|
| `<room>_temperature` | Room temperature, °C |
| `<room>_target_temperature` | Thermostat target, °C |
| `outdoor_temperature` | °C |
| `solar_radiation` | W/m² |
| `heating_circuit_input_temp`, `..._output_temp` | Supply and return water, °C, from December 2024 |

The scripts read them as they are.

## Know before using

- **No valve openings.** They were not recorded. Until September 2024 the valves followed `(target - room + 1) / 2` in steps of 0.1, with the target midway between the low and high settings; from October 2024, `tanh(0.70 * (target - room))`.
- **Gaps are filled with a repeated value**, for example 2 to 16 October and 2 to 15 November 2026. The scripts drop days on which a signal never changes.
- A supply or return temperature of 85 °C is a probe fault.
- One house and four rooms: not enough to represent other homes.

## Adding data

Put the new `.csv` files in `raw_data/`, then compress them before committing:

```powershell
python tools/raw_convert/pack_raw.py
```
