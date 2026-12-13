# Thermal inertia of water-based floor heating

Written in December 2026. Numbers in brackets point to [References](#references). Only sources whose text was read are cited for findings.

## Summary

- A floor heating system has **two delays**: the floor itself reacts within hours, the whole building within days.
- The sources read here quantify the first one: from about half an hour to a few hours, depending mostly on the floor construction [1] [2].
- None of them measures a 24 to 48 hour delay. Such delays are plausible for a whole building (see the estimate below), but that estimate is ours, not a published result.
- The measurements from this house cannot yet settle its delay.

## Two delays

```
warm water -> screed and floor covering -> room air, furniture, walls -> outside
               hours                        days
```

1. **Floor delay:** the screed must warm up before it gives heat to the room.
2. **Building delay:** the room, its contents and its walls must warm up, while heat leaks outside.

A "response time" means little without its definition: time to a set temperature, half-time (50 % of the final output) or time constant (63 %). The figures below are not directly comparable.

## Published figures for the floor

### Laboratory measurement

Almeida et al. tested three hydronic floor slabs of 1.2 x 1.5 m and 9.5 cm thickness with different screed mortars [1].

- With water going from 30 to 45 °C, the surface temperature became uniform after 240 minutes in all three slabs, with most of the rise in the first 20 minutes (section 3.2).
- In an on/off test holding the surface between 26 and 29 °C, two of the mortars needed 49 % and 40 % less heating time than the reference (section 3.3). The screed material matters.

These are small slabs, not rooms.

### Simulation: dry and wet systems

A simulation published by the vendor of the HTflux software, **not peer reviewed**, compares a dry system (25 mm gypsum fibreboard with aluminium heat plates) with a wet one (70 mm anhydrite screed) [2].

| Time for the heat output to | Dry | Wet screed |
|---|---|---|
| reach half of its maximum | 26 min | 104 min |
| fall to half after stopping | 75 min | 293 min |

Cooling down is almost three times slower than warming up in both.

### Effect on efficiency

Alessio et al. simulated radiant systems over a heating season for eight building types with on/off control [3]. In light, well insulated buildings the efficiency was 98 to 99 % whatever the system. In non-insulated and insulated ones, the dry floor was about 2 % below the wet floor. They did not quantify response times of the floors.

## The building delay (our estimate)

For a single thermal mass, the time constant is the heat stored divided by the heat flow per degree. The values below are **assumed typical values per square metre of floor**, not measurements.

| | Heat stored | Heat flow per degree | Time constant |
|---|---|---|---|
| Screed alone: 7 cm x 2000 kg/m³ x 1000 J/(kg·K) | 140 kJ/(m²·K) | 9 W/(m²·K), floor to room | about 4 hours |
| Whole building: floor, walls, contents | 400 kJ/(m²·K) | 1 W/(m²·K), room to outside | about 4.6 days |

So a delay of one to two days is possible in a heavy, well insulated house, even though the floor itself responds in hours. A real house has several masses acting together, so no single number describes it.

## Measured in this house

Source: `data/raw_data`, November to March, four rooms. Reproduce with `python tools/analysis/measure_inertia.py`.

### How long a room remembers its temperature

Correlation of each temperature with its own value some hours later (1 = unchanged):

| | 6 h | 24 h | 48 h | 96 h |
|---|---|---|---|---|
| Dining (open space) | 0.91 | 0.92 | 0.89 | 0.85 |
| Office | 0.92 | 0.76 | 0.58 | 0.43 |
| Bedroom | 0.92 | 0.74 | 0.49 | 0.27 |
| Bathroom | 0.80 | 0.77 | 0.69 | 0.65 |
| Outdoor | 0.67 | 0.79 | 0.66 | 0.54 |

The dining area changes very slowly, the bedroom much faster. This is **not** a direct measure of inertia: the thermostat, the weather and the habits of the household all act on it.

### Response after heating starts

Only 5 starts after 12 hours without warm water were found, from December 2024. The median temperature changes over the next 48 hours were mostly within ±0.5 °C, with no consistent direction. **No delay can be read from this.** The data was recorded under automatic control: heating starts when rooms are cooling, which hides its effect.

### How to measure it

On a few mild, cloudy days: close the valves of one zone for 24 hours, then open them fully for 24 hours, then return to normal. Record the room temperature. The time until the temperature starts to move, and the time to most of its rise, are the figures missing above.

## Consequences for the model

- Give the model history. The training table holds 48 hours of it.
- Predict several horizons, from 1 to 48 hours.
- A controller reacting only to the present error acts too late for a heavy floor. With a linear model, 48 hours of history improved predictions only slightly; with a small network it helped clearly ([model study](model-study.md)). For choosing the valve opening it added almost nothing ([valve study](valve-study.md)).
- Judge any model against "the temperature stays the same", which is hard to beat in a steadily controlled house.

## References

1. Almeida, R. M. S. F., Vicente, R. S., Ventura-Gouveia, A., Figueiredo, A., Rebelo, F., Roque, E., Ferreira, V. M. (2022). *Experimental and Numerical Simulation of a Radiant Floor System: The Impact of Different Screed Mortars and Floor Finishings.* Materials 15(3), 1015. [doi:10.3390/ma15031015](https://doi.org/10.3390/ma15031015), [free text](https://pmc.ncbi.nlm.nih.gov/articles/PMC8838762/). Partly read.
2. HTflux. *Dynamic simulation and comparison of two underfloor heating systems.* [htflux.com](https://www.htflux.com/en/dynamic-simulation-and-comparison-of-two-underfloor-heating-systems/). Vendor article, undated. Read in full.
3. Alessio, G., De Carli, M., Zarrella, A., Di Bella, A. (2018). *Efficiency in Heating Operation of Low-Temperature Radiant Systems Working under Dynamic Conditions in Different Kinds of Buildings.* Applied Sciences 8(12), 2399. [doi:10.3390/app8122399](https://doi.org/10.3390/app8122399). Partly read.

## Leads not checked

Found by search but **not read** (password-protected, blocked or unreachable), so nothing here rests on them:

- Karlsson, Chalmers doctoral thesis on water-based floor heating and self-regulation: [PDF](https://publications.lib.chalmers.se/records/fulltext/111900.pdf)
- Hu et al., price-responsive model predictive control of floor heating: [PDF](https://ira.lib.polyu.edu.hk/bitstream/10397/102891/1/Hu_Price-Responsive_Model_Predictive.pdf)
- A classification of radiant systems by response time: [eScholarship](https://escholarship.org/content/qt2j75g92w/qt2j75g92w_noSplash_00ae370362fbfb0b952f737bd1d87386.pdf)
- Comparison of predictive control formulations for hydronic floor heating: [Journal of Building Performance Simulation](https://www.tandfonline.com/doi/full/10.1080/19401493.2022.2120631)
