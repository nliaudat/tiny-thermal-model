#!/usr/bin/env python3
"""Fit the room model of controller.py to real rooms, then train the controller on them.

Reads data/real/rooms_15min.csv (see tools/raw_convert). The valve column is
calculated with the formula that was in use, so it is the heating that was applied.

1. Fit one set of room properties per room, on the older winters.
2. Check how well it predicts a winter it has not seen.
3. Fine-tune the controller on rooms close to the fitted ones, with the older weather.
4. Compare it with tanh on the unseen winter's weather.
"""
import argparse
import copy
import json
from pathlib import Path

import pandas as pd
import torch

import controller as c

DATA = Path(__file__).resolve().parents[1] / "data" / "real" / "rooms_15min.csv"
TEST_SEASONS = ["2025-26", "2026-27"]
BOUNDS = {  # wider than the simulated rooms, so that a fit is not forced
    "c_slab": (40e3, 400e3), "c_air": (30e3, 600e3), "h_water": (1.0, 20.0),
    "h_floor": (3.0, 14.0), "h_loss": (0.1, 4.0), "solar": (0.0, 0.2),
    "gains": (0.0, 10.0), "flow_shape": (0.05, 4.0), "curve": (0.2, 1.2),
}
COLUMNS = ["outdoor", "solar", "room", "target", "valve"]
HOURS = [1, 3, 6, 24]


def segments(data, rooms, seasons):
    """Gap-free stretches: (room index, tensor [steps, columns])."""
    result = []
    for index, name in enumerate(rooms):
        part = data[(data.room_name == name) & data.season.isin(seasons)]
        breaks = part.time.diff().ne(pd.Timedelta("15min")).cumsum()
        for _, block in part.groupby(breaks):
            result.append((index, torch.tensor(block[COLUMNS].to_numpy("float32"))))
    return result


def windows(blocks, length, count, generator):
    """Random windows: room index [count] and values [length, count, columns]."""
    usable = [b for b in blocks if len(b[1]) >= length]
    weights = torch.tensor([float(len(b[1]) - length + 1) for b in usable])
    picks = torch.multinomial(weights, count, replacement=True, generator=generator)
    index, values = [], []
    for i in picks.tolist():
        room, block = usable[i]
        start = int(torch.randint(len(block) - length + 1, (1,), generator=generator))
        index.append(room)
        values.append(block[start:start + length])
    return torch.tensor(index), torch.stack(values, dim=1)


def properties(raw, index):
    return {name: low + (high - low) * torch.sigmoid(raw[i])[index]
            for i, (name, (low, high)) in enumerate(BOUNDS.items())}


def free_run(rooms, values, known):
    """Predicted room temperature after the first `known` steps.

    During those steps the measured temperature is used, so that the slab gets a
    sensible value. After them only weather and valve are given.
    """
    outdoor, solar, room, _, valve = values.unbind(-1)
    air = room[0]
    slab = air + 1
    predicted = []
    for k in range(len(values) - 1):
        slab, air = c.room_step(rooms, slab, air, valve[k], outdoor[k], solar[k])
        if k + 1 < known:
            air = room[k + 1]
        else:
            predicted.append(air)
    return torch.stack(predicted), room[known:]


def fit(blocks, count, iterations, seed):
    generator = torch.Generator().manual_seed(seed)
    raw = torch.zeros(len(BOUNDS), count, requires_grad=True)
    optimizer = torch.optim.Adam([raw], lr=0.05)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, iterations, 0.005)
    for iteration in range(iterations):
        index, values = windows(blocks, 2 * c.PER_DAY, 128, generator)
        predicted, measured = free_run(properties(raw, index), values, c.PER_DAY)
        loss = torch.nn.functional.huber_loss(predicted, measured, delta=0.5)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if iteration % 100 == 0 or iteration == iterations - 1:
            print(f"  iteration {iteration:4}: loss {loss.item():.4f}", flush=True)
    return raw.detach()


@torch.no_grad()
def prediction_errors(raw, blocks, names):
    generator = torch.Generator().manual_seed(100)
    index, values = windows(blocks, 2 * c.PER_DAY, 2000, generator)
    predicted, measured = free_run(properties(raw, index), values, c.PER_DAY)
    last_known = values[c.PER_DAY - 1, :, 2]
    result = {}
    for i, name in enumerate(names):
        mine = index == i
        result[name] = {hours: {
            "model": (predicted[hours * 4 - 1] - measured[hours * 4 - 1])[mine].abs().mean().item(),
            "no change": (last_known - measured[hours * 4 - 1])[mine].abs().mean().item(),
        } for hours in HOURS}
    return result


def room_sampler(raw, blocks, count, days, spread):
    """Rooms near the fitted ones, each with real weather and targets of its own room."""
    def sample(generator):
        index, values = windows(blocks, days * c.PER_DAY, count, generator)
        rooms = properties(raw, index)
        for name, value in rooms.items():
            rooms[name] = value * torch.exp(spread * torch.randn(count, generator=generator))
        outdoor, solar, _, target, _ = values.unbind(-1)
        return rooms, (outdoor, solar, target)
    return sample


@torch.no_grad()
def compare(controllers, sample, names, index_of):
    """Every controller in the same fitted rooms with the same unseen weather."""
    results = {}
    rooms, weather = sample(torch.Generator().manual_seed(200))
    start = (c.WARMUP_DAYS + 1) * c.PER_DAY
    outdoor, solar, target = (w[start:] for w in weather)
    for name, controller in controllers.items():
        temperature, valve = c.simulate(controller, rooms, weather,
                                        torch.Generator().manual_seed(201))
        temperature, valve = temperature[start:], valve[start:]
        error = temperature - target
        heat = (rooms["h_loss"] * (temperature - outdoor)
                - rooms["solar"] * solar - rooms["gains"]).mean()
        results[name] = {
            "mean_error": error.abs().mean().item(),
            "within_half_degree": (error.abs() <= 0.5).float().mean().item(),
            "offset": error.mean().item(),
            "heat": heat.item(),
            "travel_per_day": (valve[1:] - valve[:-1]).abs().mean().item() * c.PER_DAY,
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--models", type=Path, default=c.OUTPUT)
    parser.add_argument("--fit-iterations", type=int, default=600)
    parser.add_argument("--tune-iterations", type=int, default=300)
    parser.add_argument("--spread", type=float, default=0.25,
                        help="how far training rooms vary around the fitted ones")
    args = parser.parse_args()

    data = pd.read_csv(args.data, parse_dates=["time"])
    names = sorted(data.room_name.unique())
    older = sorted(set(data.season) - set(TEST_SEASONS))
    train_blocks = segments(data, names, older)
    test_blocks = segments(data, names, TEST_SEASONS)

    print(f"Fitting on {', '.join(older)}", flush=True)
    raw = fit(train_blocks, len(names), args.fit_iterations, 1)
    fitted = properties(raw, torch.arange(len(names)))
    print("\nFitted properties")
    for key, value in fitted.items():
        print(f"  {key:11}" + "".join(f"{v:12.4g}" for v in value.tolist()))
    print("  " + " " * 11 + "".join(f"{n:>12}" for n in names))

    errors = prediction_errors(raw, test_blocks, names)
    print(f"\nPrediction error on {', '.join(TEST_SEASONS)} (model / no change), °C")
    for name, by_hour in errors.items():
        print(f"  {name:10}" + "".join(
            f"   {h:2} h {v['model']:.2f}/{v['no change']:.2f}" for h, v in by_hour.items()))

    general = c.network(c.INPUTS["need"])
    general.load_state_dict(torch.load(args.models / "controller_need.pt", weights_only=True))
    general.eval()
    print("\nFine-tuning the controller on these rooms", flush=True)
    tuned = c.train("need", args.tune_iterations, 3, model=copy.deepcopy(general), lr=2e-3,
                    sampler=room_sampler(raw, train_blocks, 256, c.WARMUP_DAYS + 4, args.spread))
    tuned.eval()
    torch.save(tuned.state_dict(), args.models / "controller_rooms.pt")
    c.export_tflite(tuned, args.models / "controller_rooms.tflite", "need")

    controllers = {
        "tanh 0.70": c.tanh_curve(0.70),
        "PI": c.pi_controller,
        "network, general": c.neural(general, "need"),
        "network, your rooms": c.neural(tuned, "need"),
    }
    results = compare(controllers, room_sampler(raw, test_blocks, 512, c.WARMUP_DAYS + 7, 0.0),
                      names, None)
    base = results["tanh 0.70"]["heat"]
    print(f"\nFitted rooms, weather of {', '.join(TEST_SEASONS)}")
    print(f"{'':20} error  within 0.5  offset  heat vs tanh  travel/day")
    for name, r in results.items():
        print(f"{name:20} {r['mean_error']:.3f}    {r['within_half_degree']:5.1%}   {r['offset']:+.2f}"
              f"      {100 * (r['heat'] / base - 1):+5.1f}%      {r['travel_per_day']:.2f}")

    report = {"rooms": {n: {k: v[i].item() for k, v in fitted.items()} for i, n in enumerate(names)},
              "prediction_errors": errors, "control": results}
    (args.models / "calibration_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
