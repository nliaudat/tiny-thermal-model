#!/usr/bin/env python3
"""A floor heating valve controller that is not tied to one home.

Inputs: outdoor temperature, solar radiation, room temperature, target temperature.
Output: valve opening from 0 to 1.

A variant takes a fifth input, the room's heating need: its average valve opening divided
by its average indoor-outdoor temperature difference over the last days. It is the inverse
of a thermal efficiency, and the controller can compute it from the four inputs and its
own output.

It learns on simulated rooms with widely varied properties, so no household history
is used. A second variant also sees recent history, to show what that would add.
"""
import argparse
import json
import math
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import torch

OUTPUT = Path(__file__).resolve().parent / "output"
DT = 900  # seconds, the same as the usual check interval
PER_DAY = 86400 // DT
TANH_STEEPNESS = 0.70  # value used by floor-heating-controller
NEED_MEMORY = 2 * PER_DAY  # averaging time of the heating need, in steps
WARMUP_DAYS = 4            # days under PI control before a controller takes over


def make_rooms(n, generator):
    """Random floor heated rooms. All values are per square metre of floor."""
    def between(low, high):
        return low + (high - low) * torch.rand(n, generator=generator)

    return {
        "c_slab": between(60e3, 220e3),   # J/K, screed and floor covering
        "c_air": between(50e3, 250e3),    # J/K, air, furniture, inner walls
        "h_water": between(3.0, 12.0),    # W/K, water to slab at full flow
        "h_floor": between(5.0, 11.0),    # W/K, slab to room
        "h_loss": between(0.3, 2.5),      # W/K, room to outside
        "solar": between(0.0, 0.08),      # share of horizontal radiation entering
        "gains": between(0.0, 4.0),       # W, people and appliances
        "flow_shape": between(0.05, 3.0), # how early in its travel a valve passes water
        "curve": between(0.35, 0.9),      # heating curve slope of the water supply
    }


def make_weather(n, days, generator):
    """Outdoor temperature, solar radiation and target temperature, [steps, rooms]."""
    def between(low, high, size=(n,)):
        return low + (high - low) * torch.rand(size, generator=generator)

    steps = days * PER_DAY
    hour = (torch.arange(steps) % PER_DAY) * 24 / PER_DAY
    day = torch.arange(steps) // PER_DAY

    drift = torch.randn((days, n), generator=generator).cumsum(0) * 1.5
    outdoor = (between(-5, 12) + drift[day] +
               between(1, 6) * torch.sin(2 * math.pi * (hour[:, None] - 9) / 24))
    daylight = torch.clamp(torch.sin(math.pi * (hour - 7.5) / 10), min=0)
    solar = daylight[:, None] * between(150, 750) * between(0.15, 1.0, (days, n))[day]

    base = between(18, 23)
    setback = between(0, 3) * (torch.rand(n, generator=generator) < 0.5)
    night = ((hour >= 22) | (hour < 6)).float()
    target = base - night[:, None] * setback
    return outdoor, solar, target


def room_step(rooms, slab, air, valve, outdoor, solar):
    """One time step of the room model."""
    shape = rooms["flow_shape"]
    flow = (1 - torch.exp(-shape * valve)) / (1 - torch.exp(-shape))
    supply = torch.clamp(22 + rooms["curve"] * (20 - outdoor), 24, 45)
    from_water = rooms["h_water"] * flow * (supply - slab)
    to_room = rooms["h_floor"] * (slab - air)
    lost = rooms["h_loss"] * (air - outdoor)
    slab = slab + DT / rooms["c_slab"] * (from_water - to_room)
    air = air + DT / rooms["c_air"] * (
        to_room - lost + rooms["solar"] * solar + rooms["gains"])
    return slab, air


def heating_need(effort, demand):
    """Average valve opening per degree of indoor-outdoor difference."""
    return effort / torch.clamp(demand, min=3)


def simulate(controller, rooms, weather, generator, warmup=WARMUP_DAYS * PER_DAY):
    """Run a controller in the rooms. Returns room temperature and valve, [steps, rooms].

    A PI controller runs the first `warmup` steps, so that the averages behind the
    heating need are meaningful when the tested controller takes over.
    """
    outdoor, solar, target = weather
    n = outdoor.shape[1]
    air = target[0] - 2 + 3 * torch.rand(n, generator=generator)
    slab = air + 3 * torch.rand(n, generator=generator)
    air_history = [air] * 13  # the last three hours
    valve_history = [torch.zeros(n)] * 12
    state, warmup_state = {}, {}
    effort, demand = torch.full((n,), 0.2), air - outdoor[0]
    keep = 1 - 1 / NEED_MEMORY
    temperatures, valves = [], []
    for k in range(len(outdoor)):
        measured = air + 0.05 * torch.randn(n, generator=generator)
        air_history = air_history[1:] + [measured]
        observation = (outdoor[k], solar[k], measured, target[k],
                       air_history[-5], air_history[0], sum(valve_history) / 12,
                       heating_need(effort, demand))
        if k < warmup:
            valve = pi_controller(observation, warmup_state).detach()
        else:
            valve = controller(observation, state)
        effort = keep * effort + (1 - keep) * valve
        demand = keep * demand + (1 - keep) * (measured - outdoor[k])
        valve_history = valve_history[1:] + [valve]

        slab, air = room_step(rooms, slab, air, valve, outdoor[k], solar[k])
        temperatures.append(air)
        valves.append(valve)
    return torch.stack(temperatures), torch.stack(valves)


def features(observation, variant):
    """Affine functions of the raw inputs, so they can be folded into the first layer."""
    outdoor, solar, room, target, room_1h, room_3h, valve_3h, need = observation
    columns = [(target - room) / 2, (room - 21) / 3, (outdoor - 7) / 10, solar / 500]
    if variant == "need":
        columns.append(need * 50)
    elif variant == "history":
        columns += [(room - room_1h) * 2, room - room_3h, valve_3h * 2]
    return torch.stack(columns, dim=1)


def network(n_inputs):
    return torch.nn.Sequential(
        torch.nn.Linear(n_inputs, 16), torch.nn.ReLU(),
        torch.nn.Linear(16, 16), torch.nn.ReLU(),
        torch.nn.Linear(16, 1), torch.nn.Sigmoid())


INPUTS = {"basic": 4, "need": 5, "history": 7}


def neural(model, variant):
    return lambda observation, state: model(features(observation, variant))[:, 0]


def tanh_curve(steepness):
    return lambda obs, state: torch.clamp(torch.tanh(steepness * (obs[3] - obs[2])), 0, 1)


def pi_controller(obs, state):
    error = obs[3] - obs[2]
    integral = torch.clamp(state.get("integral", 0) + 0.008 * error, 0, 1)
    state["integral"] = integral
    return torch.clamp(0.5 * error + integral, 0, 1)


def train(variant, iterations, seed, model=None, lr=6e-3, sampler=None):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = model or network(INPUTS[variant])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, iterations, lr / 20)
    for iteration in range(iterations):
        if sampler:
            rooms, weather = sampler(generator)
        else:
            rooms = make_rooms(256, generator)
            weather = make_weather(256, WARMUP_DAYS + 4, generator)
        temperature, valve = simulate(neural(model, variant), rooms, weather, generator)
        start = WARMUP_DAYS * PER_DAY
        temperature, valve = temperature[start:], valve[start:]
        error = temperature[PER_DAY // 2:] - weather[2][start + PER_DAY // 2:]
        comfort = torch.nn.functional.huber_loss(error, torch.zeros_like(error), delta=1.0)
        movement = (valve[1:] - valve[:-1]).abs().mean()
        loss = comfort + 0.01 * valve.mean() + 0.05 * movement
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        if iteration % 100 == 0 or iteration == iterations - 1:
            print(f"  iteration {iteration:4}: loss {loss.item():.4f}", flush=True)
    return model


@torch.no_grad()
def evaluate(controllers, seed=1000):
    """The same unseen rooms and weather for every controller."""
    generator = torch.Generator().manual_seed(seed)
    rooms = make_rooms(2000, generator)
    weather = make_weather(2000, WARMUP_DAYS + 14, generator)
    results = {}
    for name, controller in controllers.items():
        temperature, valve = simulate(controller, rooms, weather,
                                      torch.Generator().manual_seed(seed + 1))
        start = WARMUP_DAYS * PER_DAY
        error = (temperature - weather[2])[start + PER_DAY:]
        valve = valve[start + PER_DAY:]
        results[name] = {
            "mean_error": error.abs().mean().item(),
            "within_half_degree": (error.abs() <= 0.5).float().mean().item(),
            "too_cold": torch.clamp(-error, min=0).mean().item(),
            "too_warm": torch.clamp(error, min=0).mean().item(),
            "mean_valve": valve.mean().item(),
            "travel_per_day": (valve[1:] - valve[:-1]).abs().mean().item() * PER_DAY,
        }
    return results


def export_tflite(model, path, variant):
    """Fold the input scaling into the first layer and write a .tflite taking raw values."""
    import keras
    import tensorflow as tf
    from ai_edge_litert.interpreter import Interpreter

    n = INPUTS[variant]
    # features = raw @ matrix + offset, for raw = [outdoor, solar, room, target, need]
    matrix = np.array([[0, 0, 0.1, 0, 0],
                       [0, 0, 0, 1 / 500, 0],
                       [-0.5, 1 / 3, 0, 0, 0],
                       [0.5, 0, 0, 0, 0],
                       [0, 0, 0, 0, 50]], dtype=np.float32)[:n, :n]
    offset = np.array([0, -21 / 3, -0.7, 0, 0], dtype=np.float32)[:n]

    layers = [m for m in model if isinstance(m, torch.nn.Linear)]
    weights = [(m.weight.detach().numpy().T.copy(), m.bias.detach().numpy().copy()) for m in layers]
    kernel, bias = weights[0]
    weights[0] = (matrix @ kernel, offset @ kernel + bias)

    exported = keras.Sequential([
        keras.Input((n,)),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    for layer, (kernel, bias) in zip(exported.layers, weights):
        layer.set_weights([kernel, bias])

    concrete = tf.function(lambda x: exported(x)).get_concrete_function(
        tf.TensorSpec([1, n], tf.float32))
    path.write_bytes(tf.lite.TFLiteConverter.from_concrete_functions([concrete], exported).convert())

    # The exported file must give the same result as the trained model
    interpreter = Interpreter(model_path=str(path))
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]["index"]
    out = interpreter.get_output_details()[0]["index"]
    rng = np.random.default_rng(0)
    for _ in range(50):
        raw = rng.uniform([-10, 0, 16, 17, 0], [18, 800, 25, 23, 0.06]).astype(np.float32)[:n]
        interpreter.set_tensor(inp, raw[None])
        interpreter.invoke()
        values = [torch.tensor([float(v)]) for v in raw]
        observation = values[:4] + [torch.zeros(1)] * 3 + (values[4:] or [torch.zeros(1)])
        with torch.no_grad():
            expected = model(features(observation, variant)).item()
        if abs(interpreter.get_tensor(out)[0, 0] - expected) > 1e-4:
            raise SystemExit("TFLite output differs from the trained model")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--iterations", type=int, default=800)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    models = {}
    for variant, name in (("basic", "controller"), ("need", "controller_need"),
                          ("history", None)):
        print(f"Training: {variant}", flush=True)
        models[variant] = train(variant, args.iterations, args.seed)
        if name:
            torch.save(models[variant].state_dict(), args.out / f"{name}.pt")
            export_tflite(models[variant], args.out / f"{name}.tflite", variant)

    results = evaluate({
        "tanh 0.70": tanh_curve(TANH_STEEPNESS),
        "tanh 2.0": tanh_curve(2.0),
        "PI": pi_controller,
        "network, 4 inputs": neural(models["basic"], "basic"),
        "network + need": neural(models["need"], "need"),
        "network + history": neural(models["history"], "history"),
    })
    print(f"\n{'2000 unseen rooms':20} error  within 0.5   cold   warm  valve  travel/day")
    for name, r in results.items():
        print(f"{name:20} {r['mean_error']:.3f}     {r['within_half_degree']:5.1%}"
              f"   {r['too_cold']:.3f}  {r['too_warm']:.3f}  {r['mean_valve']:5.1%}"
              f"  {r['travel_per_day']:.2f}")
    (args.out / "controller_report.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
