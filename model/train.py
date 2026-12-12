#!/usr/bin/env python3
"""Train a small room temperature forecast model and compare it with two baselines.

The model predicts how much the zone temperature changes over the next hours,
for a planned average valve opening. One model is trained per horizon.
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STEP = "15min"
PER_HOUR = 4
HEATING_MONTHS = [10, 11, 12, 1, 2, 3, 4]


def load_zone(path, rooms, valves):
    """One row per 15 minutes: temp, valve, supply, outdoor, solar."""
    raw = pd.read_csv(path, parse_dates=["time"], index_col="time")
    raw = raw.reindex(pd.date_range(raw.index[0], raw.index[-1], freq="5min"))

    positions = raw[[f"ch{n}_position" for n in valves]].ffill()  # held until the next change
    zone = pd.DataFrame(index=raw.index)
    # Sensors may stay silent for a while, but long gaps stay empty
    zone["temp"] = raw[[f"{r}_temp" for r in rooms]].ffill(limit=12).mean(axis=1, skipna=False)
    zone["valve"] = positions.mean(axis=1, skipna=False)
    zone["supply"] = raw["supply_temp"].ffill(limit=12)
    zone["outdoor"] = raw["outdoor_temp"].ffill(limit=12)
    # The solar sensor writes nothing while it stays at zero, so nights look like gaps
    zone["solar"] = raw["solar_radiation"].ffill(limit=18 * 12)
    return zone.resample(STEP).mean()


def build_samples(zone, horizon):
    """Features known at time t, plus the planned valve opening up to t + horizon."""
    steps = horizon * PER_HOUR
    temp, valve = zone["temp"], zone["valve"]
    hour = zone.index.hour + zone.index.minute / 60

    x = pd.DataFrame(index=zone.index)
    x["temp"] = temp
    for lag in (1, 3, 6):
        x[f"temp_change_{lag}h"] = temp - temp.shift(lag * PER_HOUR)
    x["valve_last_1h"] = valve.rolling(PER_HOUR).mean()
    x["valve_1h_to_3h"] = valve.rolling(2 * PER_HOUR).mean().shift(PER_HOUR)
    x["valve_3h_to_6h"] = valve.rolling(3 * PER_HOUR).mean().shift(3 * PER_HOUR)
    x["valve_planned"] = valve.rolling(steps).mean().shift(-steps)
    x["supply_minus_temp"] = zone["supply"] - temp
    x["outdoor_minus_temp"] = zone["outdoor"] - temp
    x["solar"] = zone["solar"]
    x["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    x["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    y = (temp.shift(-steps) - temp).rename("change")
    data = x.join(y).dropna()
    return data[data.index.month.isin(HEATING_MONTHS)]


def split(data, val_from, test_from, horizon):
    """Split by time. A sample never reaches into the next period."""
    reach = data.index + pd.Timedelta(hours=horizon)
    val_from, test_from = pd.Timestamp(val_from, tz="UTC"), pd.Timestamp(test_from, tz="UTC")
    train = data[reach < val_from]
    val = data[(data.index >= val_from) & (reach < test_from)]
    test = data[data.index >= test_from]
    return train, val, test


def fit_linear(x, y):
    design = np.column_stack([x, np.ones(len(x))])
    weights = np.linalg.lstsq(design, y, rcond=None)[0]
    return lambda inputs: np.column_stack([inputs, np.ones(len(inputs))]) @ weights


def constraint_masks(n_inputs, valve_columns):
    """Per layer: which weights are forced to zero, and which must not be negative.

    Each hidden layer has free units, which never see the valve, and rising units,
    whose value can only go up when the valve opens. Negative weights are never
    used on a path that starts at a valve input, so the output cannot go down.
    """
    sizes = [(n_inputs, None), (16, 8), (8, 4), (1, None)]
    masks = []
    for layer in range(3):
        n_in = sizes[layer][0] + (sizes[layer][1] or 0)
        n_out = sizes[layer + 1][0] + (sizes[layer + 1][1] or 0)
        keep, positive = np.ones((n_in, n_out)), np.zeros((n_in, n_out))
        if layer == 0:
            rising_in = valve_columns
        else:
            rising_in = list(range(sizes[layer][0], n_in))
        free_out = sizes[layer + 1][0]
        if layer < 2:
            keep[np.ix_(rising_in, range(free_out))] = 0
            positive[np.ix_(rising_in, range(free_out, n_out))] = 1
        else:
            positive[rising_in, 0] = 1
        masks.append((keep.astype(np.float32), positive.astype(np.float32)))
    return masks


def fit_network(x_train, y_train, x_val, y_val, seed, valve_columns=None):
    """Returns a Keras model taking raw values and giving the change in degrees.

    With valve_columns, the model can never predict a lower value for a more open valve.
    """
    import keras

    class Masked(keras.constraints.Constraint):
        def __init__(self, keep, positive):
            self.keep, self.positive = keep, positive

        def __call__(self, weights):
            ops = keras.ops
            return ops.where(self.positive > 0, ops.relu(weights), weights) * self.keep

    keras.utils.set_random_seed(seed)
    mean, std = x_train.mean(axis=0), x_train.std(axis=0)
    std[std == 0] = 1.0
    y_scale = y_train.std() or 1.0
    masks = constraint_masks(x_train.shape[1], valve_columns) if valve_columns else [None] * 3
    units = [24, 12, 1] if valve_columns else [16, 8, 1]

    def layers():
        model = keras.Sequential([keras.Input((x_train.shape[1],))])
        for n, mask, activation in zip(units, masks, ["relu", "relu", None]):
            model.add(keras.layers.Dense(n, activation=activation,
                                         kernel_constraint=Masked(*mask) if mask else None))
        return model

    scaled = layers()
    if valve_columns:  # start inside the allowed region
        for layer, (keep, positive) in zip(scaled.layers, masks):
            kernel, bias = layer.get_weights()
            kernel = np.where(positive > 0, np.abs(kernel), kernel) * keep
            layer.set_weights([kernel, bias])
    scaled.compile(optimizer=keras.optimizers.Adam(1e-3), loss="huber")
    scaled.fit((x_train - mean) / std, y_train / y_scale,
               validation_data=((x_val - mean) / std, y_val / y_scale),
               epochs=200, batch_size=256, verbose=0,
               callbacks=[keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True)])

    # Move the scaling into the first and last layers, so the device passes raw values
    # and the model only needs fully connected operations. Both scales are positive,
    # so weight signs, and with them the constraint, are unchanged.
    raw = layers()
    weights = scaled.get_weights()
    weights[1] = weights[1] - (mean / std) @ weights[0]
    weights[0] = weights[0] / std[:, None]
    weights[-2] = weights[-2] * y_scale
    weights[-1] = weights[-1] * y_scale
    raw.set_weights([w.astype(np.float32) for w in weights])
    return raw


def export_tflite(model, path, sample):
    """Write the .tflite file and check it gives the same result as Keras."""
    import tensorflow as tf
    from ai_edge_litert.interpreter import Interpreter

    shape = tf.TensorSpec([1, sample.shape[1]], tf.float32)
    concrete = tf.function(lambda inputs: model(inputs)).get_concrete_function(shape)
    path.write_bytes(tf.lite.TFLiteConverter.from_concrete_functions([concrete], model).convert())

    interpreter = Interpreter(model_path=str(path))
    interpreter.allocate_tensors()
    interpreter.set_tensor(interpreter.get_input_details()[0]["index"], sample[:1])
    interpreter.invoke()
    result = interpreter.get_tensor(interpreter.get_output_details()[0]["index"])[0, 0]
    expected = model.predict(sample[:1], verbose=0)[0, 0]
    if abs(result - expected) > 1e-3:
        raise SystemExit(f"TFLite output {result} differs from Keras {expected}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "history_5m.csv")
    parser.add_argument("--rooms", default="dining,kitchen,living")
    parser.add_argument("--valves", default="3,4,5")
    parser.add_argument("--horizons", default="1,3,6", help="hours")
    parser.add_argument("--val-from", default="2026-01-01")
    parser.add_argument("--test-from", default="2026-10-01")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", type=Path, default=ROOT / "model" / "output")
    args = parser.parse_args()

    zone = load_zone(args.data, args.rooms.split(","), [int(v) for v in args.valves.split(",")])
    args.out.mkdir(parents=True, exist_ok=True)
    report = {"rooms": args.rooms, "valves": args.valves, "horizons": {}}

    for horizon in (int(h) for h in args.horizons.split(",")):
        data = build_samples(zone, horizon)
        train, val, test = split(data, args.val_from, args.test_from, horizon)
        if min(len(train), len(val), len(test)) == 0:
            raise SystemExit(f"Empty period: train {len(train)}, validation {len(val)}, test {len(test)}")
        features = [c for c in data.columns if c != "change"]
        (x_train, y_train), (x_val, y_val), (x_test, y_test) = [
            (part[features].to_numpy(np.float32), part["change"].to_numpy(np.float32))
            for part in (train, val, test)]

        linear = fit_linear(x_train, y_train)
        valve_columns = [i for i, name in enumerate(features) if name.startswith("valve_")]
        network = fit_network(x_train, y_train, x_val, y_val, args.seed)
        rising = fit_network(x_train, y_train, x_val, y_val, args.seed, valve_columns)
        predict = {
            "no change": lambda x: np.zeros(len(x)),
            "linear": linear,
            "network": lambda x: network.predict(x, batch_size=4096, verbose=0)[:, 0],
            "constrained": lambda x: rising.predict(x, batch_size=4096, verbose=0)[:, 0],
        }

        # Opening the valve more must never lower the predicted temperature
        more_open = x_test.copy()
        more_open[:, features.index("valve_planned")] += 25

        scores = {}
        for name, model in predict.items():
            scores[name] = {"mae": float(np.mean(np.abs(model(x_test) - y_test)))}
            if name != "no change":
                difference = model(more_open) - model(x_test)
                scores[name]["valve_wrong_way"] = float(np.mean(difference < -1e-5))
                scores[name]["valve_no_effect"] = float(np.mean(np.abs(difference) <= 1e-5))
                scores[name]["valve_effect"] = float(np.mean(difference))

        print(f"\nHorizon {horizon} h: {len(train)} train, {len(val)} validation, {len(test)} test samples")
        for name, score in scores.items():
            extra = ""
            if "valve_effect" in score:
                extra = (f"   +25 % valve: {score['valve_effect']:+.3f} °C,"
                         f" wrong direction in {score['valve_wrong_way']:.0%},"
                         f" no effect in {score['valve_no_effect']:.0%}")
            print(f"  {name:11} mean error {score['mae']:.3f} °C{extra}")

        export_tflite(rising, args.out / f"zone_{horizon}h.tflite", x_test)
        report["horizons"][horizon] = {"features": features, "scores": scores}

    (args.out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nModels and report written to {args.out}")


if __name__ == "__main__":
    main()
