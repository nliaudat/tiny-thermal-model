#!/usr/bin/env python3
"""Study which inputs and models predict room temperature best, on real data only.

Reads data/training/real_1min.parquet (see tools/raw_convert), one sample per 15 minutes.
The model predicts the temperature change 1 to 48 hours ahead, without knowing the room.

    training    2022-23 and 2023-24
    validation  2024-25          stops the training and chooses the inputs
    test        2025-26 onwards  only reported

The water temperatures exist from December 2024 only, so they are studied apart:
training on 2024-25, test on 2025-26 onwards, with and without them.
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
HOURS = [1, 3, 6, 12, 24, 48]
TRAIN, VALIDATION, TEST = ["2022-23", "2023-24"], ["2024-25"], ["2025-26", "2026-27"]
WINDOWS = ["0_3h", "3_12h", "12_24h", "24_48h"]


def load(path, every=15):
    """One sample per `every` minutes, with every candidate feature.

    Temperatures are relative to the present room temperature.
    """
    d = pd.read_parquet(path)
    d = d[d.time.dt.minute % every == 0].reset_index(drop=True)
    room = d["room"]
    f = {"room_level": room - 21,
         "outdoor": d["outdoor"] - room,
         "solar": d["solar"] / 500,
         "target": d["target"] - room}
    for h in [1, 3, 6, 12, 24, 48]:
        f[f"past_room_{h}h"] = d[f"room_{h}h_ago"] - room
    for w in WINDOWS:
        for name in ["room", "target", "outdoor"]:
            f[f"past_{name}_{w}"] = d[f"{name}_mean_{w}"] - room
        f[f"past_solar_{w}"] = d[f"solar_mean_{w}"] / 500

    local = d["time"].dt.tz_convert("Europe/Zurich")
    day = 2 * np.pi * (local.dt.hour + local.dt.minute / 60) / 24
    year = 2 * np.pi * local.dt.dayofyear / 365
    f.update(time_day_sin=np.sin(day), time_day_cos=np.cos(day),
             time_year_sin=np.sin(year), time_year_cos=np.cos(year))

    # Water circuit. Missing values become "no difference", marked by a flag.
    f["water_known"] = d["supply"].notna().astype("float32")
    f["water_supply"] = (d["supply"] - room).fillna(0) / 10
    f["water_return"] = (d["return"] - room).fillna(0) / 10
    for w in WINDOWS:
        f[f"water_supply_{w}"] = (d[f"supply_mean_{w}"] - room).fillna(0) / 10

    # Weather that will really happen: stands for a perfect forecast
    outdoor = d.drop_duplicates("time").set_index("time")[["outdoor", "solar"]].sort_index()
    grid = outdoor.reindex(pd.date_range(outdoor.index[0], outdoor.index[-1],
                                         freq=f"{every}min", tz="UTC"))
    for h in [6, 24, 48]:
        steps = h * 60 // every
        ahead = grid.rolling(steps, min_periods=steps // 2).mean().shift(-steps)
        values = ahead.reindex(d["time"])
        f[f"forecast_outdoor_{h}h"] = (values["outdoor"].to_numpy() - room).fillna(d["outdoor"] - room)
        f[f"forecast_solar_{h}h"] = pd.Series(values["solar"].to_numpy() / 500).fillna(0)

    features = pd.DataFrame(f).astype("float32")
    change = np.stack([(d[f"room_in_{h}h"] - room).to_numpy("float32") for h in HOURS], axis=1)
    return features, change, d["season"].to_numpy(), d["room_name"].to_numpy()


def columns(features, *groups):
    now = ["room_level", "outdoor", "solar", "target"]
    wanted = {"now": lambda c: c in now,
              "history": lambda c: c.startswith("past_"),
              "time": lambda c: c.startswith("time_"),
              "water": lambda c: c.startswith("water_"),
              "forecast": lambda c: c.startswith("forecast_")}
    return [c for c in features.columns if any(wanted[g](c) for g in groups)]


def mae(prediction, truth):
    return np.nanmean(np.abs(prediction - truth), axis=0)


def linear(x_train, y_train, x):
    result = np.empty((len(x), len(HOURS)), "float32")
    design = np.column_stack([x_train, np.ones(len(x_train))]).astype("float64")
    for j in range(len(HOURS)):
        keep = ~np.isnan(y_train[:, j])
        a = design[keep]
        weights = np.linalg.solve(a.T @ a + 10 * np.eye(a.shape[1]), a.T @ y_train[keep, j])
        result[:, j] = x @ weights[:-1] + weights[-1]
    return result


def network(x_train, y_train, x_val, y_val, seed, hidden=(32, 16), epochs=40,
            weight_decay=1e-2, weight=None):
    torch.manual_seed(seed)
    mean, std = x_train.mean(0), x_train.std(0)
    std[std < 1e-6] = 1
    scale = np.nanstd(y_train, axis=0).astype("float32")
    x = torch.from_numpy((x_train - mean) / std)
    y = torch.from_numpy(y_train / scale)
    w = torch.ones(len(x)) if weight is None else torch.from_numpy(weight.astype("float32"))
    xv, yv = torch.from_numpy((x_val - mean) / std), torch.from_numpy(y_val / scale)

    model = torch.nn.Sequential(
        torch.nn.Linear(x.shape[1], hidden[0]), torch.nn.ReLU(),
        torch.nn.Linear(hidden[0], hidden[1]), torch.nn.ReLU(),
        torch.nn.Linear(hidden[1], y_train.shape[1]))
    with torch.no_grad():  # start from "no change"
        model[-1].weight *= 0.1
        model[-1].bias.zero_()

    def loss_of(inputs, truth, sample_weight=None):
        known = ~torch.isnan(truth)
        if sample_weight is not None:
            known = known * sample_weight[:, None]
        error = torch.nn.functional.smooth_l1_loss(
            model(inputs), torch.nan_to_num(truth), reduction="none", beta=0.5)
        return (error * known).sum() / known.sum()

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=weight_decay)
    best, best_state, patience = 1e9, None, 0
    for _ in range(epochs):
        for batch in torch.randperm(len(x)).split(1024):
            optimizer.zero_grad()
            loss_of(x[batch], y[batch], w[batch]).backward()
            optimizer.step()
        with torch.no_grad():
            score = loss_of(xv, yv).item()
        if score < best - 1e-4:
            best, patience = score, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= 6:
                break
    model.load_state_dict(best_state)

    def predict(inputs):
        with torch.no_grad():
            return model(torch.from_numpy((inputs - mean) / std)).numpy() * scale

    predict.parts = (model, mean, std, scale)
    return predict


def boosting(x_train, y_train, x):
    """A much larger model, to see how much can be predicted at all."""
    result = np.empty((len(x), len(HOURS)), "float32")
    for j in range(len(HOURS)):
        keep = ~np.isnan(y_train[:, j])
        model = HistGradientBoostingRegressor(loss="absolute_error", max_iter=150,
                                              learning_rate=0.05, min_samples_leaf=500,
                                              random_state=0)
        model.fit(x_train[keep], y_train[keep, j])
        result[:, j] = model.predict(x)
    return result


def table(title, rows):
    print(f"\n{title}")
    print(f"  {'':34}" + "".join(f"{h:>6} h" for h in HOURS) + "   vs no change")
    reference = rows["no change"]
    for name, values in rows.items():
        ratio = np.mean(values / reference)
        print(f"  {name:34}" + "".join(f"  {v:.3f}" for v in values) + f"   {100 * (ratio - 1):+5.1f} %")


def export(predict, names, path):
    """One small .tflite per horizon: the features as listed, to a single value in °C."""
    import keras
    import tensorflow as tf
    from ai_edge_litert.interpreter import Interpreter

    model, mean, std, scale = predict.parts
    layers = [(m.weight.detach().numpy().T.copy(), m.bias.detach().numpy().copy())
              for m in model if isinstance(m, torch.nn.Linear)]
    kernel, bias = layers[0]
    layers[0] = (kernel / std[:, None], bias - (mean / std) @ kernel)
    for j, hours in enumerate(HOURS):
        kernel, bias = layers[-1]
        last = (kernel[:, j:j + 1] * scale[j], bias[j:j + 1] * scale[j])
        single = keras.Sequential([keras.Input((len(names),)),
                                   keras.layers.Dense(len(layers[0][1]), activation="relu"),
                                   keras.layers.Dense(len(layers[1][1]), activation="relu"),
                                   keras.layers.Dense(1)])
        for layer, weights in zip(single.layers, layers[:-1] + [last]):
            layer.set_weights([w.astype("float32") for w in weights])
        concrete = tf.function(lambda v: single(v)).get_concrete_function(
            tf.TensorSpec([1, len(names)], tf.float32))
        file = path / f"forecast_{hours}h.tflite"
        file.write_bytes(tf.lite.TFLiteConverter.from_concrete_functions([concrete], single).convert())

        sample = (mean + std).astype("float32")[None]
        interpreter = Interpreter(model_path=str(file))
        interpreter.allocate_tensors()
        interpreter.set_tensor(interpreter.get_input_details()[0]["index"], sample)
        interpreter.invoke()
        got = interpreter.get_tensor(interpreter.get_output_details()[0]["index"])[0, 0]
        if abs(got - predict(sample)[0, j]) > 1e-3:
            raise SystemExit("TFLite output differs from the trained model")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "training" / "real_1min.parquet")
    parser.add_argument("--out", type=Path, default=ROOT / "model" / "output")
    args = parser.parse_args()
    torch.set_num_threads(6)

    features, change, season, room = load(args.data)
    train, val, test = (np.isin(season, s) for s in (TRAIN, VALIDATION, TEST))
    print(f"samples: train {train.sum()}, validation {val.sum()}, test {test.sum()}", flush=True)
    zero = np.zeros_like(change)

    sets = {"now": ("now",),
            "now + history": ("now", "history"),
            "now + history + time": ("now", "history", "time"),
            "with perfect weather forecast": ("now", "history", "time", "forecast")}
    rows_val = {"no change": mae(zero[val], change[val])}
    rows_test = {"no change": mae(zero[test], change[test])}
    fitted, scores = {}, {}
    for label, groups in sets.items():
        names = columns(features, *groups)
        x = features[names].to_numpy()
        both = linear(x[train], change[train], x[val | test])
        full = np.zeros_like(change)
        full[val | test] = both
        rows_val[f"linear, {label}"] = mae(full[val], change[val])
        rows_test[f"linear, {label}"] = mae(full[test], change[test])
        predict = network(x[train], change[train], x[val], change[val], seed=1)
        rows_val[f"network, {label}"] = mae(predict(x[val]), change[val])
        rows_test[f"network, {label}"] = mae(predict(x[test]), change[test])
        fitted[label] = (predict, names, x)
        scores[label] = np.mean(rows_val[f"network, {label}"] / rows_val["no change"])
        print(f"done: {label} ({len(names)} inputs)", flush=True)

    # A forecast is not available on the device yet, so it is not a candidate
    chosen = min((s for s in scores if "forecast" not in s), key=scores.get)
    predict, names, x = fitted[chosen]
    boosted = boosting(x[train], change[train], x[test])
    rows_test[f"large model (boosting), {chosen}"] = mae(boosted, change[test])

    table("Validation 2024-25, mean error °C", rows_val)
    table("Test 2025-26 onwards, mean error °C", rows_test)
    print(f"\nInputs chosen on validation: {chosen} ({len(names)} inputs)")

    seeds = [mae(network(x[train], change[train], x[val], change[val], seed)(x[test]), change[test])
             for seed in (2, 3)] + [rows_test[f"network, {chosen}"]]
    print("Test error over 3 seeds, lowest to highest, per horizon:",
          "  ".join(f"{a:.3f}-{b:.3f}" for a, b in zip(np.min(seeds, 0), np.max(seeds, 0))))

    rows = {"no change": mae(zero[test], change[test]), "trained on all rooms": rows_test[f"network, {chosen}"]}
    unseen = np.full_like(change, np.nan)
    for name in np.unique(room):
        other = room != name
        model = network(x[train & other], change[train & other], x[val & other], change[val & other], 1)
        unseen[test & ~other] = model(x[test & ~other])
    rows["room never seen in training"] = mae(unseen[test], change[test])
    table("Any room? Each room predicted by a model trained on the other three", rows)

    # Water temperatures: one season to learn from, the last month of it to stop
    time = pd.read_parquet(args.data, columns=["time"])["time"]
    time = time[time.dt.minute % 15 == 0].dt.tz_localize(None).to_numpy()
    wet = features["water_known"].to_numpy() == 1
    cut = np.datetime64("2025-03-15")
    w_train = (season == "2024-25") & wet & (time < cut)
    w_val = (season == "2024-25") & wet & (time >= cut)
    w_test = test & wet
    rows = {"no change": mae(zero[w_test], change[w_test])}
    for label, groups in {"without water temperatures": ("now", "history", "time"),
                          "with water temperatures": ("now", "history", "time", "water")}.items():
        used = features[[c for c in columns(features, *groups) if c != "water_known"]].to_numpy()
        model = network(used[w_train], change[w_train], used[w_val], change[w_val], 1)
        rows[label] = mae(model(used[w_test]), change[w_test])
    table(f"Water temperatures, trained on {w_train.sum()} samples of 2024-25", rows)

    # The chosen inputs, retrained with 2024-25 too: the only training winter heated
    # like the test winters. Its last two months stop the training.
    last = (season == "2024-25") & (time >= np.datetime64("2025-03-01"))
    more = (train | val) & ~last
    final = network(x[more], change[more], x[last], change[last], seed=1)
    rows = {"no change": mae(zero[test], change[test]),
            "trained on 2022-24": rows_test[f"network, {chosen}"],
            "trained with 2024-25 added": mae(final(x[test]), change[test])}
    table("Adding the latest winter to the training, test error", rows)
    rows_test["final"] = rows["trained with 2024-25 added"]

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "per_horizon").mkdir(exist_ok=True)
    export(final, names, args.out / "per_horizon")
    report = {"inputs": names, "test": {k: v.tolist() for k, v in rows_test.items()}}
    (args.out / "forecast_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nExported forecast_<hours>h.tflite to {args.out}")


if __name__ == "__main__":
    main()
