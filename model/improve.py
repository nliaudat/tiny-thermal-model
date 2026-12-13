#!/usr/bin/env python3
"""Try improvements to the forecast of forecast.py, on real data only.

Each idea is judged on two winters that follow its training data:
    train 2022-23            judge on 2023-24
    train 2022-23, 2023-24   judge on 2024-25
The best one is then trained on 2022-23 to 2024-25 and scored once on 2025-26 onwards.
Training always stops on the last two months (March, April) of its latest winter.
"""
import json

import numpy as np
import pandas as pd
import torch

import forecast as f

DATA = f.ROOT / "data" / "training" / "real_1min.parquet"
BASE = ("now", "history", "time")


def extra_features(every):
    """Longer history, and the heating that the control formula in use would have applied.

    The valve is calculated from target and room temperature, it was not measured.
    """
    d = pd.read_parquet(DATA, columns=["time", "room_name", "room", "target", "outdoor"])
    d = d[d.time.dt.minute % every == 0].reset_index(drop=True)
    error = d["target"] - d["room"]
    linear = d["time"] < pd.Timestamp("2024-10-01", tz="UTC")
    d["valve"] = np.clip(np.where(linear, np.round((error + 1) / 2, 1), np.tanh(0.7 * error)), 0, 1)

    out = {}
    per_hour = 60 // every
    pieces = []
    for _, part in d.groupby("room_name", sort=False):
        series = part.set_index("time")[["valve", "room", "outdoor"]]
        grid = series.reindex(pd.date_range(series.index[0], series.index[-1], freq=f"{every}min"))
        columns = {}
        for near, far in [(0, 3), (3, 12), (12, 24), (24, 48), (48, 96)]:
            steps = (far - near) * per_hour
            mean = grid.rolling(steps, min_periods=steps // 2).mean().shift(near * per_hour)
            columns[f"heat_{near}_{far}h"] = mean["valve"]
            if far == 96:
                columns["long_room"] = mean["room"] - grid["room"]
                columns["long_outdoor"] = mean["outdoor"] - grid["room"]
        columns["heat_now"] = grid["valve"]
        pieces.append(pd.DataFrame(columns).reindex(series.index).set_index(part.index))
    out = pd.concat(pieces).sort_index()
    return out.fillna(0).astype("float32")


class Data:
    def __init__(self, every):
        features, self.change, self.season, _ = f.load(DATA, every)
        self.features = pd.concat([features, extra_features(every)], axis=1)
        time = pd.read_parquet(DATA, columns=["time"])["time"]
        self.month = time[time.dt.minute % every == 0].dt.month.to_numpy()

    def inputs(self, groups):
        names = f.columns(self.features, *[g for g in groups if g in BASE])
        if "heating" in groups:
            names += [c for c in self.features if c.startswith("heat_")]
        if "long" in groups:
            names += ["long_room", "long_outdoor"]
        return names, self.features[names].to_numpy("float32")


def run(data, config, train_seasons, seed=1):
    """Train on the given winters; returns the predictor and its inputs for all samples."""
    names, x = data.inputs(config["groups"])
    used = np.isin(data.season, train_seasons)
    stop = (data.season == train_seasons[-1]) & np.isin(data.month, [3, 4])
    fit = used & ~stop
    weight = None
    if config.get("recent"):
        weight = np.where(data.season[fit] == train_seasons[-1], config["recent"], 1.0)
    predict = f.network(x[fit], data.change[fit], x[stop], data.change[stop], seed,
                        hidden=config.get("hidden", (32, 16)),
                        weight_decay=config.get("decay", 1e-2), weight=weight)
    return predict, x


def merge(members):
    """One network that gives the average of several trained on the same data.

    Their layers are placed side by side; the weights between members stay zero.
    """
    _, mean, std, scale = members[0].parts
    layers = [[m for m in member.parts[0] if isinstance(m, torch.nn.Linear)] for member in members]
    merged = []
    for depth in range(3):
        weights = [own[depth].weight.detach() for own in layers]
        biases = [own[depth].bias.detach() for own in layers]
        if depth == 0:    # the inputs are shared
            weight, bias = torch.cat(weights), torch.cat(biases)
        elif depth == 2:  # the outputs are averaged
            weight, bias = torch.cat(weights, dim=1) / len(members), sum(biases) / len(members)
        else:
            weight, bias = torch.block_diag(*weights), torch.cat(biases)
        layer = torch.nn.Linear(weight.shape[1], weight.shape[0])
        layer.weight.data, layer.bias.data = weight.clone(), bias.clone()
        merged.append(layer)
    model = torch.nn.Sequential(merged[0], torch.nn.ReLU(), merged[1], torch.nn.ReLU(), merged[2])

    def predict(inputs):
        with torch.no_grad():
            return model(torch.from_numpy((inputs - mean) / std)).numpy() * scale

    predict.parts = (model, mean, std, scale)
    return predict


def relative(data, prediction, mask):
    """Mean over horizons of the error divided by the error of "no change"."""
    truth = data.change[mask]
    return float(np.mean(f.mae(prediction, truth) / f.mae(np.zeros_like(truth), truth)))


FOLDS = [(["2022-23"], "2023-24"), (["2022-23", "2023-24"], "2024-25")]


def judge(data, config):
    scores = []
    for train_seasons, season in FOLDS:
        predict, x = run(data, config, train_seasons)
        mask = data.season == season
        scores.append(relative(data, predict(x[mask]), mask))
    return scores


def main():
    torch.set_num_threads(6)
    coarse, fine = Data(15), None
    trials = [
        ("as before", {}),
        ("+ calculated heating", {"groups": BASE + ("heating",)}),
        ("+ 48-96 h history", {"groups": BASE + ("long",)}),
        ("+ both", {"groups": BASE + ("heating", "long")}),
        ("smaller network 16-8", {"hidden": (16, 8)}),
        ("larger network 64-32", {"hidden": (64, 32)}),
        ("stronger regularisation", {"decay": 0.3}),
        ("latest winter counts double", {"recent": 2.0}),
        ("a sample every 5 minutes", {"every": 5}),
    ]
    print(f"{'change':32} 2023-24   2024-25   mean   (error relative to 'no change')")
    results = {}
    for name, change in trials:
        config = {"groups": BASE, **change}
        if config.get("every") == 5:
            fine = fine or Data(5)
        data = fine if config.get("every") == 5 else coarse
        scores = judge(data, config)
        results[name] = (np.mean(scores), config)
        print(f"{name:32} {scores[0]:.3f}     {scores[1]:.3f}     {np.mean(scores):.3f}", flush=True)

    # Combine the changes that each helped
    reference = results["as before"][0]
    combined = {"groups": BASE}
    for name, (score, config) in results.items():
        if score < reference - 0.003:
            for key, value in config.items():
                if key == "groups":
                    combined["groups"] = tuple(dict.fromkeys(combined["groups"] + value))
                else:
                    combined[key] = value
    data = fine if combined.get("every") == 5 else coarse
    scores = judge(data, combined)
    results["combined"] = (np.mean(scores), combined)
    print(f"{'combined: ' + str(combined):32}\n{'':32} {scores[0]:.3f}     {scores[1]:.3f}     {np.mean(scores):.3f}")

    best = min(results, key=lambda name: results[name][0])
    config = results[best][1]
    print(f"\nChosen on the earlier winters: {best}")

    # Final score on the winters that took no part in the choice
    train_seasons = ["2022-23", "2023-24", "2024-25"]
    test_seasons = ["2025-26", "2026-27"]
    report = {}
    for label, chosen, members in [("as before", {"groups": BASE}, 1),
                                   ("chosen", config, 1),
                                   ("chosen, average of 5 models", config, 5)]:
        data = fine if chosen.get("every") == 5 else coarse
        mask = np.isin(data.season, test_seasons) if data is coarse else (
            np.isin(data.season, test_seasons))
        models = []
        for seed in range(1, members + 1):
            predict, x = run(data, chosen, train_seasons, seed)
            models.append(predict)
        if members > 1:
            predict = merge(models)
            average = np.mean([m(x[mask]) for m in models], axis=0)
            if np.abs(predict(x[mask]) - average).max() > 1e-4:
                raise SystemExit("The merged network differs from the average")
            out = f.ROOT / "model" / "output" / "per_horizon"
            out.mkdir(parents=True, exist_ok=True)
            f.export(predict, data.inputs(chosen["groups"])[0], out)
        truth = data.change[mask]
        error = f.mae(predict(x[mask]), truth)
        none = f.mae(np.zeros_like(truth), truth)
        report[label] = error.tolist()
        report[f"no change ({label})"] = none.tolist()
        print(f"{label:32}" + "".join(f"  {e:.3f}" for e in error)
              + f"   {100 * (np.mean(error / none) - 1):+.1f} % vs no change")
    print(f"{'no change':32}" + "".join(f"  {e:.3f}" for e in none))
    report["config"] = {k: list(v) if isinstance(v, tuple) else v for k, v in config.items()}
    (f.ROOT / "model" / "output" / "improve_report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
