"""Train or reproduce the F4 soft-tree delivery promises."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from process.prepare import load_split
from utils.config import DATA_FILES, EPOCHS, ROOT, SEED, WINDOWS
from utils.data import fold_rows, holdout_pool, log, save_json


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "predict", "prepare"), nargs="?", default="train",
                        help="train new weights, predict from saved weights, or prepare the CSV cache")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data",
                        help="directory containing the two CSVs from the official data package")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "outputs" / "cache")
    parser.add_argument("--output-dir", type=Path, help="defaults to outputs/train or outputs/predict")
    parser.add_argument("--weights-dir", type=Path, default=ROOT / "checkpoints",
                        help="checkpoint directory for predict")
    parser.add_argument("--folds", choices=WINDOWS, nargs="+", default=tuple(WINDOWS))
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:<index>")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if args.threads < 1 or args.epochs < 1 or not 0 <= args.seed < 2 ** 32:
        parser.error("Use positive thread and epoch counts and a seed in [0, 2**32)")
    return args


def run(args, train, test, digests, output, reference):
    import torch

    from process.evaluate import evaluate
    from utils.training import checkpoint_path, load_checkpoint, predict_quantiles, save_checkpoint, train_model

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Use a CPU or CUDA device")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --device cpu, or use a CUDA-enabled PyTorch environment.")
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("high")
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else None
    log(args.action, str(device), gpu or "", f"torch={torch.__version__}")
    train_digest = digests["train"]
    excluded = holdout_pool(len(train["y"]))
    report = {
        "action": args.action,
        "device": str(device),
        "gpu": gpu,
        "torch": torch.__version__,
        "data_sha256": digests,
        "folds": {},
    }
    for name in dict.fromkeys(args.folds):
        start = perf_counter()
        fold = fold_rows(train, test, name, excluded)
        future = test if name == "official" else train
        holdout_fit = fold.fit[~excluded[fold.fit]]
        stages = (
            (False, fold.fit, future, fold.query, "main"),
            (True, holdout_fit, train, fold.calibration, "holdout"),
        )
        predictions, runs = [], {}
        for holdout, fit, dataset, query, role in stages:
            if args.action == "train":
                net, vocab, info = train_model(train, fit, fold.cutoff, fold.observed, device=device,
                                               seed=args.seed, epochs=args.epochs, name=f"{name}/{role}")
                info.update(seed=args.seed, epochs=args.epochs)
                path = checkpoint_path(output / "checkpoints", name, holdout)
                save_checkpoint(path, net.state_dict(), vocab.counts, name, holdout,
                                train_digest, args.seed, args.epochs)
            else:
                path = checkpoint_path(args.weights_dir, name, holdout)
                net, vocab, info = load_checkpoint(path, name, holdout, train_digest, device)
                log(name, role, f"loaded {path.name}")
            predictions.append(predict_quantiles(net, vocab, dataset, query, device))
            runs[role] = info | {"fit_rows": len(fit), "prediction_rows": len(query)}
            del net
        quantiles, calibration = predictions
        result = evaluate(name, train, future, fold, quantiles, calibration,
                          output, args.data_dir / DATA_FILES["test"])
        result["models"] = runs
        result["seconds"] = perf_counter() - start
        if name == "official":
            log(name, f"{result['query_rows']:,} rows", f"mean={result['promise_mean_hours']:.4f} h",
                output / "submission.csv")
        else:
            scores = result["scores"]
            log(name, f"A={scores['A']:.4f}", f"B={scores['B']:.4f}")
        if digests == reference["data_sha256"]:
            if name == "official":
                result["reference_mean_delta_hours"] = (
                    result["promise_mean_hours"] - reference["submission"]["mean_hours"]
                )
            else:
                result["reference_score_deltas"] = {
                    key: value - reference["validation"][name][key] for key, value in result["scores"].items()
                }
        report["folds"][name] = result
        if {"early", "late"} <= report["folds"].keys():
            report["two_window_mean_A"] = sum(report["folds"][window]["scores"]["A"]
                                              for window in ("early", "late")) / 2
        save_json(output / "metrics.json", report)


def main():
    args = arguments()
    output = args.output_dir or ROOT / "outputs" / args.action
    reference = json.loads((ROOT / "reports" / "reference.json").read_text(encoding="utf-8"))
    datasets, digests = {}, {}
    bundled = args.action == "predict" and args.weights_dir.resolve() == ROOT / "checkpoints"
    for split in DATA_FILES:
        expected = reference["data_sha256"][split] if bundled else None
        datasets[split], digests[split] = load_split(args.data_dir, args.cache_dir, split, expected)
    if args.action != "prepare":
        run(args, datasets["train"], datasets["test"], digests, output, reference)


if __name__ == "__main__":
    main()
