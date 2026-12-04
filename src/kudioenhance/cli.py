# -*- coding: utf-8 -*-
"""Command line interface.

    kudioenhance models                          # list architectures
    kudioenhance pretrained                      # list the published weights
    kudioenhance pretrained NAME                 # download them, check the hash
    kudioenhance init config.yaml                # write a starter config
    kudioenhance prepare zips/ data/vbd16k       # VoiceBank-DEMAND at 16 kHz
    kudioenhance synth    -c config.yaml -n exp1 # stage 1: mix the dataset
    kudioenhance train    -c config.yaml -n exp1 # stage 2: fit the model
    kudioenhance train    -c config.yaml -n exp1 --resume  # carry on
    kudioenhance evaluate -c config.yaml -n exp1 # stage 3: score the test split
    kudioenhance run      -c config.yaml -n exp1 # all three
    kudioenhance curves   -c config.yaml -n exp1 # did it actually learn?
    kudioenhance denoise runs/exp1 noisy.wav out.wav
    kudioenhance denoise runs/exp1 noisy/ clean/ --recursive --report
    kudioenhance denoise NAME noisy.wav out.wav  # published weights
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from kudioenhance._version import __version__

log = logging.getLogger("kudioenhance")

#: Written above the starter config. A YAML dump cannot carry comments, and
#: ``units: null`` is the one value in the file that does not explain itself.
STARTER_HEADER = """\
# kudioenhance starter config.
#
# model.units: null builds whichever architecture model.name picks at that
# architecture's default widths; `kudioenhance models` lists them. Give a
# list, e.g. [512, 512], to choose the widths yourself.

"""


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kudioenhance",
        description="Train and run learned speech-enhancement models.")
    parser.add_argument("--version", action="version",
                        version=f"kudioenhance {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("models", help="list the available architectures")

    pretrained = sub.add_parser(
        "pretrained",
        help="list the published weights, or download them into the cache")
    pretrained.add_argument(
        "names", nargs="*", metavar="NAME",
        help="download these and check their SHA-256; none lists them all")
    pretrained.add_argument(
        "--cache",
        help="folder the downloads are kept in (default: $KUDIOENHANCE_CACHE, "
             "or kudioenhance under $XDG_CACHE_HOME or ~/.cache)")

    init = sub.add_parser("init", help="write a starter config file")
    init.add_argument("path", nargs="?", default="config.yaml")

    prep = sub.add_parser(
        "prepare",
        help="bring VoiceBank-DEMAND to the model's rate, with a validation "
             "split, manifests and checksums")
    prep.add_argument("source",
                      help="folder with the corpus's zips, or the folders they "
                           "unpack to; nothing is downloaded")
    prep.add_argument("out", help="where the prepared corpus goes; point "
                                  "data.prepared at it")
    prep.add_argument("--sr", type=int, default=16000,
                      help="rate to resample to (default 16000)")
    prep.add_argument("--val-speakers",
                      help="comma-separated training speakers held out for "
                           "validation (default p226,p287)")
    prep.add_argument("--overwrite", action="store_true",
                      help="replace a corpus prepared into OUT before")

    for stage, help_text in (("synth", "mix the dataset and freeze the splits"),
                             ("train", "fit the model"),
                             ("evaluate", "score the test split"),
                             ("run", "synth + train + evaluate")):
        p = sub.add_parser(stage, help=help_text)
        p.add_argument("-c", "--config", required=True, help="YAML config")
        p.add_argument("-n", "--name", required=True, help="experiment name")
        if stage in ("train", "run"):
            p.add_argument("--epochs", type=int,
                           help="override train.epochs (use 1 for a smoke run)")
        if stage == "train":
            p.add_argument("--resume", action="store_true",
                           help="carry on from the run's resume.pt, after the "
                                "last epoch that finished (waveform-path "
                                "models; give a larger --epochs to extend a "
                                "finished run)")
        if stage in ("evaluate", "run"):
            p.add_argument("--pesq-scale", default="lqo",
                           choices=["lqo", "raw"],
                           help="PESQ scale: 'lqo' is MOS-LQO (what kudio has "
                                "always reported); 'raw' is the narrowband "
                                "P.862 score before the P.862.1 mapping. "
                                "raw 2.03 is about 1.66 MOS-LQO")
            p.add_argument("--pesq-mode", default="auto",
                           choices=["auto", "nb", "wb"],
                           help="PESQ bandwidth; 'auto' picks by sample rate")
            p.add_argument("--full", action="store_true",
                           help="also score PESQ, CSIG/CBAK/COVL, STOI and SDR, "
                                "what is installed of them (PESQ and the "
                                "composite ratings need kudio[pesq]; STOI and "
                                "SDR need kudio[eval] on kudio 4 and nothing "
                                "more on kudio 5)")
            p.add_argument("--metrics",
                           help="comma-separated metrics in kudio's names, "
                                "e.g. pesq,stoi,si_sdr; replaces the default "
                                "set and --full")
            p.add_argument("--speakers",
                           help="regular expression whose first group, found "
                                "in each file name, is the speaker; not given, "
                                "the p232 of VCTK's p232_001.wav; '' for none. "
                                "Under 10 speakers the intervals resample "
                                "sentences")
            p.add_argument("--dnsmos-dir",
                           help="folder of the DNSMOS models; given, DNSMOS "
                                "P.835 and P.808 are scored too")
            p.add_argument("--jobs", type=int, default=1,
                           help="files scored at once, each in its own process")

    denoise = sub.add_parser("denoise",
                             help="enhance a file, or a folder, with a trained run")
    denoise.add_argument("run_dir",
                         help="a run directory, e.g. runs/exp1, or the name of "
                              "published weights (`kudioenhance pretrained` "
                              "lists them; the first use downloads them)")
    denoise.add_argument("input")
    denoise.add_argument("output")
    denoise.add_argument("--recursive", action="store_true",
                         help="treat input/output as folders; the model is "
                              "loaded once for the whole tree")
    denoise.add_argument("--report", action="store_true",
                         help="also measure each file's noise floor "
                              "before and after (folder mode)")
    denoise.add_argument("--cache",
                         help="folder published weights are kept in, as "
                              "`kudioenhance pretrained --cache` takes it")

    curves = sub.add_parser("curves",
                            help="what the training run's history says")
    curves.add_argument("-c", "--config", required=True, help="YAML config")
    curves.add_argument("-n", "--name", required=True, help="experiment name")
    return parser


def _load(args):
    from kudioenhance.config import Config
    return Config.from_yaml(args.config)


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S")

    if args.command == "models":
        from kudioenhance.models import REGISTRY
        width = max(len(spec.description) for spec in REGISTRY.values())
        for name, spec in sorted(REGISTRY.items()):
            # in the form the config takes, so it can be pasted into one
            print(f"{name:10s}  {spec.description:{width}s}  "
                  f"units: {list(spec.default_units)}")
        return 0

    if args.command == "pretrained":
        return _pretrained(args.names, args.cache)

    if args.command == "init":
        from kudioenhance.config import Config
        path = Path(args.path)
        if path.exists():
            print(f"{path} already exists", file=sys.stderr)
            return 1
        Config().to_yaml(path)
        path.write_text(STARTER_HEADER + path.read_text(encoding="utf-8"),
                        encoding="utf-8")
        print(f"wrote {path}")
        return 0

    if args.command == "prepare":
        from kudioenhance.vbd import VALIDATION_SPEAKERS, prepare
        validation = (VALIDATION_SPEAKERS if args.val_speakers is None
                      else [s.strip() for s in args.val_speakers.split(",")
                            if s.strip()])
        try:
            summary = prepare(args.source, args.out, sr=args.sr,
                              validation=validation, overwrite=args.overwrite)
        except FileExistsError as e:
            print(e, file=sys.stderr)
            return 1
        counts = summary["utterances"]
        print(f"{counts['train']} train / {counts['val']} val / "
              f"{counts['test']} test pair(s) at {summary['sr']} Hz -> {args.out}")
        print(f"validation speakers: {', '.join(summary['validation_speakers'])}")
        return 0

    if args.command == "denoise":
        from kudioenhance.inference import Enhancer
        try:
            enhancer = Enhancer.load(args.run_dir, cache=args.cache)
        except (OSError, KeyError, ValueError) as e:
            # no such run, weights that would not download, or a hash or
            # an architecture that does not match: a sentence, not a trace
            print(e.args[0] if isinstance(e, KeyError) else e,
                  file=sys.stderr)
            return 1
        if args.recursive:
            result = enhancer.enhance_folder(args.input, args.output,
                                             report=args.report)
            print(f"{result.written}/{result.total} file(s) -> {args.output}")
            reduction = result.mean_reduction_db()
            if reduction is not None:
                print(f"  noise floor down {reduction:.1f} dB on average")
            for path, reason in result.failed[:10]:
                print(f"  failed: {path.name}: {reason}")
            return 1 if result.failed else 0
        enhancer.enhance_file(args.input, args.output)
        print(f"wrote {args.output}")
        return 0

    from kudioenhance import pipeline
    cfg = _load(args)

    if args.command == "curves":
        from kudioenhance.train import load_history, summarise_history
        path = cfg.history_path(args.name)
        if not path.is_file():
            print(f"{path} not found — train the model first", file=sys.stderr)
            return 1
        history = load_history(path)
        summary = summarise_history(history)
        print(f"{summary['epochs']} epoch(s), monitoring {summary['monitor']}")
        if summary["best"] is None:
            print("  no curves recorded")
            return 1
        print(f"  best   {summary['best']:.5f} at epoch {summary['best_epoch']}")
        print(f"  first  {summary['first']:.5f}   last {summary['last']:.5f}")
        if not summary["improved"]:
            # the failure mode worth naming: it ran, it saved, it learned nothing
            print("  the first epoch was the best one — this did not learn")
            return 1
        if summary["epochs"] < cfg.train.epochs:
            print(f"  stopped early ({cfg.train.epochs} configured)")
        return 0

    if args.command == "synth":
        if cfg.data.prepared:
            print(f"data.prepared is set: {cfg.data.prepared} is mixed and split "
                  f"already, so there is nothing to synthesize; run train",
                  file=sys.stderr)
            return 1
        pairs = pipeline.synthesize(cfg, args.name)
        print(f"{len(pairs)} pair(s) synthesized")
        return 0

    if args.command == "train":
        try:
            pipeline.train(cfg, args.name, epochs=args.epochs,
                           resume=args.resume)
        except (FileExistsError, FileNotFoundError) as e:
            print(e, file=sys.stderr)
            return 1
        except ValueError as e:
            # what --resume refuses: another config, or a model that
            # cannot resume; any other ValueError keeps its traceback
            if not args.resume:
                raise
            print(e, file=sys.stderr)
            return 1
        print(f"model -> {cfg.model_path(args.name)}")
        return 0

    from kudioenhance.evaluate import VCTK_SPEAKER
    speakers = VCTK_SPEAKER if args.speakers is None else (args.speakers or None)
    scoring = {"optional": args.full, "pesq_mode": args.pesq_mode,
               "pesq_scale": args.pesq_scale, "metrics": _metrics(args.metrics),
               "speakers": speakers, "dnsmos_dir": args.dnsmos_dir,
               "jobs": args.jobs}
    if args.command == "evaluate":
        _, summary = pipeline.evaluate(cfg, args.name, **scoring)
    else:
        try:
            summary = pipeline.run(cfg, args.name, epochs=args.epochs,
                                   **scoring)
        except FileExistsError as e:
            print(e, file=sys.stderr)
            return 1
    _print_summary(summary)
    print(f"report -> {cfg.report_path(args.name)}")
    print(f"table  -> {cfg.results_path(args.name)} (.tex, .json, .bib beside it)")
    return 0


def _pretrained(names, cache) -> int:
    from kudioenhance.pretrained import PRETRAINED, describe, fetch

    if not names:
        if not PRETRAINED:
            print(f"no pretrained weights are published with kudioenhance "
                  f"{__version__}")
            return 0
        for name in sorted(PRETRAINED):
            info = describe(PRETRAINED[name], cache)
            print(f"{name}  {info['model']}, {info['sr']} Hz  "
                  f"{info['description']}")
            print(f"    trained on {info['data']}; weights {info['licence']}")
            if info["card"]:
                print(f"    model card: {info['card']}")
            cached = info["cached"]
            print(f"    cached: {cached}" if cached else "    not downloaded")
        return 0
    status = 0
    for name in names:
        try:
            path = fetch(name, cache)
        except KeyError as e:
            print(e.args[0], file=sys.stderr)
            status = 1
        except (OSError, ValueError) as e:
            print(f"{name}: {e}", file=sys.stderr)
            status = 1
        else:
            print(f"{name} -> {path} (SHA-256 checked)")
    return status


def _metrics(text):
    if text is None:
        return None
    return [name.strip() for name in text.split(",") if name.strip()]


def _print_summary(summary) -> None:
    names = [key[len("noisy_"):] for key in summary if key.startswith("noisy_")]
    width = max([8] + [len(name) for name in names])
    for metric in names:
        noisy, enhanced = summary.get(f"noisy_{metric}"), summary.get(f"enhanced_{metric}")
        if noisy is None or enhanced is None:
            continue
        print(f"{metric:{width}s}  {noisy:8.3f} -> {enhanced:8.3f}  "
              f"({enhanced - noisy:+.3f})")


if __name__ == "__main__":
    sys.exit(main())
