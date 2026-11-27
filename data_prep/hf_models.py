"""Pre-download every model in data/registry.yaml into the Hugging Face cache.

Run from the project root:
    python data_prep\\hf_models.py
    python data_prep\\hf_models.py --only bert_base_uncased,roberta_base

Uses huggingface_hub.snapshot_download. Flax, TensorFlow, ONNX and OpenVINO files are skipped to save disk.
A model that fails is logged in data/processed/HF_MODELS_FAILED.md and skipped.
The script exits with 0 even when some downloads fail.
"""
import argparse
import datetime
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import common  # noqa: E402

REGISTRY_PATH = os.path.join(ROOT, "data", "registry.yaml")
IGNORE = ["*.msgpack", "*.h5", "*.ot", "*flax*", "tf_model*", "rust_model*",
          "*.onnx", "onnx/*", "openvino/*", "*.tflite"]
FAILED_NAME = "HF_MODELS_FAILED.md"


def log(msg):
    print(msg, flush=True)


def short_error(exc):
    msg = f"{type(exc).__name__}: {exc}"
    return " ".join(msg.split()).replace("|", "/")[:300]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Pre-download the models in data/registry.yaml.")
    ap.add_argument("--registry", default=REGISTRY_PATH)
    ap.add_argument("--out", default=common.PROCESSED)
    ap.add_argument("--only", default="", help="comma-separated model names")
    args = ap.parse_args(argv)

    import yaml
    from huggingface_hub import snapshot_download

    with open(args.registry, encoding="utf-8") as f:
        registry = yaml.safe_load(f)
    models = registry.get("models") or []
    if args.only:
        wanted = {x.strip() for x in args.only.split(",") if x.strip()}
        models = [m for m in models if m["name"] in wanted]

    done, failed = [], []
    for m in models:
        hf_id = m["hf_id"]
        log(f"downloading {m['name']} ({hf_id}) ...")
        try:
            path = snapshot_download(repo_id=hf_id, ignore_patterns=IGNORE)
            log(f"done {m['name']}: {path}")
            done.append(m["name"])
        except Exception as exc:  # one failed model must not stop the others
            log(f"FAILED {m['name']}: {short_error(exc)}")
            log(traceback.format_exc())
            failed.append((m["name"], hf_id, short_error(exc)))

    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)
    lines = [
        "# Model download failures (data_prep/hf_models.py)",
        "",
        f"Last run: {datetime.datetime.now().isoformat(timespec='seconds')}",
        "",
        "| name | hf_id | error |",
        "|---|---|---|",
    ]
    lines.extend(f"| {n} | {h} | {e} |" for n, h, e in failed)
    if not failed:
        lines.append("")
        lines.append("No failures in the last run.")
    lines.append("")
    with open(os.path.join(out_dir, FAILED_NAME), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))
    log(f"summary: {len(done)} models ready, {len(failed)} failed (see {FAILED_NAME})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
