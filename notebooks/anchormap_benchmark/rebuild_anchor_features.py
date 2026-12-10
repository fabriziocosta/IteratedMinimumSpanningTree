"""Regenerate public AnchorMap text/vision inputs without claiming author-original arrays.

Runs on Apple MPS with float16 by default (CPU float32 fallback), with pinned public
dataset/model revisions. Outputs only regenerated/*.npz, never prepared/*.npz.
`--prefetch-only` downloads assets without computing any embeddings. `--wait-for`
allows pre-fetch while a separate timed run is active and delays accelerator work.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import time

import numpy as np

RECIPE = "https://github.com/jacobgil/anchormap/blob/4725aecff17bbcf840d619be8c2b2646c9a4ffe8/bench/prep_embed.py"
QWEN = "Qwen/Qwen3-Embedding-0.6B"
QWEN_RAW = "Qwen/Qwen2.5-0.5B"
MINI = "sentence-transformers/all-MiniLM-L6-v2"
DINO = "facebook/dinov2-small"
CLIP = "openai/clip-vit-base-patch32"
RESNET = "microsoft/resnet-50"
MODELS = {
    QWEN: "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
    QWEN_RAW: "060db6499f32faf8b98477b0a26969ef7d8b9987",
    MINI: "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    DINO: "ed25f3a31f01632728cabb09d1542f84ab7b0056",
    CLIP: "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
    RESNET: "34c2154c194f829b11125337b98c8f5f9965ff19",
}
# Archive order, source columns, split and deterministic row sample are upstream's.
AG = ("fancyzhx/ag_news", "eb185aade064a813bc0b7f42de02595523103ca4",
      ("data/train-00000-of-00001.parquet",), "text", 30_000)
DB = ("fancyzhx/dbpedia_14", "9abd46cf7fc8b4c64290f26993c540b92aa145ac",
      ("dbpedia_14/train-00000-of-00001.parquet",), "content", 30_000)
BANK = ("mteb/banking77", "18072d2685ea682290f7b8924d94c62acc19c0b2",
        ("data/train-00000-of-00001.parquet", "data/test-00000-of-00001.parquet"), "text", None)
EMO = ("dair-ai/emotion", "cab853a1dbdf4c42c2b3ef2173804746df8825fe",
       ("split/train-00000-of-00001.parquet",), "text", None)
CIFAR_URLS = {
    10: ("https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz",
         "c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd"),
    100: ("https://www.cs.toronto.edu/~kriz/cifar-100-binary.tar.gz",
          "58a81ae192c23a4be8b1804d68e518ed807d710a4eb253b1f2a199162a40d8ec"),
}
# The university mirror exposes the same CIFAR image rows as lossless PNG in
# Parquet, much faster than the archive server on some networks. Use pinned
# Parquet by default and fall back to checksum-validated binary archives.
CIFAR_PARQUET = {
    10: ("uoft-cs/cifar10", "0b2714987fa478483af9968de7c934580d0bb9a2", "plain_text", "label"),
    100: ("uoft-cs/cifar100", "aadb3af77e9048adbea6b47c21a81e47dd092ae5", "cifar100", "fine_label"),
}
TEXT = {
    "llm_news20": (QWEN, "last", 512, None),
    "st_news20": (MINI, "mean", 256, None),
    "llm_agnews": (QWEN, "last", 512, AG),
    "llmh_agnews": (QWEN_RAW, "mean_raw", 512, AG),
    "llm_dbpedia": (QWEN, "last", 512, DB),
    "llm_banking77": (QWEN, "last", 512, BANK),
    "llm_emotion": (QWEN, "last", 512, EMO),
}
VISION = {
    "dino_cifar100": (DINO, 100, False, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    "clip_cifar10": (CLIP, 10, False, [0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]),
    # The authors did not specify their old ResNet-50 recipe. This uses a *different*,
    # fully specified recreation: Microsoft ImageNet-1K ResNet-50, pooled, train + test.
    "cifar10": (RESNET, 10, True, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
}


def write_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as tmp:
        json.dump(value, tmp, indent=2, sort_keys=True)
        tmp.write("\n")
        name = tmp.name
    os.replace(name, path)


def ensure_disk(directory):
    if shutil.disk_usage(directory).free < 10 * 2**30:
        raise RuntimeError("Less than 10 GiB free; refusing new dataset/model downloads or outputs")


def cifar_archive(dataset, assets):
    url, expected = CIFAR_URLS[dataset]
    archive = assets / f"cifar-{dataset}-binary.tar.gz"
    if not archive.exists():
        ensure_disk(assets)
        part = archive.with_suffix(".partial")
        subprocess.run(["curl", "--location", "--fail", "--silent", "--show-error",
                        "--retry", "2", "--connect-timeout", "15", "--max-time", "900",
                        "--continue-at", "-", "--output", str(part), url], check=True)
        with part.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"CIFAR-{dataset} download checksum mismatch")
        part.replace(archive)
    return archive


def read_cifar_binary(dataset, extra, assets):
    archive = cifar_archive(dataset, assets)
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != CIFAR_URLS[dataset][1]:
            raise ValueError(f"Invalid local CIFAR-{dataset} archive checksum")
    if dataset == 10:
        paths = [f"cifar-10-batches-bin/data_batch_{i}.bin" for i in range(1, 6)]
        if extra:
            paths.append("cifar-10-batches-bin/test_batch.bin")
        target_column, label_bytes = 0, 1
    else:
        paths, target_column, label_bytes = ["cifar-100-binary/train.bin"], 1, 2
    xs, ys = [], []
    with tarfile.open(archive, "r:gz") as source:
        for path in paths:
            member = source.getmember(path)
            n = 50_000 if dataset == 100 else 10_000
            if not member.isfile() or member.size != n * (3072 + label_bytes):
                raise ValueError(f"Unexpected binary member: {path}")
            with source.extractfile(member) as f:  # no filesystem extraction
                A = np.frombuffer(f.read(), dtype=np.uint8).reshape(n, 3072 + label_bytes)
            xs.append(np.ascontiguousarray(A[:, label_bytes:].reshape(-1, 3, 32, 32)))
            ys.append(A[:, target_column].astype("int64"))
    return np.concatenate(xs), np.concatenate(ys)


def cifar_inputs(dataset, extra, assets):
    from huggingface_hub import hf_hub_download
    repo, rev, config, label = CIFAR_PARQUET[dataset]
    names = [f"{config}/train-00000-of-00001.parquet"]
    if extra:
        names.append(f"{config}/test-00000-of-00001.parquet")
    try:
        files = [hf_hub_download(repo, name, repo_type="dataset", revision=rev,
                                 cache_dir=assets / "images") for name in names]
        return files, {"dataset": repo, "dataset_revision": rev, "dataset_files": names,
                       "split": "train+test" if extra else "train"}
    except Exception as exc:
        print(f"CIFAR-{dataset} Parquet unavailable ({type(exc).__name__}); trying the official binary archive", flush=True)
        cifar_archive(dataset, assets)
        return None, {"dataset": CIFAR_URLS[dataset][0], "archive_sha256": CIFAR_URLS[dataset][1],
                      "split": "train+test" if extra else "train"}


def read_cifar(dataset, extra, assets):
    from io import BytesIO
    from PIL import Image
    from pyarrow.parquet import ParquetFile
    files, evidence = cifar_inputs(dataset, extra, assets)
    if files is None:
        X, y = read_cifar_binary(dataset, extra, assets)
        return X, y, evidence
    size = 60_000 if extra else 50_000
    X = np.empty((size, 3, 32, 32), dtype=np.uint8)
    y = np.empty(size, dtype=np.int64)
    label = CIFAR_PARQUET[dataset][-1]
    i = 0
    for f in files:
        for batch in ParquetFile(f).iter_batches(batch_size=2048, columns=["img", label]):
            for row in batch.to_pylist():
                with Image.open(BytesIO(row["img"]["bytes"])) as image:
                    X[i] = np.asarray(image.convert("RGB")).transpose(2, 0, 1)
                y[i] = row[label]
                i += 1
    if i != size or (y < 0).any() or (y >= dataset).any():
        raise ValueError(f"Invalid CIFAR-{dataset} rows/classes: {i}")
    return X, y, evidence


def model_snapshot(model, assets):
    from huggingface_hub import snapshot_download
    ensure_disk(assets)
    weights = "pytorch_model.bin" if model == CLIP else "model.safetensors"
    return snapshot_download(model, revision=MODELS[model], cache_dir=assets / "models",
                             allow_patterns=[weights, "config.json", "tokenizer.json", "tokenizer_config.json",
                                             "special_tokens_map.json", "vocab.txt", "vocab.json", "merges.txt"])


def text_assets(source, assets):
    if source is None:
        return []
    from huggingface_hub import hf_hub_download
    repo, ref, files, *_ = source
    return [hf_hub_download(repo_id=repo, repo_type="dataset", filename=name, revision=ref,
                            cache_dir=assets / "text") for name in files]


def read_text(source, assets, project):
    if source is None:
        from sklearn.datasets import fetch_20newsgroups
        options = (project / "data/20newsgroups/raw/20news-bydate_py3.pkz",
                   assets.parent / "downloads/sklearn/20news-bydate_py3.pkz")
        archive = next((path for path in options if path.is_file()), None)
        if archive is None:
            raise FileNotFoundError("Expected the local sklearn-created 20 Newsgroups cache; run prepare_exact.py for news20 or provide the existing cache.")
        d = fetch_20newsgroups(subset="all", remove=("headers", "footers", "quotes"),
                             data_home=archive.parent, download_if_missing=False)
        keep = [i for i, text in enumerate(d.data) if len(text.strip()) >= 20]
        return [d.data[i] for i in keep], d.target[keep]
    import pandas as pd
    frame = pd.concat([pd.read_parquet(p, columns=[source[3], "label"]) for p in text_assets(source, assets)],
                      ignore_index=True)
    limit = source[-1]
    if limit and len(frame) > limit:
        frame = frame.iloc[np.sort(np.random.default_rng(0).permutation(len(frame))[:limit])]
    return frame[source[3]].astype(str).tolist(), frame["label"].to_numpy()


def encode_text(texts, pool, max_len, tokenize, model, dev, batch_size):
    import torch
    tokenize.padding_side = "left" if pool == "last" else "right"
    if tokenize.pad_token is None:
        if tokenize.eos_token is None:
            raise ValueError("Model has no padding or EOS token")
        tokenize.pad_token = tokenize.eos_token
    order = np.argsort([len(t) for t in texts])
    X = np.empty((len(texts), model.config.hidden_size), np.float32)
    with torch.inference_mode():
        for s in range(0, len(texts), batch_size):
            ids = order[s:s + batch_size]
            tokens = tokenize([texts[i] for i in ids], padding=True, truncation=True,
                              max_length=max_len, return_tensors="pt").to(dev)
            H = model(**tokens).last_hidden_state.float()
            weights = tokens.attention_mask.unsqueeze(-1).float()
            E = H[:, -1] if pool == "last" else (H * weights).sum(1) / weights.sum(1).clamp_min(1)
            if pool != "mean_raw":
                E = torch.nn.functional.normalize(E, dim=1)
            X[ids] = E.cpu().numpy()
            if s and s % (batch_size * 100) == 0:
                print(f"  encoded {s}/{len(texts)} texts", flush=True)
    return X


def encode_vision(images, model, model_id, avg, sd, dev, dtype, batch_size):
    import torch
    mu = torch.tensor(avg, device=dev)[None, :, None, None]
    sigma = torch.tensor(sd, device=dev)[None, :, None, None]
    out = []
    with torch.inference_mode():
        for i in range(0, len(images), batch_size):
            px = torch.from_numpy(images[i:i + batch_size]).to(dev).float() / 255
            px = torch.nn.functional.interpolate(px, size=224, mode="bilinear", align_corners=False)
            px = ((px - mu) / sigma).to(dtype=dtype)
            if model_id == CLIP:
                feats = model.get_image_features(pixel_values=px)
                if not isinstance(feats, torch.Tensor):
                    feats = feats.pooler_output  # recent transformers returns an output object
            elif model_id == RESNET:
                feats = model(pixel_values=px).pooler_output.flatten(1)
            else:
                feats = model(pixel_values=px).last_hidden_state[:, 0]
            out.append(feats.float().cpu().numpy())
            if i and i % (batch_size * 100) == 0:
                print(f"  encoded {i}/{len(images)} images", flush=True)
    return np.concatenate(out)


def write_npz(path, X, y):
    X = np.ascontiguousarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    if X.ndim != 2 or len(X) != len(y) or not len(X) or not np.isfinite(X).all():
        raise ValueError("Invalid or nonfinite regenerated features")
    with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, delete=False) as tmp:
        np.savez(tmp, X=X, y=y)
        name = tmp.name
    os.replace(name, path)
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def defer_until_idle(path):
    if path is None:
        return
    while True:
        value = json.loads(path.read_text())
        if value["state"] != "running":
            return
        # Treat lost parent PID as a blocker, rather than silently start when status
        # says running: a child timing process can outlive a crashed coordinator.
        if pid := value.get("pid"):
            try:
                os.kill(pid, 0)
            except ProcessLookupError as exc:
                raise RuntimeError(f"Prior benchmark PID {pid} is gone but recorded as running. Check its workers before retrying.") from exc
        print("Prior benchmark active; pausing local feature generation", flush=True)
        time.sleep(120)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--device", choices=["mps", "cpu", "cuda"], default=None)
    parser.add_argument("--text-batch", type=int, default=16)
    parser.add_argument("--image-batch", type=int, default=64)
    parser.add_argument("--prefetch-only", action="store_true")
    parser.add_argument("--wait-for", type=Path, help="Wait for a previous benchmark's status.json to leave running.")
    parser.add_argument("--max-rows", type=int, default=None, help="Smoke test only; writes to regeneration-smoke, not the full dataset cache.")
    parser.add_argument("names", nargs="*", help="Feature dataset IDs; defaults to all ten.")
    args = parser.parse_args()
    if min(args.text_batch, args.image_batch, args.max_rows or 1) < 1:
        parser.error("Batch and smoke row counts must be positive.")
    if args.max_rows is not None and args.max_rows < 1:
        parser.error("Smoke row count must be positive.")
    if unknown := set(args.names) - (TEXT.keys() | VISION.keys()):
        parser.error(f"Unknown datasets: {', '.join(sorted(unknown))}")
    p = args.project.resolve()
    root = (args.out or p / "data/anchormap_71").resolve()
    out = root / ("regeneration-smoke" if args.max_rows is not None else "regenerated")
    assets = root / "feature_inputs"
    for folder in (assets, out):
        folder.mkdir(parents=True, exist_ok=True)
    p_status = root / ("regeneration_smoke_status.json" if args.max_rows is not None else "regeneration_status.json")
    status = json.loads(p_status.read_text()) if p_status.exists() else {"datasets": {}}
    entries = status["datasets"]
    status["recipe"] = RECIPE
    choices = args.names or list(TEXT) + list(VISION)
    models = defaultdict(list)

    # Prefetch makes no CPU or accelerator embeddings and is safe during the benchmark.
    for name in choices:
        if (out / f"{name}.npz").exists() and entries.get(name, {}).get("state") == "ready":
            continue
        model_id = (TEXT.get(name) or VISION[name])[0]
        models[model_id].append(name)
    snapshots = {}
    for md, names in models.items():
        try:
            snapshots[md] = model_snapshot(md, assets)
        except Exception as exc:
            for name in names:
                entries[name] = {"state": "failed", "reason": f"model assets: {type(exc).__name__}: {str(exc)[:400]}"}
            write_json(p_status, status)
            continue
        for name in names:
            try:
                if name in TEXT:
                    text_assets(TEXT[name][-1], assets)
                else:
                    cifar_inputs(VISION[name][1], VISION[name][2], assets)
                entries[name] = {"state": "prefetched", "model": md, "model_revision": MODELS[md]}
                print(f"{name}: prefetched", flush=True)
            except Exception as exc:
                entries[name] = {"state": "failed", "reason": f"dataset assets: {type(exc).__name__}: {str(exc)[:400]}"}
                print(f"{name}: {entries[name]['reason']}", flush=True)
            write_json(p_status, status)
    if args.prefetch_only:
        return 0 if all(entries.get(n, {}).get("state") in {"ready", "prefetched"} for n in choices) else 1
    defer_until_idle(args.wait_for)

    import torch
    from transformers import AutoModel, AutoTokenizer, CLIPModel
    from importlib.metadata import version

    torch.set_num_threads(2)
    torch.manual_seed(0)
    dev = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.float32 if dev == "cpu" else torch.float16
    for md, names in models.items():
        ready = [n for n in names if entries[n]["state"] == "prefetched"]
        if not ready:
            continue
        snapshot = snapshots[md]
        try:
            if md == CLIP:
                # Official OpenAI pinned checkpoint has no safetensors file. The
                # modern restricted tensor-only torch loader is required, no code.
                if tuple(int(x) for x in torch.__version__.split(".")[:2]) < (2, 6):
                    raise RuntimeError("PyTorch >= 2.6 is required for CLIP's restricted checkpoint loader")
                model = CLIPModel.from_pretrained(snapshot, local_files_only=True, use_safetensors=False,
                                                  weights_only=True, dtype=dtype).to(dev).eval()
            else:
                model = AutoModel.from_pretrained(snapshot, local_files_only=True, use_safetensors=True,
                                                  trust_remote_code=False, dtype=dtype).to(dev).eval()
            tok = (AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
                   if ready[0] in TEXT else None)
        except Exception as exc:
            for name in ready:
                entries[name] = {"state": "failed", "reason": f"loading model: {type(exc).__name__}: {str(exc)[:400]}"}
            write_json(p_status, status)
            print(f"{md}: loading failed: {exc}", flush=True)
            continue
        for name in ready:
            try:
                print(f"{name}: generating with {md} on {dev}", flush=True)
                ensure_disk(root)
                if name in TEXT:
                    _, pool, max_len, source = TEXT[name]
                    data, labels = read_text(source, assets, p)
                    evidence = {"dataset": source[0], "dataset_revision": source[1], "dataset_files": list(source[2])} if source else {
                        "dataset": "scikit-learn 20 Newsgroups cache", "dataset_revision": None}
                    opts = {"pool": pool, "max_tokens": max_len, "batch_size": args.text_batch}
                else:
                    _, ds, extra, avg, sd = VISION[name]
                    data, labels, evidence = read_cifar(ds, extra, assets)
                    opts = {"batch_size": args.image_batch, "resize": 224, "pool": "global average" if md == RESNET else "upstream"}
                labels = labels[:args.max_rows]
                if name in TEXT:
                    X = encode_text(data[:args.max_rows], pool, max_len, tok, model, dev, args.text_batch)
                else:
                    X = encode_vision(data[:args.max_rows], model, md, avg, sd, dev, dtype, args.image_batch)
                d = write_npz(out / f"{name}.npz", X, labels)
                entries[name] = {"state": "ready", "kind": "regenerated_not_author_original",
                                 "shape": list(X.shape), "sha256": d, "model": md, "model_revision": MODELS[md],
                                 "device": dev, "dtype": str(dtype), "torch": torch.__version__,
                                 "transformers": version("transformers"), **evidence, **opts}
                if name == "cifar10":
                    entries[name]["caveat"] = "New ResNet-50 recreation, not the unpublished earlier matrix or preprocessing recipe."
                print(f"{name}: saved {X.shape}", flush=True)
                del data, X, labels
            except Exception as exc:
                entries[name] = {"state": "failed", "reason": f"{type(exc).__name__}: {str(exc)[:450]}",
                                 "model": md, "model_revision": MODELS[md], "device": dev}
                print(f"{name}: generation failed: {exc}", flush=True)
            write_json(p_status, status)
        del model, tok
        if dev == "mps":
            torch.mps.empty_cache()
        elif dev == "cuda":
            torch.cuda.empty_cache()
    return 0 if all(entries.get(n, {}).get("state") == "ready" for n in choices) else 1


if __name__ == "__main__":
    raise SystemExit(main())
