"""Tree check and output location for the FLUX and DINO extraction scripts, for both registries.

    python -m eval.official_tree verify <dataset> <tree root>
    python -m eval.official_tree out <dataset> <default output dir>
    python -m eval.official_tree kind <dataset>        # prints "cxr" or "geobench"; unknown -> exit 1

`verify` checks an exported probe tree against its manifest before any feature is extracted:
GEO-Bench tasks (eval.features.OFFICIAL) through export_geobench (the line the scripts ran
before), chest X-ray datasets (OFFICIAL_CXR) through export_cxr's own manifest check, with its
count-only messages for the restricted keys.

`out` prints the directory a script writes features or results to. A GEO-Bench task keeps the
script's default unchanged. A chest X-ray dataset writes under the mode-700 CXR store instead
(<store>/feats/<default without a leading models/>, or <store>/results/... for a results/ default): CheXpert and VinDr-CXR features are
derived from patient data under data-use agreements and stay with the images (design 6.4,
the MedSigLIP extractor does the same); ChestX-ray14 goes there too so the rows share one root.
A chest X-ray output outside the store, or a store that is not mode 700, is refused, so a
SAVE_ROOT / OUT override cannot move restricted features elsewhere.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import sys

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval import features as F  # noqa: E402


def cxr_store() -> str:
    """The CXR store: the parent of the trees directory that data/cxr links to (CXR_STORE overrides,
    for tests)."""
    env = os.environ.get("CXR_STORE")
    if env:
        return os.path.realpath(env)
    return os.path.dirname(os.path.realpath(os.path.join(F.REPO_ROOT, "data", "cxr")))


def is_cxr(dataset: str) -> bool:
    F.official_spec(dataset)  # unknown dataset -> SystemExit
    return dataset in F.OFFICIAL_CXR


def verify(dataset: str, root: str) -> None:
    if not is_cxr(dataset):
        from eval import export_geobench

        export_geobench.main(["--task", dataset.replace("_", "-"), "--out", root])
        return
    from eval import export_cxr as X

    # The full check decodes every image (about an hour for ChestX-ray14's 43,596 on one core) while the
    # GPU of the job that calls it idles (ISAAC warns at 60 min, cancels at 120). After a full PASS, a
    # marker records the manifest file's sha256 and a sha256 over every tree file's (path, size, mtime_ns);
    # a later check with both unchanged passes on metadata alone (one stat per file). Any changed, added or
    # removed file, or a changed manifest, runs the full decode again. Only hashes are stored (no names).
    marker = os.path.join(root, ".verified.json")
    want = {"manifest_sha256": _file_sha256(F.cxr_manifest_path(dataset)), "tree": _tree_fingerprint(root)}
    if os.path.exists(marker):
        with open(marker) as f:
            if json.load(f) == want:
                print(f"{dataset}: tree unchanged since its last full check (marker {marker}): PASS")
                return
    restricted = dataset in X.RESTRICTED
    manifest = X._tree_manifest(dataset, root, F.official_classes(dataset), restricted)
    X.check_cxr_manifest(dataset, manifest, write=False)
    tmp = f"{marker}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(want, f)
    os.replace(tmp, marker)


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def _tree_fingerprint(root: str) -> str:
    """sha256 over (relative path, size, mtime_ns) of every file under the tree's split dirs and its
    export_table.csv, in sorted order (the marker itself excluded)."""
    rows = []
    for dirpath, _, files in os.walk(root):
        for name in files:
            if name.startswith(".verified.json"):
                continue
            full = os.path.join(dirpath, name)
            st = os.stat(full)
            rows.append(f"{os.path.relpath(full, root)}\t{st.st_size}\t{st.st_mtime_ns}")
    return hashlib.sha256("\n".join(sorted(rows)).encode()).hexdigest()


def _check_store(store: str) -> None:
    mode = stat.S_IMODE(os.stat(store).st_mode)
    if mode != 0o700:
        raise SystemExit(f"{store}: mode {mode:o}, expected 700 -- refusing to write chest X-ray features")


def require_store(dataset: str, path: str) -> None:
    """The extractors' own guard (eval.extract_dino, tasks/extraction.py), so it holds however they
    are called, not only from the job scripts: a chest X-ray output must lie inside the mode-700 store.
    Any other dataset -- GEO-Bench, and the CV_IDENTITY / non-registry ones (resisc45, eurosat, spair)
    that tasks/extraction.py also serves -- passes untouched (membership test, not official_spec)."""
    if dataset not in F.OFFICIAL_CXR:
        return
    store = cxr_store()
    _check_store(store)
    real = os.path.realpath(path)
    if os.path.commonpath([real, store]) != store:
        raise SystemExit(
            f"{dataset}: output {path} is outside the CXR store {store} -- refusing (pass an output dir "
            f"from `python -m eval.official_tree out {dataset} <default>`)"
        )


def out_dir(dataset: str, default: str) -> str:
    if not is_cxr(dataset):
        return default
    store = cxr_store()
    _check_store(store)
    if os.path.isabs(default):  # an explicit override: allowed only inside the store
        path = default
    elif default.startswith("results/"):  # probe / matrix results: <store>/results/...
        path = os.path.join(store, default)
    else:  # feature caches: <store>/feats/<default without models/>
        path = os.path.join(
            store, "feats", default[len("models/") :] if default.startswith("models/") else default
        )
    real = os.path.realpath(path)
    if os.path.commonpath([real, store]) != store:
        raise SystemExit(f"{dataset}: output {path} is outside the CXR store {store} -- refusing")
    return path


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify")
    v.add_argument("dataset")
    v.add_argument("root")
    o = sub.add_parser("out")
    o.add_argument("dataset")
    o.add_argument("default")
    k = sub.add_parser("kind")
    k.add_argument("dataset")
    a = p.parse_args(argv)
    if a.cmd == "verify":
        verify(a.dataset, a.root)
    elif a.cmd == "kind":
        print("cxr" if is_cxr(a.dataset) else "geobench")
    else:
        print(out_dir(a.dataset, a.default))
    return 0


if __name__ == "__main__":
    sys.exit(main())
