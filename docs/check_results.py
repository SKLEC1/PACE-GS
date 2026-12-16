"""Recompute the PACE-GS paper tables from the public seed-0 measurements."""
import csv
from decimal import Decimal, ROUND_DOWN
from pathlib import Path
from statistics import mean

DOCS = Path(__file__).resolve().parent
METHODS = ("SAD-GS", "3DGS", "AmbiSuR", "LiteGS", "PPISP", "3DGS-MCMC", "GS-W", "FastGS", "PACE-GS")
SCENES = {
    "ETH3D": ("office", "courtyard"),
    "PPISP-auto": ("Huerstholz", "Struktur28", "Toro", "Valiant"),
    "Mip-NeRF 360": ("bicycle", "bonsai", "counter", "flowers", "garden", "kitchen", "room", "stump", "treehill"),
}
QUALITY = ("psnr_db", "ssim", "lpips")


def read_data():
    groups = {scene: dataset for dataset, scenes in SCENES.items() for scene in scenes}
    data = {}
    with (DOCS / "per-scene.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            method, scene = key = row["method"], row["scene"]
            pace = method == "PACE-GS"
            expected = (groups[scene], "0", "SPZ + ISP" if pace else "Native",
                        str(method == "GS-W").lower(), pace)
            actual = (row["dataset"], row["seed"], row["output"], row["size_lower_bound"],
                      bool(row["encode_s"]))
            if method not in METHODS or key in data or expected != actual:
                raise ValueError(f"Unexpected or duplicate record: {key}, {actual}")
            values = {k: Decimal(row[k] or "0") for k in (*QUALITY, "size_mb", "fit_s", "encode_s", "total_s")}
            if any(not v.is_finite() or v <= 0 for k, v in values.items() if pace or k != "encode_s"):
                raise ValueError(f"Invalid measurement: {key}")
            if abs(values["fit_s"] + values["encode_s"] - values["total_s"]) > Decimal("1e-9"):
                raise ValueError(f"Inconsistent total time: {key}")
            data[key] = values
    missing = {(m, s) for m in METHODS for s in groups} - data.keys()
    if missing:
        raise ValueError(f"Missing records: {sorted(missing)}")
    return data


def tables(path):
    """Index rendered table cells by section heading and method."""
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("### "):
            heading = line[4:]
        if not line.startswith("| "):
            continue
        cells = [c.strip().replace("**", "") for c in line.strip("|").split("|")]
        method = cells[0].split(" [")[0]
        if method in METHODS:
            key = (heading, method)
            if key in result:
                raise ValueError(f"Duplicate row: {key}")
            result[key] = cells[1:]
    return result


def size(method, value):
    if method == "GS-W":
        return "≥" + str(value.quantize(Decimal("0.01"), rounding=ROUND_DOWN))
    return f"{value:.2f}"


def quality(row):
    return [f"{row[k]:.2f}" if k == "psnr_db" else f"{row[k]:.4f}" for k in QUALITY]


def main():
    data = read_data()
    summary = tables(DOCS.parent / "README.md")
    details = tables(DOCS / "results.md")
    scenes = [s for group in SCENES.values() for s in group]

    def averages(method, subset):
        return {k: mean(data[method, s][k] for s in subset)
                for k in (*QUALITY, "size_mb", "total_s", "encode_s")}

    def check(table, key, expected):
        printed = table.pop(key, None)
        if printed != expected:
            raise ValueError(f"{key}: CSV gives {expected}, Markdown has {printed}")

    reference = averages("PACE-GS", scenes)["size_mb"]
    for method in METHODS:
        avg = averages(method, scenes)
        total = f"{avg['total_s']:.2f}"
        if method == "PACE-GS":
            total += f"<br><sub>(enc. {avg['encode_s']:.2f} s)</sub>"
        ratio = size(method, avg["size_mb"] / reference) + "×"
        check(summary, ("Complete systems (Table 1)", method),
              [size(method, avg["size_mb"]), ratio, total, *quality(avg)])
        for dataset, subset in SCENES.items():
            check(details, (f"{dataset} ({len(subset)} scenes)", method),
                  quality(averages(method, subset)))
        for scene in scenes:
            row = data[method, scene]
            encode = f"{row['encode_s']:.2f}" if row["encode_s"] else "—"
            check(details, (scene, method),
                  [size(method, row["size_mb"]), f"{row['fit_s']:.2f}", encode,
                   f"{row['total_s']:.2f}", *quality(row)])
    if summary or details:
        raise ValueError(f"Unexpected rows: {list(summary)} {list(details)}")
    print(f"Verified {len(data)} scene rows, Table 1 and all three datasets in Table A.1.")


if __name__ == "__main__":
    main()
