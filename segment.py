"""Reproducible segmentation of synthetic customers or a two-column CSV."""
import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def sample():
    rng = np.random.default_rng(42)
    return np.vstack([rng.normal(center, [7, 8], (90, 2))
                      for center in [(28, 72), (65, 43), (95, 82), (102, 19)]]).clip(0, [200, 100])


def analyze(data):
    if data.ndim != 2 or data.shape[1] != 2 or not 10 <= len(data) <= 10000:
        raise ValueError("Expected 10 to 10,000 rows with income and spending score.")
    if not np.isfinite(data).all() or data[:, 0].max() > 1e9 or data.min() < 0 or data[:, 1].max() > 100:
        raise ValueError("Use income between 0 and 1 billion and scores between 0 and 100.")
    scaler = StandardScaler()
    x = scaler.fit_transform(data)
    limit = min(8, len(np.unique(x, axis=0)) - 1)
    if limit < 2:
        raise ValueError("Provide at least three distinct customer profiles.")
    # Use one reproducible evaluation subset for every candidate k.
    sample_ids = np.random.RandomState(42).permutation(len(x))[:2000]
    trials = []
    with threadpool_limits(limits=1):
        for k in range(2, limit + 1):
            model = KMeans(n_clusters=k, n_init=20, random_state=42).fit(x)
            if len(x) <= 2000:
                score = silhouette_score(x, model.labels_)
            else:
                labels = model.labels_[sample_ids]
                if len(np.unique(labels)) != k:
                    # Rare clusters need representation in the evaluation subset.
                    keep = np.unique(model.labels_, return_index=True)[1]
                    extra = sample_ids[~np.isin(sample_ids, keep)][:2000-k]
                    ids = np.concatenate([keep, extra])
                else:
                    ids = sample_ids
                score = silhouette_score(x[ids], model.labels_[ids])
            trials.append((k, model.inertia_, score, model))
    best = max(trials, key=lambda row: row[2])[3]
    return best.labels_, scaler.inverse_transform(best.cluster_centers_), np.array([t[:3] for t in trials])


def load_csv(path):
    if not path.is_file() or path.stat().st_size > 2_000_000:
        raise ValueError("Expected a regular CSV up to 2 MB.")
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source, strict=True)
        if next(reader, None) != ["income", "score"]:
            raise ValueError("Expected the header income,score.")
        for row in reader:
            if len(row) != 2 or len(rows) >= 10000:
                raise ValueError("Expected two fields and at most 10,000 rows.")
            try:
                rows.append([float(v) for v in row])
            except ValueError:
                raise ValueError(f"Invalid number on line {reader.line_num}.") from None
    return np.asarray(rows)


def stability(data, labels):
    rng = np.random.default_rng(73)
    scores = []
    k = len(np.unique(labels))
    with threadpool_limits(limits=1):
        for seed in range(5):
            subset = data[rng.choice(len(data), int(.8 * len(data)), replace=False)]
            if len(np.unique(subset, axis=0)) < k:
                return None
            scaler = StandardScaler().fit(subset)
            model = KMeans(n_clusters=k, n_init=10, random_state=seed)
            model.fit(scaler.transform(subset))
            scores.append(adjusted_rand_score(labels, model.predict(scaler.transform(data))))
    return float(np.mean(scores))


def report(data, folder):
    labels, centers, metrics = analyze(data)
    folder.mkdir(exist_ok=True, parents=True)
    if any((folder / name).exists() or (folder / name).is_symlink()
           for name in ("metrics.csv", "labels.csv", "profiles.csv", "segments.svg")):
        raise FileExistsError("Choose a fresh output directory with --out.")
    agreement = stability(data, labels)
    profiles = np.column_stack((np.arange(len(centers)), np.bincount(labels), centers))
    np.savetxt(folder / "profiles.csv", profiles, delimiter=",", fmt=["%d", "%d", "%.4f", "%.4f"],
               header="cluster,count,mean_income,mean_score", comments="")
    print("Mean adjusted Rand index", "unavailable" if agreement is None else f"{agreement:.3f}")
    np.savetxt(folder / "metrics.csv", metrics, delimiter=",", header="k,inertia,silhouette", comments="")
    np.savetxt(folder / "labels.csv", labels, fmt="%d", header="cluster", comments="")
    palette = ['#21655b','#bc4626','#795199','#2169ab','#6c752a','#a02558','#5d4d35','#247882']
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 500" font-family="sans-serif" fill="#173833">',
           '<rect width="960" height="500" fill="#faf9f5"/>',
           f'<text x="40" y="50" font-size="28">Customer segments / k = {len(centers)}</text>',
           '<text x="40" y="80">Horizontal income (thousands)     Vertical spending score</text>']
    scale = 480 / max(data[:, 0].max(), 1)
    def project(x, y):
        return 45 + scale*x, 445 - 325*y/100
    for point, label in zip(data, labels):
        x, y = project(*point)
        svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" opacity=".68" fill="{palette[label]}"/>')
    for point in centers:
        x, y = project(*point)
        svg.append(f'<path d="M{x-7} {y-7}l14 14m-14 0l14 -14" stroke="black" stroke-width="4"/>')
    for j, title in enumerate(["Inertia", "Silhouette"]):
        top = 60 + j*210
        vals = metrics[:, j+1]
        svg.append(f'<text x="585" y="{top}" font-size="21">{title}</text>')
        line = []
        for k, val in zip(metrics[:,0], vals):
            x = 600 + (k-2)*49
            y = top+138-95*(val-vals.min())/max(float(np.ptp(vals)),1e-8)
            line.append(f'{x},{y}')
            svg.append(f'<circle cx="{x}" cy="{y}" r="5" fill="#be471c"/>')
            svg.append(f'<text x="{x}" y="{top+167}" text-anchor="middle">k{int(k)}</text>')
            svg.append(f'<text x="{x}" y="{y-12}" text-anchor="middle" font-size="11">{val:.2f}</text>')
        svg.append(f'<polyline points="{" ".join(line)}" stroke="#21655b" stroke-width="2" fill="none"/>')
    svg.append('</svg>')
    (folder / 'segments.svg').write_text(''.join(svg), encoding='utf-8')
    print(f"{len(data)} customers, k={len(centers)}, silhouette={metrics[:,2].max():.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Header followed by income,score rows")
    parser.add_argument("--out", type=Path, default=Path("output"))
    args = parser.parse_args()
    try:
        report(load_csv(args.csv) if args.csv else sample(), args.out)
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))
