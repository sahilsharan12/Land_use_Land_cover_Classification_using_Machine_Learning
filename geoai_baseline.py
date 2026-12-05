"""Spatially grouped LULC baseline; run from repository root."""
import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from rasterio.windows import Window
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score, cohen_kappa_score

FILES = ["resampled_resampled_MinNDVI.tif", "resampled_resampled_MinMNDWI.tif",
         "resampled_resampled_MaxNDVI.tif", "resampled_resampled_MaxMNDWI.tif",
         "nighttime.tif", "resampled_elevation_trimmed.tif",
         "resampled_resampled_slope_trimmed.tif"]
IDS = list(range(7))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("Datasets used"))
    p.add_argument("--output", type=Path, default=Path("outputs"))
    p.add_argument("--bands", type=int, nargs=6, required=True,
                   help="Verified one-based raster band positions for B2 B3 B4 B5 B8 B11")
    p.add_argument("--block-m", type=float, default=5000)
    a = p.parse_args()
    if a.block_m <= 0 or min(a.bands) < 1 or len(set(a.bands)) != 6:
        p.error("Positive block size and six distinct positive band positions required")
    a.output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        ref = stack.enter_context(rasterio.open(a.data / "fcc.tif"))
        if ref.crs is None or max(a.bands) > ref.count:
            raise ValueError("Reference CRS or requested bands invalid")
        layers = []
        for name in FILES:
            src = stack.enter_context(rasterio.open(a.data / name))
            if src.crs is None:
                raise ValueError(f"Missing CRS: {name}")
            layers.append(stack.enter_context(WarpedVRT(
                src, crs=ref.crs, transform=ref.transform, width=ref.width,
                height=ref.height, resampling=Resampling.bilinear,
                dtype="float32", nodata=np.nan)))
        g = gpd.read_file(a.data / "merged_file.geojson")
        if g.crs is None:
            raise ValueError("Missing reference-label CRS")
        g = g[g.geometry.notna() & ~g.geometry.is_empty].to_crs("EPSG:32643")
        points = g.geometry.representative_point()
        groups = np.array([f"{int(np.floor(x/a.block_m))}:{int(np.floor(y/a.block_m))}"
                           for x, y in zip(points.x, points.y)])
        points = points.to_crs(ref.crs)
        coords = list(zip(points.x, points.y))
        def sample(src, indexes):
            return np.array([np.ma.asarray(v, dtype="float32").filled(np.nan)
                             for v in src.sample(coords, indexes=indexes, masked=True)])
        X = np.concatenate([sample(s, [1]) for s in layers] +
                           [sample(ref, a.bands)], axis=1)
        y = g.CLASS.to_numpy()
        inside = np.array([0 <= r < ref.height and 0 <= c < ref.width
                           for r, c in (ref.index(x, y) for x, y in coords)])
        valid = np.isfinite(X).all(axis=1) & inside & np.isin(y, IDS)
        X, y, groups = X[valid], y[valid].astype(int), groups[valid]
        train, test = next(GroupShuffleSplit(n_splits=1, test_size=.3,
                                             random_state=42).split(X, y, groups))
        if set(y[train]) != set(IDS) or set(y[test]) != set(IDS):
            raise ValueError("Spatial split lacks class coverage; review block size and labels")
        model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
        model.fit(X[train], y[train])
        pred = model.predict(X[test])
        cm = confusion_matrix(y[test], pred, labels=IDS)
        report = dict(class_ids=IDS, overall_accuracy=accuracy_score(y[test], pred),
                      macro_f1=f1_score(y[test], pred, average="macro"),
                      kappa=cohen_kappa_score(y[test], pred),
                      confusion_matrix=cm.tolist(),
                      users_accuracy=(cm.diagonal()/cm.sum(axis=0).clip(min=1)).tolist(),
                      producers_accuracy=(cm.diagonal()/cm.sum(axis=1)).tolist(),
                      train_samples=len(train), test_samples=len(test),
                      block_m=a.block_m, band_positions=a.bands,
                      train_blocks=sorted(set(groups[train])),
                      test_blocks=sorted(set(groups[test])))
        # Undefined precision is represented as null rather than zero.
        report["users_accuracy"] = [v if n else None for v, n in
                                    zip(report["users_accuracy"], cm.sum(axis=0))]
        (a.output / "metrics.json").write_text(json.dumps(report, indent=2))
        profile = dict(driver="GTiff", width=ref.width, height=ref.height,
                       count=1, dtype="uint8", crs=ref.crs, transform=ref.transform,
                       nodata=255, compress="lzw", tiled=True)
        with rasterio.open(a.output / "lulc.tif", "w", **profile) as dst:
            for row in range(0, ref.height, 512):
                for col in range(0, ref.width, 512):
                    w = Window(col, row, min(512, ref.width-col), min(512, ref.height-row))
                    arrays = [s.read(1, window=w, masked=True).astype("float32").filled(np.nan)
                              for s in layers]
                    arrays.extend(ref.read(a.bands, window=w, masked=True)
                                  .astype("float32").filled(np.nan))
                    tile = np.stack(arrays, axis=-1)
                    flat = tile.reshape(-1, tile.shape[-1])
                    ok = np.isfinite(flat).all(axis=1)
                    out = np.full(len(flat), 255, dtype="uint8")
                    if ok.any():
                        out[ok] = model.predict(flat[ok])
                    dst.write(out.reshape(tile.shape[:2]), 1, window=w)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
