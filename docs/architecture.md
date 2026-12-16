# Spatial features, validation and inference

For the original dissertation's ten-model results, see [historical methodology and evaluation](thesis-results.md). This document describes the newer 5 km spatial validation baseline, not the experiment underlying those thesis-reported scores.

The Earth Engine script and [Python baseline](../geoai_baseline.py) are separate entry points. The Python run consumes files already on disk. Confirm imagery dates, label provenance and the band map before connecting an export to this workflow.

```mermaid
flowchart TD
    Ref[Reference raster and six selected bands] --> X[Feature stack]
    Aux[Indices, lights and terrain] --> Align[Bilinear WarpedVRT]
    Align --> X
    Geo[GeoJSON geometries] --> UTM[Representative points in EPSG 32643]
    UTM --> Groups[5 km block IDs]
    UTM --> Sample[Sample in reference CRS]
    X --> Sample
    Groups --> Split[GroupShuffleSplit]
    Sample --> Split
    Split --> Train[200 tree random forest]
    Train --> Eval[Held out confusion matrix]
    Train --> Map[Windowed prediction]
    X --> Map
```

## Baseline run

```mermaid
sequenceDiagram
    participant B as Baseline
    participant R as Rasterio
    participant S as Scikit learn
    participant D as Output directory
    B->>R: Open fcc.tif and align auxiliary grids
    R-->>B: Samples at transformed coordinates
    B->>S: Valid features, labels and block IDs
    S-->>B: Train and test indices
    alt All classes in both partitions
        B->>S: Fit on training blocks and predict test samples
        B->>D: Write metrics.json
        loop Each 512 by 512 window or edge
            B->>S: Predict finite feature rows
            B->>D: Write classified tile to lulc.tif
        end
    else Class missing
        B->>B: Stop for label and block review
    end
```

## Interpretation and checks

- Missing CRS metadata or invalid band positions stop processing. The reference transform determines output resolution. Earth Engine uses a nominal 30 m scale. Bilinear resampling aligns continuous layers without adding spatial detail.
- Nonfinite samples, points outside the reference grid and labels outside 0–6 are excluded. Representative points reduce polygon sampling cost but can miss within-polygon variation.
- The split and forest use seed 42. A single grouped holdout reduces within-block leakage. There is no buffer between nearby blocks.
- Read confusion rows as reference classes and columns as predictions. Inspect producer accuracy for omissions and user accuracy for commission errors alongside overall accuracy, macro F1 and kappa. Preserve NoData 255 when styling the output.
