# Land cover mapping in Pune district

Classify seven land cover classes from satellite, nighttime light and terrain features. The [Python baseline](geoai_baseline.py) evaluates a random forest on held-out geographic blocks and writes a classified GeoTIFF.

**Evaluation status** — Spatial metrics are pending. The original notebooks used random splits and have a coordinate indexing issue. Their saved outputs cannot establish performance on unseen areas.

[Architecture and validation](docs/architecture.md) · [Run the baseline](#spatially-aware-python-baseline) · [Earth Engine](#google-earth-engine)

## GeoAI workflow

```mermaid
flowchart TD
 A[Sentinel-2 time series] --> B[Cloud masking and spectral indices]
 C[VIIRS nighttime lights and SRTM terrain] --> D[Geospatial feature stack]
 B --> D
 E[Reference polygons and points] --> F[CRS-aware feature sampling]
 D --> F
 F --> G[Spatial block holdout]
 G --> H[Random forest classification]
 H --> I[Confusion matrix and class accuracy]
 H --> J[Windowed inference and GeoTIFF]
```

## Earth observation inputs

| Source | Features |
| --- | --- |
| Sentinel-2 | B2, B3, B4, B5, B8, B11 |
| Temporal indices | Minimum and maximum NDVI and MNDWI; GEE also computes NDBI |
| VIIRS | Mean nighttime radiance |
| SRTM | Elevation and slope |

The GEE script targets January–September 2024 and uses a nominal 30 m export scale. Resampling does not improve native sensor resolution. The bundled GeoJSON contains 1,559 point/polygon features with seven numeric class IDs (0–6). Historical notebook labels are Waterbodies, Forest, Built-up, Barren Land, Shrubland, Fallow Land and Cropland; confirm these against original reference-label provenance before interpreting maps.

## Spatially aware Python baseline

The new [baseline](geoai_baseline.py) aligns auxiliary rasters to the reference grid, transforms labels to the raster CRS, samples representative points, excludes invalid pixels, separates 5 km spatial blocks in UTM zone 43N, and predicts in 512 × 512 windows. The output preserves the reference grid and reserves 255 for NoData.

Install dependencies in a Python virtual environment:

```bash
pip install -r requirements.txt
```

Inspect the band descriptions with `gdalinfo "Datasets used/fcc.tif"`. Pass the verified one-based positions corresponding to B2 B3 B4 B5 B8 B11, in that order. For example, only if those positions are confirmed:

```bash
python geoai_baseline.py --bands 2 3 4 5 8 11
```

Outputs: `outputs/metrics.json` (overall accuracy, macro F1, kappa, confusion matrix, user/producer accuracy and split metadata) and `outputs/lulc.tif` (LZW-compressed classified raster). The split fails explicitly if either partition lacks a class. Spatial blocks reduce leakage but do not guarantee geographic independence at block boundaries; buffer-based evaluation and external reference data remain future work.

## Reading the split

The default holdout selects 30% of **blocks**, so the fraction of samples can differ. One representative point per geometry determines its block. Adjacent blocks can still share spatial structure. Review class coverage and mapped errors before using the result elsewhere.

## Historical experiments

The eight original notebooks cover tree ensembles, SVM, decision trees and logistic regression. Keep their random holdout results separate from spatial evaluation. Check inverse-affine row and column ordering before reusing any sampling code.

## Google Earth Engine

The [GEE workflow](LULC%20Classification%20Using%20Machine%20Learning%20in%20Google%20Earth%20Engine/GEE.js) builds spectral and temporal features, trains multiple classifiers and exports land cover maps and accuracy measures. It requires the original Code Editor imports (AOI, visualization parameters, training and independent validation collections, including V_ScrubLand). The duplicate inference on an incomplete feature stack has been removed and training/validation sampling scales made consistent.

## Reproducibility and limitations

The new Python baseline and revised GEE script have not yet been executed against the original rasters or Earth Engine assets. Verify band order, imagery provenance, class semantics, masks and reference sample quality before reporting results. Historical notebooks retain local paths and are not the recommended execution entry point. This is classical spatial ML, not a deep-learning or foundation-model implementation.

[Sahil Sharan](https://github.com/sahilsharan12) · [LinkedIn](https://linkedin.com/in/sahil-sharan7101) · [Email](mailto:sahilsharan7101@gmail.com)
