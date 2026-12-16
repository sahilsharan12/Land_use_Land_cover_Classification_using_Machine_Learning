# Dissertation: LULC Mapping Using Various Machine Learning Algorithms

**Author:** Sahil Sharan  
**Programme:** MSc Geoinformatics, Bharati Vidyapeeth (Deemed to be University), Institute of Environment Education and Research, Pune, 2023–2025.  
**Supervisor:** Dr. Lakshmi Kantakumar N.  
**Source:** Author-supplied dissertation (2024–2025), printed pages 12–13, 20–28, 30–53 and Annexure 12.1–12.8. PDF page numbering is nine pages ahead of printed chapter numbering.

## Study area

![Study area in Pune district, Maharashtra](assets/study-area.jpg)

*Figure 2, printed p. 28. Original thesis map; original map context retained.*

## Methods

- Seven classes: Waterbodies, Forest, Urban/Built-up, Barren Land, Shrubland, Fallow Land and Cropland.
- Multisource Earth observation features: Sentinel-2 B2/B3/B4/B5/B8/B11, temporal NDVI and MNDWI, VIIRS nighttime radiance, SRTM slope and elevation; the GEE feature list also uses NDBI.
- The thesis uses Google Earth Engine (JavaScript) for imagery, feature engineering and several classifiers, and Python/Rasterio/scikit-learn and boosting libraries for the local model experiments.
- The Python methodology describes a 70/30 random train/test split. It reports overall accuracy, confusion matrices, user accuracy (UA, precision), producer accuracy (PA, recall) and class-level scores.
- The original GEE annexure merges some training collections into validation and uses different sampling scales (30 m training, 20 m validation). Its historical validation must not be described as independent.

## Historical overall accuracy

| Model | Reported overall accuracy |
| --- | ---: |
| CatBoost | 96.20% |
| XGBoost | 96.02% |
| Random Forest | 95.58% |
| Gradient Tree Boost | 95.58% |
| LightGBM | 95.14% |
| Decision Tree | 93.81% |
| SVM | 91.28% |
| SMILE KNN | 90.74% |
| SMILE CART | 89.82% |
| Logistic Regression | 69.75% |

**Source:** Table 4, printed p. 45. Table values are used consistently despite small discrepancies elsewhere (e.g., CatBoost 96.24% in the Figure 13 discussion, XGBoost 96.03% and SMILE CART 89.92% in Section 9.6). No result has been recalculated or independently reproduced in this documentation change.

## Class-level accuracy

Each cell reports **UA / PA** as percentages, transcribed from Table 4 (values in the thesis are fractions, including rounded zeros/ones where applicable). Class order follows the thesis.

| Model | Waterbodies | Forest | Built-up | Barren | Shrubland | Fallow | Cropland |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SMILE CART | 99/99 | 99/96 | 63/71 | 92/78 | 84/99 | 83/86 | 92/95 |
| Decision Tree | 100/100 | 93/95 | 96/96 | 94/87 | 91/100 | 88/92 | 96/93 |
| SVM | 100/99 | 97/97 | 93/71 | 93/88 | 80/97 | 94/59 | 83/96 |
| Random Forest | 100/100 | 98/100 | 97/98 | 97/89 | 98/100 | 89/92 | 93/94 |
| LightGBM | 95/95 | 98/98 | 97/97 | 90/90 | 99/99 | 90/90 | 92/95 |
| CatBoost | 100/97 | 98/100 | 96/98 | 97/93 | 98/100 | 94/94 | 94/94 |
| Gradient Tree Boost | 100/97 | 100/95 | 96/98 | 96/93 | 98/100 | 92/92 | 92/94 |
| XGBoost | 100/100 | 100/100 | 98/98 | 96/92 | 98/100 | 93/90 | 91/97 |
| SMILE KNN | 100/99 | 98/96 | 75/63 | 91/84 | 79/97 | 88/70 | 88/95 |
| Logistic Regression | 87/84 | 36/32 | 78/90 | 72/51 | 61/67 | 68/61 | 66/77 |

The reported boosted-tree methods achieved the highest overall accuracy in Table 4, but the historical evaluations are not evidence of performance on unseen geographic regions. The notebook inverse-affine indexing issue also limits confidence in their saved outputs.

![Original CatBoost and XGBoost classified maps](assets/catboost-xgboost-maps.jpg)

*Figure 13, printed p. 40. Historical maps, not outputs from the revised baseline.*

## Follow-up reproducibility

The [current Python baseline](../geoai_baseline.py) uses verified six spectral-band positions, seven aligned auxiliary rasters, representative point sampling, CRS transformation, a 5 km geographic block split, 200 Random Forest trees, held-out class metrics and 512 × 512 window inference. It is an implementation follow-up, not the experiment that produced Table 4. Results remain pending verified input provenance and execution.

The thesis dataset chapter describes the 2024 calendar year, while Annexure 12.2 and current GEE implementation use the shorter January–September period for radiance, with the current satellite imagery filter also using this shorter period. The Python feature stack (13) differs from the GEE classifier's training list (16). These distinctions must be preserved in any reproducibility claim.
