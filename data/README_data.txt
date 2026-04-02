This project uses the Wine dataset provided by scikit-learn.

For reproducibility and repository completeness, the dataset is also stored in this repository at:
- data/raw/wine.csv

The CSV file contains the 13 numeric feature columns from the original dataset and one target column named "target".

Class label mapping:
- 0 -> class_0
- 1 -> class_1
- 2 -> class_2

If needed, the same dataset can be regenerated programmatically via:
- sklearn.datasets.load_wine

The project code first attempts to read data/raw/wine.csv and falls back to sklearn.datasets.load_wine if the CSV is missing.
