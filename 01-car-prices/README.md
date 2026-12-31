# Car price prediction

Estimate price from make and model, mileage and year with one-hot encoding and linear regression. Inspect MAE and RMSE in dollars and compare predictions with held-out prices.

[Open notebook](project.ipynb) · [Setup](../README.md)

## Local inputs

Place these files in this project’s `data/` folder.

- `carvana.csv`

Required columns are Name, Year, Miles and Price. The last cell writes a local pipeline file.

## Results

The test MAE was $1,365.60 and RMSE was $2,518.32. The higher RMSE suggests some large misses. R² was 0.852.
