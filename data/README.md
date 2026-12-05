# Data

Provided by the Hydro-Informatics Institute (HII) for the Super AI Engineer Season 5 hackathon
"GSMaP Precipitation Bias Correction". Not redistributable, so nothing is included here.

## Expected layout

```
data/
  Train/
    GSMap_now_station_2015-2020.csv
    HII_station_2015-2020.csv
    Temperature_2015-2020.csv
    Pressure_2015-2020.csv
    Humidity_2015-2020.csv
  Test/
    GSMap_now_station_2021-2024.csv
    Temperature_2021-2024.csv
    Pressure_2021-2024.csv
    Humidity_2021-2024.csv
  Coor_HII_495sta.csv
  Coor_HII_495Sta_Elevation.csv
  sample_submission.csv
```

Gauge values for the test period were not part of the competition inputs. If you have a file
with the same layout as `HII_station_*.csv` for 2021-2024, set `data.test_obs` in the config
and `scripts/evaluate.py` will score against it.

## Variable files (wide, one row per hour)

All ten `Train/` and `Test/` files share this layout. Training files cover 2015-2020
(52,608 hours); test files cover 2021-2024 (35,064 hours).

| column | type | meaning |
|---|---|---|
| `Year` | int | year |
| `Month` | int | month, 1-12 |
| `Day` | int | day of month |
| `Hour` | int | hour of day, 0-23 |
| one column per station code (495 columns) | float | the file's variable at that station and hour |

Variable per file:

| file stem | variable |
|---|---|
| `GSMap_now_station` | GSMaP_NOW satellite rainfall estimate at the station location |
| `HII_station` | rain-gauge rainfall at the station (the target; training period only) |
| `Temperature` | air temperature |
| `Pressure` | air pressure |
| `Humidity` | relative humidity |

Units are not stated in the files or my notebooks.

## Station files

`Coor_HII_495sta.csv`, one row per station:

| column | type | meaning |
|---|---|---|
| `Station` | str | station code, matches the variable-file column names |
| `long` | float | longitude, degrees |
| `lat` | float | latitude, degrees |

`Coor_HII_495Sta_Elevation.csv` has the same columns plus `elevation` (float). The models
in this repo do not use it.

## `sample_submission.csv`

| column | type | meaning |
|---|---|---|
| `index` | str | `"<Year>-<Month>-<Day>-<Hour>"` without zero padding |
| `Year`, `Month`, `Day`, `Hour` | int | as above, 35,064 rows for 2021-2024 |
| one column per station code | float | predicted gauge rainfall |

`scripts/evaluate.py` writes `outputs/<model>/submission.csv` in this layout.
