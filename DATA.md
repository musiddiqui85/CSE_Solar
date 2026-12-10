# Data

The measured data come from six public datasets. They are not redistributed here; download each one from its source
and keep to its licence.

| Dataset | Plants | Source |
|---|---|---|
| Desert Knowledge Australia Solar Centre (DKASC), Alice Springs | 5 | https://dkasolarcentre.com.au |
| PV Data Acquisition (PVDAQ), US National Renewable Energy Laboratory, systems 1433 and 2107 | 2 | https://data.openei.org/search?q=PVDAQ |
| PV Output Dataset (PVOD) v1.0, Hebei, China | 10 | Science Data Bank, https://doi.org/10.11922/sciencedb.01094 (CC BY 4.0) |
| SOLETE, Risø, Denmark | 1 | DTU Data, https://doi.org/10.11583/DTU.17040767 |
| State Grid Renewable Energy Generation Forecasting Competition, China | 8 | Figshare, https://doi.org/10.6084/m9.figshare.17304221.v4 |
| Yulin, China (`PV_Yulin` in `pm-pv-pathway`) | 5 | https://github.com/koukou90/pm-pv-pathway (third-party repository, no licence stated) |

Weather for the weather-model-input experiments (ERA5 reanalysis and archived ECMWF IFS forecasts) and for the synthetic
plants is downloaded from Open-Meteo (https://open-meteo.com) by `novel/study9_download.py` and
`novel/syn_download.py`.

## Folder layout expected by `code/harmonize32.py`

Put the downloaded files under `raw/` in the repository root (or set `PV_DATA` to another folder):

```
raw/1_power_AND_onsite_weather/
    AU_DKASC_AliceSprings/
    CN_PVOD_10_stations_Hebei/            (station files and metadata.csv)
    CN_StateGrid_8_stations/*.xlsx
    CN_Yulin_5_farms_2021/Site*.xlsx
    DK_SOLETE_Riso/SOLETE_Pombo_1min_with_timestamps.csv.zip
    US_PVDAQ_1433_hourly_2011-2018/
    US_PVDAQ_2107_2024-2025_with_weather/
```

File names follow our local copies of each source; adjust the loaders in `harmonize32.py` if your download differs.
`IN_Kaggle_Plant1_Plant2` and the external METU NCC file (`PV_EXT`) are optional external test plants and are not used
in the paper.

## What the pipeline does to the data

`harmonize32.py` keeps hourly means, daytime only (solar elevation above 5°), removes impossible irradiance and outage
hours, and sets each plant's capacity proxy to the 99.9th percentile of its daytime power; the target is power divided by
this proxy. `prep.py` builds the model-ready arrays in `novel/data/` (25 features, physics inputs, targets and
plant metadata). The plant lists and the development/confirmation split are in `novel/data/_index.json` and
`novel/data/_split.json`, which are included.

Two timing issues are described in the paper's errata (evidence in `novel/errata.py` and `novel/results/errata/`):
- the Yulin files carry 2021 time stamps, but their irradiance matches ERA5 731 days earlier, so downloaded weather is
  matched to 2019 dates;
- our SOLETE input file was labelled UTC+1, so its solar geometry was 1 h off; `novel/solete_fix.py` rebuilds SOLETE
  with corrected time stamps for the sensitivity check (`novel/results/solete_fix*`).
