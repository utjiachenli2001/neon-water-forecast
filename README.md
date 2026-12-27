# Water temperature forecasts for NEON sites from a lumped heat balance

[![daily forecast](https://github.com/utjiachenli2001/neon-water-forecast/actions/workflows/daily-forecast.yml/badge.svg)](https://github.com/utjiachenli2001/neon-water-forecast/actions/workflows/daily-forecast.yml)

Every day this repository forecasts the daily mean surface water temperature of the next 35 days at the 34 aquatic sites of the
National Ecological Observatory Network (NEON): 24 streams, 7 lakes and 3 rivers. It is written for the aquatics theme of the
[NEON Ecological Forecasting Challenge](https://projects.ecoforecast.org/neon4cast-ci/). The model name there is `heat_balance_relax`.

## Model

A well mixed water volume of depth *h* exchanges heat with the air and with inflowing water:

```math
\rho c h \frac{dT}{dt} = K(t)\,[T_e(t) - T] + k_g\,[T_g(t) - T]
```

*T<sub>e</sub>* is the equilibrium temperature (Edinger et al. 1968): the water temperature at which the net surface heat flux *F* is
zero in the weather of that day. *K* = −d*F*/d*T* at *T<sub>e</sub>* is the heat exchange coefficient.

```math
F(T) = v(1-\alpha)S + \varepsilon\,[vL + (1-v)\,\sigma T_a^4] - \varepsilon\sigma T^4 - f(u)\,[e_s(T) - e_a + \gamma\,(T - T_a)], \qquad f(u) = w\,(4.4 + 1.82\,u)
```

*S* and *L* are the solar and long-wave radiation from above, *T<sub>a</sub>* the air temperature, *e<sub>a</sub>* the vapour pressure and *u* the wind
speed. The wind function *f* in W m⁻² hPa⁻¹ is that of Sweers (1976); γ follows from the air pressure at the elevation of the site;
α = 0.06, ε = 0.97. *T<sub>g</sub>* is the temperature of the inflowing water (groundwater, snowmelt, upstream reach), an annual plus a half-yearly
wave. The weather is constant within a day, so every day has an exact solution. Water does not get colder than 0 °C.

**Constants.** Ten per site: depth *h*, sky view *v*, wind factor *w*, an offset of the air temperature, *k<sub>g</sub>*, and five for *T<sub>g</sub>*.
They are fitted to all daily observations since November 2020, with the model running freely from day to day. The fit is robust
(soft-L1) and regularised towards typical values for lakes, rivers and streams; older observations count less (half-life 4 years).
The values are in [`data/site_constants.csv`](data/site_constants.csv); they are effective values of this simple model, not measurements.

**Uncertainty.** The forecast is an ensemble of 248 members, built from two sources:

1. *Weather.* Each of the 31 members of the NOAA GEFS forecast drives the heat balance.
2. *Model error.* Observation − model = *s*(month) × (fast + slow error), two random processes with time constants of 3 and 120 days.
   Their size *s* and shares are fitted per site to past errors; the size is then raised by 20 %, because errors on new days are larger
   (value from the development dates). A Kalman filter estimates both errors at the last available
   observation. From there they decay and their uncertainty grows. Each weather member gets eight random error paths.

The uncertainty of the constants is not represented separately.

**Fallback.** A site with fewer than 150 daily observations, or without weather data on that day, gets a smoothed climatology: the mean
and spread of all past observations around that day of the year, with seasons without observations (ice) bridged linearly. On 26 December
2026 no site needed it. The run checks all 34 sites and writes the site report even when the first five lack weather.
At least 17 sites must have a heat balance forecast for the run to produce an ensemble file.

## Hindcast

The model was tested on 22 reference dates from 15 November 2025 to 26 October 2026. The score is the continuous ranked probability score
(CRPS in °C, lower is better) on the same days as the official forecasts of the challenge's two baselines; 18,273 daily values at 33 sites.
The intervals come from resampling blocks of two neighbouring dates.

| days ahead | this model | climatology | persistence | gain over climatology (90 % interval) | observations inside the 80 % interval |
|---|---|---|---|---|---|
| 1–3 | 0.56 | 1.12 | 2.59 | +50 % (45 to 55 %) | 80 % |
| 4–7 | 0.70 | 1.11 | 2.67 | +37 % (31 to 43 %) | 77 % |
| 8–14 | 0.82 | 1.10 | 2.83 | +26 % (21 to 30 %) | 79 % |
| 15–21 | 0.94 | 1.09 | 3.10 | +13 % (10 to 17 %) | 78 % |
| 22–28 | 0.97 | 1.09 | 3.24 | +11 % (6 to 16 %) | 78 % |
| 29–34 | 0.97 | 1.11 | 3.57 | +12 % (8 to 18 %) | 79 % |
| all | 0.87 | 1.10 | 3.06 | +21 % (18 to 24 %) | 78 % |

Where it is not better:

- It is worse than climatology at 3 of 33 sites: Teakettle Creek (TECR, −14 %, only 81 values), Black Warrior River (BLWA, −9 %) and Caribou
  Creek (CARI, −1 %). It was not worse on any of the 22 dates; the weakest was 5 January 2026 (+1 %).
- With observations older than 60 days there is no gain over climatology 22–28 days ahead.
- The official climatology is a rough one. Against the smoothed climatology that serves as fallback here (CRPS 1.07), the gain after two weeks
  is 9 to 11 %, and on the eight dates used to develop the model it was only −1 to 5 %.
- Persistence is weak mainly because the newest observation was often weeks or months old. With observations of the last 14 days it reaches 1.14
  on days 1–3 (this model 0.53).
- On 2 of the 24 planned dates (26 September and 11 October 2026) no forecast was possible: from 20 September to 14 October 2026 the
  challenge's storage received no new weather forecasts, and it was up to date again only on 17 October. The daily run would have failed from
  24 September to 16 October.

What the model was allowed to see:

- *Weather forecast:* the newest archived one that had been written before 20:00 UTC of the reference date.
- *Past weather:* up to two days before the reference date, from the present version of the file.
- *Observations:* only up to the last one that had been delivered by that date. Old versions of the target file are not kept, but the archived
  persistence baseline starts from the last observation it saw and its spread shows how old that was, so the state can be recovered.
  The values themselves are those of the present file.
- *Constants:* fitted once with the data available on 15 November 2025 and then left unchanged. The structure of the model was chosen on
  earlier dates (October 2022 to August 2025).

Of 19,961 forecast values, 1,688 were left out for all models. For 1,076 the official score rests on an observation that has since been changed (on 5–18
January 2026 many streams were scored against 1.0 °C); for the others a baseline has no score, for example 35 days ahead.

All single scores are in [`hindcast/results`](hindcast/results). To repeat the hindcast (about 1.2 GB of downloads, 15 minutes):

```
python hindcast/1_inputs.py && python hindcast/2_run.py && python hindcast/3_summary.py
```

## Daily run

[`daily-forecast.yml`](.github/workflows/daily-forecast.yml) runs daily at 14:37 UTC in a public repository. In a private repository only a manual forecast runs. Each run tests the model, generates a forecast and checks its format. The forecast file is kept for 90 days as
an artifact of the run. **It is sent to the challenge only in a public repository with the repository variable `SUBMIT` set to `true`;** without this variable
nothing is sent. A failed step turns the run red.

By hand (Python 3.12):

```
pip install -r requirements.txt
python -m pytest -q
python -m neonwater forecast            # writes out/aquatics-<today>-heat_balance_relax.csv.gz
python -m neonwater check out/aquatics-*.csv.gz
python -m neonwater refit               # fits the constants again with all observations (a few minutes)
```

A second run on the same day with the same inputs writes the same file. The challenge takes the first file of a day.

## Limits

- One mixed volume: no stratification, ice cover, snowmelt pulses or floods. When these matter the forecast can be wrong by several degrees.
- Since the end of June 2026 new observations have reached the challenge only three times (mid-August, mid-November and December); in between
  the newest one was up to 115 days old (median of the sites). The model then runs on the weather alone since the last observation.
- The run depends on the storage of the challenge. A weather forecast up to five days old is still used, after that the run fails.
- The constants describe the site as it was in the fit period. Refit them once or twice a year.

## Data, licences and citation

- Forecast files: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Code: MIT ([LICENSE](LICENSE)).
- Challenge: Thomas, R.Q., et al. 2023. The NEON Ecological Forecasting Challenge. *Frontiers in Ecology and the Environment* 21:112–113.
  <https://doi.org/10.1002/fee.2616>. Data infrastructure: Thomas, R.Q., and C. Boettiger. 2025. Cyberinfrastructure to Support
  Ecological Forecasting Challenges. ESS Open Archive. <https://doi.org/10.22541/essoar.175917344.44115142/v1>. The challenge is run by the
  Ecological Forecasting Initiative Research Coordination Network, supported by the U.S. National Science Foundation (DEB-1926388).
- Water temperature: NEON (National Ecological Observatory Network), Temperature at specific depth in surface water (DP1.20264.001) and
  Temperature (PRT) in surface water (DP1.20053.001), <https://data.neonscience.org>, CC BY 4.0, used through the target file of the
  challenge, partly provisional. This material is based in part upon work supported by the National Ecological Observatory Network
  (NEON), a program sponsored by the U.S. National Science Foundation (NSF) and operated under cooperative agreement by Battelle. Any opinions,
  findings and conclusions or recommendations expressed here do not necessarily reflect the views of the NSF. NEON makes no
  warranties about the data.
- Weather: NOAA Global Ensemble Forecast System (GEFS) v12, processed by the challenge (stages 2 and 3). `data/past_weather.parquet` holds daily
  means derived from it, `data/sites.csv` is an extract of the challenge's site table.
- Edinger, J.E., D.W. Duttweiler, and J.C. Geyer. 1968. The response of water temperatures to meteorological conditions. *Water Resources
  Research* 4:1137–1143. <https://doi.org/10.1029/WR004i005p01137>
- Sweers, H.E. 1976. A nomogram to estimate the heat-exchange coefficient at the air-water interface as a function of wind speed and
  temperature. *Journal of Hydrology* 30:375–401. <https://doi.org/10.1016/0022-1694(76)90120-7>

The code, the tests and this text were written with the help of an AI assistant (Claude, Anthropic).

Last check by the author: YYYY-MM-DD
