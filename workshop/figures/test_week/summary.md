# Test week 15-21 September 2025: model results

Model only; the observed data of the test week is not available to the group and was not used.
Price and curtailment: the handed-in file `workshop/submission/2025-09-15.csv`.

| | |
|---|---|
| Mean price | 39.3 EUR/MWh (min -2.0, max 95.2) |
| Negative-price hours | 34 |
| Grid-caused curtailment | 457 GWh (peak 11.0 GW) |
| by technology* | Onshore wind 154 GWh, Offshore wind 276 GWh, Solar 60 GWh |
| Load in Germany | 8.54 TWh |
| Net export DE-LU | 754 GWh (max export 23.6 GW, max import 8.4 GW) |
| Largest supply | Onshore wind 3582, Solar 2405, Offshore wind 1040, Biomass 973, Lignite 705 GWh |
| Price set by | abroad or storage 114 h, Solar 14 h, surplus (price at or below 0) 11 h, Onshore wind 8 h, Gas 7 h, Lignite 6 h, Biomass 3 h, Coal 2 h, Offshore wind 2 h, Hydro 1 h |

\* Grid run minus market run per technology, each not below zero; the sum is a bit larger than the
total, which is taken over all technologies together (the scored definition).

## Per day

| day        |   price_mean |   price_min |   price_max |   negative_hours |   curtailment_gwh |   load_gwh |   wind_available_gwh |   solar_available_gwh |   net_export_gwh |
|:-----------|-------------:|------------:|------------:|-----------------:|------------------:|-----------:|---------------------:|----------------------:|-----------------:|
| Mon 15 Sep |         16.6 |          -2 |        29.1 |                8 |              80.1 |     1269.4 |                951.4 |                 350.3 |            244.8 |
| Tue 16 Sep |         15.5 |          -2 |        36.4 |                9 |              98.7 |     1305.2 |               1100.6 |                 280.8 |            260.1 |
| Wed 17 Sep |         52   |          20 |        89   |                0 |              65.4 |     1301.1 |                668   |                 279.9 |             33.9 |
| Thu 18 Sep |         56.2 |          -2 |        89   |                3 |              49.8 |     1302.4 |                637.9 |                 356.3 |             14.8 |
| Fri 19 Sep |         65.3 |          -2 |        95.2 |                4 |              44.8 |     1262.8 |                352.4 |                 478.9 |             -2.1 |
| Sat 20 Sep |         35   |          -2 |        88.7 |                6 |              26.7 |     1060.3 |                439.4 |                 473.9 |            110.8 |
| Sun 21 Sep |         34.8 |          -2 |        85.3 |                4 |              91.5 |     1040.8 |                571.3 |                 269.2 |             91.6 |
