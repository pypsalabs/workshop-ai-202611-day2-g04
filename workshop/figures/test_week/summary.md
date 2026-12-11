# Test week 15-21 September 2025: model results

Model only; the observed data of the test week is not available to the group and was not used.
Price and curtailment: the handed-in file `workshop/submission/2025-09-15.csv`.

| | |
|---|---|
| Mean price | 38.3 EUR/MWh (min -2.0, max 95.2) |
| Negative-price hours | 34 |
| Grid-caused curtailment | 457 GWh (peak 10.2 GW) |
| by technology* | Onshore wind 155 GWh, Offshore wind 273 GWh, Solar 60 GWh |
| Load in Germany | 8.54 TWh |
| Net export DE-LU | 743 GWh (max export 23.6 GW, max import 8.4 GW) |
| Largest supply | Onshore wind 3582, Solar 2405, Offshore wind 1039, Biomass 972, Lignite 707 GWh |
| Price set by | abroad or storage 109 h, Solar 14 h, Onshore wind 11 h, Gas 11 h, surplus (price at or below 0) 7 h, Lignite 5 h, Coal 4 h, Offshore wind 4 h, Biomass 3 h |

\* Grid run minus market run per technology, each not below zero; the sum is a bit larger than the
total, which is taken over all technologies together (the scored definition).

## Per day

| day        |   price_mean |   price_min |   price_max |   negative_hours |   curtailment_gwh |   load_gwh |   wind_available_gwh |   solar_available_gwh |   net_export_gwh |
|:-----------|-------------:|------------:|------------:|-----------------:|------------------:|-----------:|---------------------:|----------------------:|-----------------:|
| Mon 15 Sep |         16.5 |          -2 |        28.3 |                8 |              83.4 |     1269.4 |                951.4 |                 350.3 |            247.9 |
| Tue 16 Sep |         14.7 |          -2 |        28.1 |                9 |             101.3 |     1305.2 |               1100.6 |                 280.8 |            292.8 |
| Wed 17 Sep |         52.5 |          20 |        89.7 |                0 |              63.4 |     1301.1 |                668   |                 279.9 |            -12   |
| Thu 18 Sep |         56.1 |          -2 |        88.9 |                3 |              49.3 |     1302.4 |                637.9 |                 356.3 |             24   |
| Fri 19 Sep |         65.7 |          -2 |        95.2 |                4 |              43.1 |     1262.8 |                352.4 |                 478.9 |            -10.7 |
| Sat 20 Sep |         35   |          -2 |        88.7 |                6 |              26.4 |     1060.3 |                439.4 |                 473.9 |            108.5 |
| Sun 21 Sep |         28   |          -2 |        80.4 |                4 |              90.2 |     1040.8 |                571.3 |                 269.2 |             92.9 |
