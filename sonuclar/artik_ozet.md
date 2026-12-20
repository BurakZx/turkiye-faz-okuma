# Residual analysis (model - reference, matched picks, all 6 models pooled per row)

## By phase subtype

| faz   | isf_faz   |    n |   medyan |   ortalama |   mutlak_ort |   referans |   recall |
|:------|:----------|-----:|---------:|-----------:|-------------:|-----------:|---------:|
| P     | Pb        |  783 |    0.01  |     -0.003 |        0.202 |       1776 |    0.441 |
| P     | Pg        | 4580 |    0     |     -0.008 |        0.166 |       7014 |    0.653 |
| P     | Pn        | 2124 |   -0.01  |     -0.01  |        0.185 |       4164 |    0.51  |
| S     | S         |    4 |    0.485 |      0.448 |        0.448 |          6 |    0.667 |
| S     | Sb        |  462 |   -0.04  |     -0.012 |        0.393 |       1284 |    0.36  |
| S     | Sg        | 1659 |    0.05  |      0.058 |        0.28  |       2712 |    0.612 |
| S     | Sn        |  342 |    0.06  |      0.05  |        0.393 |       1056 |    0.324 |

## By distance bin

| faz   | mesafe_bin   |    n |   medyan |   ortalama |   mutlak_ort |   referans |   recall |
|:------|:-------------|-----:|---------:|-----------:|-------------:|-----------:|---------:|
| P     | 0-50         |  934 |     0.02 |      0.035 |        0.163 |       1230 |    0.759 |
| P     | 50-100       | 2744 |     0    |     -0.003 |        0.163 |       3834 |    0.716 |
| P     | 100-150      | 2985 |    -0.02 |     -0.026 |        0.181 |       5862 |    0.509 |
| P     | 150+         |  824 |    -0.01 |     -0.008 |        0.208 |       2028 |    0.406 |
| S     | 0-50         |  767 |     0.04 |      0.061 |        0.252 |        948 |    0.809 |
| S     | 50-100       | 1084 |     0.02 |      0.029 |        0.311 |       2064 |    0.525 |
| S     | 100-150      |  506 |     0.05 |      0.014 |        0.401 |       1626 |    0.311 |
| S     | 150+         |  110 |     0.24 |      0.215 |        0.45  |        420 |    0.262 |

## By region

| faz   | bolge                             |    n |   medyan |   ortalama |   mutlak_ort |   referans |   recall |
|:------|:----------------------------------|-----:|---------:|-----------:|-------------:|-----------:|---------:|
| P     | Aegean/West Anatolia              | 2682 |     0.02 |      0.011 |        0.165 |       4056 |    0.661 |
| P     | East Anatolia (EAF/Kahramanmaras) | 2781 |    -0.02 |     -0.026 |        0.184 |       5652 |    0.492 |
| P     | Marmara                           |  827 |     0.01 |      0.003 |        0.155 |       1218 |    0.679 |
| P     | North Anatolia/Black Sea          |  281 |     0    |      0.01  |        0.192 |        420 |    0.669 |
| P     | Other (Central/South/outside)     |  916 |    -0.01 |     -0.023 |        0.188 |       1608 |    0.57  |
| S     | Aegean/West Anatolia              |  583 |    -0    |      0.022 |        0.269 |        924 |    0.631 |
| S     | East Anatolia (EAF/Kahramanmaras) | 1328 |     0.03 |      0.042 |        0.339 |       3012 |    0.441 |
| S     | Marmara                           |  229 |     0.19 |      0.225 |        0.283 |        342 |    0.67  |
| S     | North Anatolia/Black Sea          |   85 |     0.07 |      0.105 |        0.262 |        144 |    0.59  |
| S     | Other (Central/South/outside)     |  242 |    -0.08 |     -0.08  |        0.364 |        636 |    0.381 |

## S: ten events with the most matched picks

| evid       |   n |   medyan |   ortalama |   mutlak_ort |   referans |   recall |   M | bolge                             |
|:-----------|----:|---------:|-----------:|-------------:|-----------:|---------:|----:|:----------------------------------|
| us7000py7q |  64 |    0.22  |      0.247 |        0.248 |         66 |    0.97  | 4.5 | Marmara                           |
| us7000pufs |  44 |    0.22  |      0.303 |        0.401 |        126 |    0.349 | 6.2 | Marmara                           |
| us7000pufy |  30 |    0.2   |      0.218 |        0.224 |         42 |    0.714 | 5   | Marmara                           |
| us6000qznb |  25 |   -0.22  |     -0.096 |        0.303 |         48 |    0.521 | 6.1 | Aegean/West Anatolia              |
| us6000rl6n |  24 |    0.16  |      0.153 |        0.177 |         24 |    1     | 5   | Aegean/West Anatolia              |
| us7000jxsv |  23 |    0.15  |      0.262 |        0.279 |         30 |    0.767 | 4.9 | East Anatolia (EAF/Kahramanmaras) |
| us6000rjvg |  23 |   -0.62  |     -0.491 |        0.505 |         24 |    0.958 | 4.9 | Aegean/West Anatolia              |
| us6000jmk0 |  22 |    0.17  |      0.151 |        0.25  |         36 |    0.611 | 4.5 | East Anatolia (EAF/Kahramanmaras) |
| us7000jkeb |  22 |    0.215 |      0.25  |        0.304 |         30 |    0.733 | 4.8 | North Anatolia/Black Sea          |
| us6000jpyq |  21 |    0.01  |     -0.06  |        0.32  |         36 |    0.583 | 5   | East Anatolia (EAF/Kahramanmaras) |
