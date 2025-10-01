# README

## Overview

Based on code from https://raw.githubusercontent.com/gabhijith/gp4hep/refs/heads/main/README.md for GPR applications on HEP data.

Install requirements using
```
conda env create -f environment.yml
```

## Running 

The fitting script `test_gpr_splusbfit.py` is run with the following format

```
python3 test_gpr_splusbfit.py --input_file <data root file> --hist_name <data hist name> --input_file_sig <signal root file> --hist_name_sig <signal hist name> --lumi <lumi of collected data> --xs <signal xs> --rebin <data rebin factor> --rebin_signal <signal rebin factor> --signal_mass <signal peak position>
```

Note: The primary use case of this code is to run on a histogram along a mass range of 150-700 GeV. A toy dataset of 50M events generated from a smooth parameteric function with per-bin statistical fluctuations in `data/toy_data_50m_events.root` is provided as a test case for background fitting.