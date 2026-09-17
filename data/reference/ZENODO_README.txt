The raw data (frequency vs signal) are in the folder KT_data for all three confinements (10 nm, 15 nm and 20 nm). To use the dataset, first extract KT_data.zip in the same folder as the python scripts.

The fit using a double Lorentizian function (defined in script fitting_and_processing.py) is performed using scripts 10nm_channel.py, 15nm_channel.py, 20nm_channel.py. By uncommenting the part of the code in fitting_and_processing.py the fig. 1b in SI can be obtained.

Fitted frequencies and Q-factors are stored in files:

10nm_meas3_warmup.npy
10nm_meas31_cool.npy
15nm_meas6_cool.npy
20nm_meas782_cool.npy

All further processing on fitted data is contained in script KT_plots.py. Fig.1(e,f), fig.2(a,b), fig.(a,b), fig.4 in the main article and fig.2(a-d), fig.3, fig.4 in the SI can be created using this script. Each processing or plotting section is properly labeled. The AHNS fits to the dissipation peaks are performed by this script too and are stored in files:

AHNS_fit_10nm.sav
AHNS_fit_15nm.sav
AHNS_fit_20nm.sav

The fits can be performed again by setting AHNS_fit = True in KT_plots.py.

The heatmaps in fig.1(c,d) can be created using the script heatmap.py.

All other .txt files contain helium poproperties data taken from 

Brooks, J.S., Donnelly, R.J.: The calculated thermodynamic properties of superfluid
helium-4. Journal of Physical and Chemical Reference Data 6(1), 51–104
(1977) 

and 

Donnelly, R.J., Barenghi, C.F.: The Observed Properties of Liquid Helium at
the Saturated Vapor Pressure. Journal of Physical and Chemical Reference Data
27(6), 1217–1274 (1998).

and they are loaded by the KT_plots.py script.
