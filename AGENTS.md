# Analysis of experimental data from the Kosterlitz-Thouless measurement

## Purpose

This project analyses data obtained using nanofluidic Helmholtz resonators and
attempts to create a comparison with the theory (see README.md). The intended
output is the analysis itself (e.g., figures for a publication) not the software.

## Style

The preference is to keep the code simple and readable. For example, if an
intermediate result is missing for subsequent analysis, fail loudly and ask the
user to first create it, rather than handling it automatically.

## Datasets

The raw data contain measurements for three different confinements: 10 nm, 15 nm
and 20 nm channel heights (for physics see README.md). These should always be
processed equally. No confinement should be ever assumed as the default, it should
be obvious and explicit which channel is being analysed.

## Dependencies

If you deem a package to be useful, add it to project dependencies. Do not reimplement
missing functionality. Simpler is better. If a needed package is missing, fail loudly
and ask for it to be installed.