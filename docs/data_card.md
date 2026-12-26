# Data card

I used [NOAA NCEI GOES-15 XRS](https://www.ncei.noaa.gov/data/goes-space-environment-monitor/access/avg/) one-minute averages for 2012–2016. The [manifest](../data/processed/source_manifest.json) lists the 60 monthly NetCDF files, URLs, sizes and SHA-256 checksums. Both short (0.5–4 Å) and long (1–8 Å) flux channels are in W/m². I aligned them to a UTC minute grid and dropped duplicates. Nonpositive readings and samples with nonzero quality flags are missing.

I left 105,464 minutes per channel missing in the original series. Empty half-hour inputs can use the previous bin for up to three hours. A future window needs at least 90% measured long-channel coverage. Outages can still hide peaks. The [metadata](../data/processed/metadata.json) lists exclusions and quality checks, which overlap.

The compressed snapshot holds 38,459 rows. It stores UTC epoch seconds, split codes, 39 float32 features, four channels of 48 float16 bins, future coverage, peak flux and binary labels. The [episode table](../data/processed/events.csv) groups M1.0+ threshold crossings separated by less than six hours. These are derived episodes, independent of any official flare catalog.

Five examples use [NASA SDO/AIA](https://sdo.gsfc.nasa.gov/) via [Helioviewer](https://helioviewer.org/). I converted the frames to JPEG and blended four channels for the cover. The [image manifest](../data/processed/images/manifest.json) records the transformations. These images never enter training or scoring.

Credit NOAA NCEI for the observations, NASA SDO and the AIA science team for images, and Helioviewer for access. The project MIT license covers the software. Consult source providers’ usage guidance when redistributing their data or imagery.
