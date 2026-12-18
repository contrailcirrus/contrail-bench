ContrailBench v2
================

*Released XX Jan 2027*

Benchmarks
----------

The v2 report includes the following benchmarks:

   **Persistent Contrail Regions: Hit Rate vs Flight Distance**

   See the `ContrailBench v1 notebook post <https://notebook.contrails.org/introducing-contrailbench/>`__
   for a description of hit rate and flight distance metrics.

   Forecasts: `Contrails.org`_, `ERA5`_, `Google`_, `UKMO`_ (`examples <../../forecasts.rst>`__)

   Evaluation Datasets: `ContrailWatch`_, `GRUAN`_, `IAGOS`_, `Imperial`_
   (`examples <../../datasets.rst>`__)

   Time Periods: 2025 (full year and seasons)

   Regions: Global, USA, North Atlantic, Europe
   (Table 2 in `Teoh et. al. 2024 <https://doi.org/10.5194/acp-24-725-2024>`__)

   Notes: Imperial attributions are based on GOES-East imagery and are used only for USA and
   North Atlantic benchmarks.

Updates
-------

The v2 report includes the following updates to datasets and methods:

   **Forecasts**

   The v2 report adds two sources of meteorological data to benchmarks: UK Met Office Unified Model
   global deterministic forecasts and ERA5 reanalyses.

   **Note: UKMO benchmarks should be regarded as preliminary.** They currently use forecast data
   from a
   `public S3 bucket <https://registry.opendata.aws/met-office-global-deterministic/>`__
   with relatively coarse resolution, and the sensitivity of results to components of
   UKMO benchmarking pipelines (including interpolation and regridding schemes and the
   saturation vapor pressure formulation used to convert between relative and absolute
   humidity) has not been evaluated in detail.

   **Evaluation datasets**

   The v2 report adds new evaluation datasets based on geostationary attributions from
   `Imperial College <#>`__. In addition to a nominal set of attributions, the Imperial dataset
   provides "tolerant" and "strict" attributions that respectively target high recall and precision
   by accepting and rejecting imperfect or ambiguous matches. The report includes separate
   evaluation datasets ("Imperial (nominal)", "Imperial (tolerant)", and "Imperial (strict)")
   for each variant.

   The v2 report also expands coverage of the ContrailWatch evaluation dataset from
   US-only to near-global.

   **Methods**

   Forecast lead times are controlled in v2 benchmarks. Every forecast includes a +0h baseline
   using the shortest available lead time. Contrails.org and UKMO forecasts also include +12h,
   +24h, and +36h variants that use the shortest available lead times no shorter than 12, 24,
   and 36 hours. Google forecasts currently include only the +0h baseline, but we anticipate
   adding longer lead times in a future release.

   ContrailBench defines forecast lead times as the difference between forecast valid times and
   initialization times. Differences between lead times therefore quantify how forecast skill
   is affected by errors that accumulate during forecast runs. Other factors not accounted for
   in this definition of lead time (e.g., the time required to produce and disseminate a forecast)
   may affect when forecasts are issued in practice.

   The v2 report also introduces changes to methods used to vary the sensitivity of deterministic
   PCR forecasts. The sensitivity of deterministic forecasts that provide a binary PCR flag
   (Contrails.org) is tuned by using
   `binary dilation <https://en.wikipedia.org/wiki/Dilation_(morphology)>`__ and
   `binary erosion <https://en.wikipedia.org/wiki/Erosion_(morphology)>`__
   to add and remove horizontal buffers around PCR perimeters. The sensitivity of deterministic
   forecasts that provide a binary
   `Schmidt-Appelman criterion <https://py.contrails.org/notebooks/SAC.html>`__ flag
   and a separate humidity field (ERA5, UKMO) os tuned by varying the humidity threshold used
   to define PCRs.

.. raw:: html

   <iframe id="benchframe"
           src="https://dash.contrails.org/bench-v2/index.html"
           width="100%" height="0" frameborder="0" scrolling="no"
           title="ContrailBench v2 – Persistent Contrail Regions: Hit Rate vs Flight Distance">
   </iframe>
  <script type="text/javascript">addEventListener("message", (event) => benchframe.height = event.data.height);</script>
  <noscript>
    <blockquote>See <a href="http://dash.contrails.org/bench-v1/">ContrailBench v1 Dashboard</a> for interactive dashboard.</blockquote>
  </noscript>

.. _methods: https://notebook.contrails.org/introducing-contrailbench/

.. _Contrails.org: https://apidocs.contrails.org/notebooks/forecast_api.html
.. _ERA5: https://www.ecmwf.int/en/forecasts/datasets/complete-era5-global-atmospheric-reanalysis
.. _Google: https://developers.google.com/contrails/v1/forecast-description#ml-based_model
.. _UKMO: https://www.metoffice.gov.uk/research/approach/modelling-systems/unified-model/weather-forecasting

.. _ContrailWatch: https://developers.google.com/contrails/v1/ContrailWatch-description
.. _GRUAN: https://www.gruan.org/
.. _IAGOS: https://www.iagos.org/
.. _Imperial: #
