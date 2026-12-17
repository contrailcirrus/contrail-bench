ContrailBench v1
================

*Released 9 June 2026*

Benchmarks
----------

The v1 report includes the following benchmarks:

   **Persistent Contrail Regions: Hit Rate vs Flight Distance** (`methods`_)

   Forecasts: `Contrails.org`_, `Google`_ (`examples <../../forecasts.rst>`__)

   Evaluation Datasets: `ContrailWatch`_, `GRUAN`_, `IAGOS`_ (`examples <../../datasets.rst>`__)

   Time Periods: 2024 (full year and seasons)

   Regions: Global (GRUAN and IAGOS only), CONUS (all observations)

   Notes: ContrailWatch observations were available for CONUS only at the time this report
   was generated and are omitted from global benchmarks. CONUS benchmarks include the region
   from 134W-63W and 20N-50N.

.. raw:: html

   <iframe id="benchframe"
           src="https://dash.contrails.org/bench-v1/index.html"
           width="100%" height="0" frameborder="0" scrolling="no"
           title="ContrailBench v1 – Persistent Contrail Regions: Hit Rate vs Flight Distance">
   </iframe>
  <script type="text/javascript">addEventListener("message", (event) => benchframe.height = event.data.height);</script>
  <noscript>
    <blockquote>See <a href="http://dash.contrails.org/bench-v1/">ContrailBench v1 Dashboard</a> for interactive dashboard.</blockquote>
  </noscript>

.. _methods: https://notebook.contrails.org/introducing-contrailbench/

.. _Contrails.org: https://apidocs.contrails.org/notebooks/forecast_api.html
.. _Google: https://developers.google.com/contrails/v1/forecast-description#ml-based_model

.. _GRUAN: https://www.gruan.org/
.. _IAGOS: https://www.iagos.org/
.. _ContrailWatch: https://developers.google.com/contrails/v1/ContrailWatch-description
