"""Bibliography. Keys are cited in the template with {{ cite('key') }} and numbered by first appearance."""

REFS = {
    "data": "Phung, D. D. (2025). <i>AQI in Hanoi 2022-2025</i> (Version 1) [Data set]. Kaggle. "
            "https://www.kaggle.com/datasets/phungdinhdat/aqi-in-hanoi-2022-2025 (dataset 7979872, MIT licence; "
            "accessed 8 May 2026).",
    "odrz": "Odrzywołek, A. (2026). All elementary functions from a single binary operator. arXiv preprint "
            "arXiv:2603.21852v2 [cs.SC]. https://doi.org/10.48550/arXiv.2603.21852",
    "who": "World Health Organization (2021). <i>WHO global air quality guidelines: particulate matter "
           "(PM<sub>2.5</sub> and PM<sub>10</sub>), ozone, nitrogen dioxide, sulfur dioxide and carbon monoxide.</i> "
           "Geneva: World Health Organization.",
    "gbd": "GBD 2019 Risk Factors Collaborators (2020). Global burden of 87 risk factors in 204 countries and "
           "territories, 1990–2019: a systematic analysis for the Global Burden of Disease Study 2019. "
           "<i>The Lancet</i>, 396(10258), 1223–1249.",
    "hien": "Hien, P. D., Bac, V. T., Tham, H. C., Nhan, D. D., &amp; Vinh, L. D. (2002). Influence of meteorological "
            "conditions on PM<sub>2.5</sub> and PM<sub>2.5–10</sub> concentrations during the monsoon season in Hanoi, "
            "Vietnam. <i>Atmospheric Environment</i>, 36(21), 3473–3484.",
    "zhang": "Zhang, Y., Bocquet, M., Mallet, V., Seigneur, C., &amp; Baklanov, A. (2012). Real-time air quality "
             "forecasting, part I: History, techniques, and current status. <i>Atmospheric Environment</i>, 60, 632–655.",
    "bellinger": "Bellinger, C., Mohomed Jabbar, M. S., Zaïane, O., &amp; Osornio-Vargas, A. (2017). A systematic "
                 "review of data mining and machine learning for air pollution epidemiology. <i>BMC Public Health</i>, "
                 "17, 907.",
    "liao": "Liao, Q., Zhu, M., Wu, L., Pan, X., Tang, X., &amp; Wang, Z. (2020). Deep learning for air quality "
            "forecasts: a review. <i>Current Pollution Reports</i>, 6, 399–409.",
    "grinsztajn": "Grinsztajn, L., Oyallon, E., &amp; Varoquaux, G. (2022). Why do tree-based models still outperform "
                  "deep learning on typical tabular data? In <i>Advances in Neural Information Processing Systems 35, "
                  "Datasets and Benchmarks Track</i>.",
    "schmidt": "Schmidt, M., &amp; Lipson, H. (2009). Distilling free-form natural laws from experimental data. "
               "<i>Science</i>, 324(5923), 81–85.",
    "feynman": "Udrescu, S.-M., &amp; Tegmark, M. (2020). AI Feynman: A physics-inspired method for symbolic "
               "regression. <i>Science Advances</i>, 6(16), eaay2631.",
    "dsr": "Petersen, B. K., Landajuela, M., Mundhenk, T. N., Santiago, C. P., Kim, S. K., &amp; Kim, J. T. (2021). "
           "Deep symbolic regression: Recovering mathematical expressions from data via risk-seeking policy gradients. "
           "In <i>International Conference on Learning Representations (ICLR)</i>.",
    "srbench": "La Cava, W., Orzechowski, P., Burlacu, B., de França, F. O., Virgolin, M., Jin, Y., Kommenda, M., "
               "&amp; Moore, J. H. (2021). Contemporary symbolic regression methods and their relative performance. "
               "In <i>Proceedings of the Neural Information Processing Systems Track on Datasets and Benchmarks</i> "
               "(Vol. 1). arXiv:2107.14351.",
    "eql": "Martius, G., &amp; Lampert, C. H. (2016). Extrapolation and learning equations. arXiv preprint "
           "arXiv:1610.02995.",
    "sahoo": "Sahoo, S. S., Lampert, C. H., &amp; Martius, G. (2018). Learning equations for extrapolation and control. "
             "In <i>Proceedings of the 35th International Conference on Machine Learning (ICML)</i>, PMLR 80, 4442–4450.",
    "pysr": "Cranmer, M. (2023). Interpretable machine learning for science with PySR and SymbolicRegression.jl. "
            "arXiv preprint arXiv:2305.01582.",
    "rudin": "Rudin, C. (2019). Stop explaining black box machine learning models for high stakes decisions and use "
             "interpretable models instead. <i>Nature Machine Intelligence</i>, 1, 206–215.",
    "kaufman": "Kaufman, S., Rosset, S., Perlich, C., &amp; Stitelman, O. (2012). Leakage in data mining: Formulation, "
               "detection, and avoidance. <i>ACM Transactions on Knowledge Discovery from Data</i>, 6(4), 15.",
    "tashman": "Tashman, L. J. (2000). Out-of-sample tests of forecasting accuracy: an analysis and review. "
               "<i>International Journal of Forecasting</i>, 16(4), 437–450.",
    "bergmeir": "Bergmeir, C., &amp; Benítez, J. M. (2012). On the use of cross-validation for time series predictor "
                "evaluation. <i>Information Sciences</i>, 191, 192–213.",
    "hyndman": "Hyndman, R. J., &amp; Koehler, A. B. (2006). Another look at measures of forecast accuracy. "
               "<i>International Journal of Forecasting</i>, 22(4), 679–688.",
    "hoerl": "Hoerl, A. E., &amp; Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. "
             "<i>Technometrics</i>, 12(1), 55–67.",
    "breiman": "Breiman, L. (2001). Random forests. <i>Machine Learning</i>, 45(1), 5–32.",
    "xgb": "Chen, T., &amp; Guestrin, C. (2016). XGBoost: A scalable tree boosting system. In <i>Proceedings of the "
           "22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining</i>, 785–794.",
    "lgbm": "Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., &amp; Liu, T.-Y. (2017). LightGBM: A "
            "highly efficient gradient boosting decision tree. In <i>Advances in Neural Information Processing "
            "Systems 30</i>.",
    "lstm": "Hochreiter, S., &amp; Schmidhuber, J. (1997). Long short-term memory. <i>Neural Computation</i>, 9(8), "
            "1735–1780.",
    "adam": "Kingma, D. P., &amp; Ba, J. (2015). Adam: A method for stochastic optimization. In <i>International "
            "Conference on Learning Representations (ICLR)</i>.",
    "politis": "Politis, D. N., &amp; Romano, J. P. (1992). A circular block-resampling procedure for stationary data. "
               "In R. LePage &amp; L. Billard (Eds.), <i>Exploring the Limits of Bootstrap</i> (pp. 263–270). Wiley.",
    "kunsch": "Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. "
              "<i>The Annals of Statistics</i>, 17(3), 1217–1241.",
    "dm": "Diebold, F. X., &amp; Mariano, R. S. (1995). Comparing predictive accuracy. <i>Journal of Business &amp; "
          "Economic Statistics</i>, 13(3), 253–263.",
    "nw87": "Newey, W. K., &amp; West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and "
            "autocorrelation consistent covariance matrix. <i>Econometrica</i>, 55(3), 703–708.",
    "nw94": "Newey, W. K., &amp; West, K. D. (1994). Automatic lag selection in covariance matrix estimation. "
            "<i>The Review of Economic Studies</i>, 61(4), 631–653.",
    "hln": "Harvey, D., Leybourne, S., &amp; Newbold, P. (1997). Testing the equality of prediction mean squared "
           "errors. <i>International Journal of Forecasting</i>, 13(2), 281–291.",
    "holm": "Holm, S. (1979). A simple sequentially rejective multiple test procedure. <i>Scandinavian Journal of "
            "Statistics</i>, 6(2), 65–70.",
    "sklearn": "Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. <i>Journal of Machine Learning "
               "Research</i>, 12, 2825–2830.",
    "lerch": "Lerch, S., Thorarinsdottir, T. L., Ravazzolo, F., &amp; Gneiting, T. (2017). Forecaster's dilemma: "
             "Extreme events and forecast evaluation. <i>Statistical Science</i>, 32(1), 106–127.",
    "odrz2": "Odrzywołek, A. (2026). Diversity of EML-type operators. <i>Acta Physica Polonica B</i>, 57(12), 12-A4. "
             "https://doi.org/10.5506/APhysPolB.57.12-A4 (arXiv:2609.11210).",
    "germany": "Germany, J., Abdo, E., &amp; Bakarji, J. (2026). EML trees are universal approximators. arXiv preprint "
               "arXiv:2606.23179 [cs.LG].",
    "gupta": "Gupta, C., &amp; LaGrow, T. J. (2026). Architecture-induced recoverability bias in differentiable symbolic "
             "regression. arXiv preprint arXiv:2604.23256 [cs.NE].",
    "bilar": "Bilar, D. Y. (2026). Valid and false snapping in EML expression trees: The basin selection problem "
             "[Preprint]. Zenodo. https://doi.org/10.5281/zenodo.19736173",
    "kazakov": "Kazakov, D. G. (2026). Evolutionary minimalism: a comparative analysis of the EML (exp-minus-log) "
               "operator versus heterogeneous operators in genetic programming. <i>Genetic Programming and Evolvable "
               "Machines</i>, 27(2), 26. https://doi.org/10.1007/s10710-026-09551-y",
    "emlbench": "hrishikeshkh (2026). <i>Benchmarking EML based neural networks</i> [Code and draft manuscript]. GitHub. "
                "https://github.com/hrishikeshkh/benchmarking-eml-neural-networks (accessed 26 November 2026).",
    "wangdu": "Wang, Y., &amp; Du, R. (2026). Same-hour estimation and multi-horizon forecasting of PM<sub>2.5</sub> in "
              "Beijing: Model comparison and feature-group contributions. arXiv preprint arXiv:2607.07279 [stat.AP].",
    "wuqu": "Wu, Y., &amp; Qu, Y. (2026). Interpretable short-term PM<sub>2.5</sub> forecasting using "
            "meteorology–pollution coupling across multiple Beijing monitoring stations. <i>Environmental Monitoring "
            "and Assessment</i>, 198(9), 938. https://doi.org/10.1007/s10661-026-15799-9",
    "garcia": "Garcia Crespi, F., Yubero Funes, E., &amp; Alfosea Simon, M. (2026). Rolling-origin validation reverses "
              "model rankings in multi-step PM<sub>10</sub> forecasting: XGBoost, SARIMA, and persistence. arXiv "
              "preprint arXiv:2603.20315 [cs.LG].",
    "vtee": "vtee138 (2026). <i>An experimental study of input features and forecast horizons for PM<sub>2.5</sub> "
            "prediction in Hanoi</i> [Code and draft manuscript]. GitHub. "
            "https://github.com/vtee138/hanoi-pm25-benchmark (accessed 26 November 2026).",
    "pires": "Pires, J. C. M., Alvim-Ferraz, M. C. M., Pereira, M. C., &amp; Martins, F. G. (2010). Prediction of "
             "PM<sub>10</sub> concentrations through multi-gene genetic programming. <i>Atmospheric Pollution "
             "Research</i>, 1(4), 305–310. https://doi.org/10.5094/APR.2010.038",
    "yanghuang": "Yang, G., &amp; Huang, J. (2015). Model selection of symbolic regression to improve the accuracy "
                 "of PM<sub>2.5</sub> concentration prediction. In <i>Trends and Applications in Knowledge Discovery "
                 "and Data Mining (PAKDD 2015 Workshops)</i> (pp. 189–197). Springer. "
                 "https://doi.org/10.1007/978-3-319-25660-3_16",
    "lucena": "Lucena-Sánchez, E., Sciavicco, G., &amp; Stan, I. E. (2021). Feature and language selection in temporal "
              "symbolic regression for interpretable air quality modelling. <i>Algorithms</i>, 14(3), 76. "
              "https://doi.org/10.3390/a14030076",
    "bernacki": "Bernacki, J. (2025). A hybrid transformer and symbolic regression model for weather-dependent "
                "particulate matter forecasting in air quality management. <i>Theoretical and Applied "
                "Climatology</i>, 156(12), 662. https://doi.org/10.1007/s00704-025-05886-1",
    "rovito": "Rovito, L., et al. (2026). Machine learning and symbolic regression for interpretable PM<sub>10</sub> "
              "estimation in urban air quality monitoring. <i>Discover Artificial Intelligence</i>, 6, 612. "
              "https://doi.org/10.1007/s44163-026-01271-7",
    "pytorch": "Paszke, A., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. In "
               "<i>Advances in Neural Information Processing Systems 32</i>.",
}
