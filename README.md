# Anomaly Detection in Environmental Radiation Monitoring

Detecting and classifying anomalies in a **gamma dose-rate time series**, for applications such as nuclear-site
monitoring. Team project at CentraleSupélec (February 2022 to January 2023), in collaboration with researchers from
the school's L2S laboratory (Laboratoire des Signaux et Systèmes).

**Authors:** Noé Debrois, Damien Bouet, Pierre Chardin, Marion Poirier.

The data are 2015 measurements, one point per minute over four months, with temperature, humidity and pressure
recorded alongside. We built two
complementary detectors:

| | Approach 1: Matrix Profile | Approach 2: LSTM forecasting |
|---|---|---|
| Question | Has this behaviour **happened before**, and of which kind is it? | Is the signal doing something **unexpected right now**? |
| Finds | Recurring motifs, grouped into classes | Any major deviation, including events never seen before |
| Notebook | [`1 - Détection et Classification de motifs - Matrix Profile.ipynb`](<1 - Détection et Classification de motifs - Matrix Profile.ipynb>) | [`2 - Détection d'anomalies - LSTM.ipynb`](<2 - Détection d'anomalies - LSTM.ipynb>) |

Together, the two notebooks can raise an alarm when the signal deviates, and say which known pattern it resembles.

## Approach 1: motif discovery with the Matrix Profile

<p align="center">
  <img src="images/matrix_profile_motifs.png" alt="Gamma signal, its Matrix Profile and the best motif pair" width="720"/>
  <br/><em>Top: gamma dose rate over a month. Middle: its Matrix Profile. Its global minimum marks the most similar
  pair of 400-minute windows. Bottom: the two windows overlaid.</em>
</p>

- **Matrix Profile** ([stumpy](https://stumpy.readthedocs.io)): for every window of length *m*, the distance to its
  nearest neighbour elsewhere in the series. Low values mark repeated motifs. We studied how the choice of *m* moves
  the motifs it finds.
- **Multi-dimensional Matrix Profile**, adding temperature, humidity and pressure. A procedure selects the *k*
  dimensions that give the most similar multi-dimensional motif. Gamma radiation turned out to share few motifs with
  the weather variables.
- **Classification.** We extract the *N* deepest local minima of the profile and cluster the motifs with **k-means**.
  The silhouette score chooses the number of clusters (time-series k-means, `tslearn`): 3 on the real signal, shaped as a bump at the start, in the middle
  or at the end of the window.
- **Validation on synthetic signals.** We generated signals with planted motifs (noisy, stretched in time and
  amplitude), so the true positions are known:
  - the selection of dimensions picks all of them when they are correlated, and a single one when they are not;
  - motifs are always found, with a small delay when the signal is noisy;
  - smoothing with a moving average does not remove that delay.

## Approach 2: forecasting with an LSTM, then dynamic thresholding

<p align="center">
  <img src="images/lstm_detection.png" alt="Detected anomalies and smoothed prediction error with threshold" width="720"/>
  <br/><em>Top: test signal (5,000 minutes), with the detected anomalies in red. Bottom: smoothed prediction error
  and the dynamic threshold.</em>
</p>

- **Forecast.** A 2-layer LSTM (50 and 100 units, TensorFlow/Keras) predicts the next value of the standardised
  signal. Its inputs are the signal plus time of day, daylight, day of week and weekday, from about 35,000 training
  minutes. It fits normal behaviour well and misses the spikes, which is exactly what makes them detectable.
- **Thresholding.** We implemented the non-parametric dynamic thresholding of the NASA paper by Hundman et al. (2018):
  - an EWMA-smoothed prediction error;
  - a threshold ε chosen to maximise the drop in the error's mean and standard deviation when values above it are
    removed;
  - grouping of the flagged points into anomalous sequences;
  - **pruning** to discard false positives.
- **Result.** A naive rule, flagging the 5% worst-predicted points, scatters alarms over the whole signal. The dynamic
  threshold flags exactly the **3 major spikes** and nothing else.
- **Baselines.** We compared with other forecasting models feeding the same detector:
  - **Gradient Tree Boosting** on 720 lagged features finds the 3 spikes but misses their ends;
  - **ARIMA(2,1,2)** follows the signal too closely, even during spikes, and finds only the start of 2 of them.

  The LSTM gives the best detection.

## Running the notebooks

The notebooks were run with Python 3, `stumpy`, `tensorflow` (Keras), `tslearn`, `scikit-learn`, `statsmodels`, `pandas` and
`matplotlib`. The measurement files (`donnees/`) are not included in the repository. The comments in the notebooks are in French.

## References

- C.-C. M. Yeh et al., *Matrix Profile I: All Pairs Similarity Joins for Time Series: A Unifying View that Includes
  Motifs, Discords and Shapelets*, IEEE ICDM, 2016.
- K. Hundman, V. Constantinou, C. Laporte, I. Colwell, T. Soderstrom, *Detecting Spacecraft Anomalies Using LSTMs and
  Nonparametric Dynamic Thresholding*, ACM SIGKDD, 2018.

<details>
<summary>Version française (README d'origine)</summary>

## Présentation du déroulement du projet :
Projet mené en équipe de 4 durant le deuxième semestre de ma 1A ainsi que le premier semestre de ma 2A à CentraleSupélec, en collaboration avec des chercheurs du laboratoire L2S de l'école. Ce fut un projet proposé par le pôle data sciences qui s'est avéré très enrichissant et qui nous a largement appris en manipulation de données ainsi qu'en IA (ML, RNN, LSTM). Il a fait l'objet de deux soutenances orales ainsi que la production de deux rapports (à la moitié du projet ainsi qu'à son terme). 

Vous trouverez dans ce dossier deux jupyter notebooks allègrement commentés qui présentent les deux approches que nous avons considérés durant notre année de travail (6 premiers mois : méthode "Matrix Profile" ; 6 derniers mois : "LSTM").

Merci à mes collègues et néanmoins ami(e)s de promotion à CentraleSupélec (P2024) : Marion Poirier, Damien Bouet et Pierre Chardin.


## Présentation du projet : détection et classification d'anomalies dans un signal de débit de dose.

- Auteurs : Noé DEBROIS, Damien BOUET, Pierre CHARDIN et Marion POIRIER
- Date : de Février 2022 à Janvier 2023
- Implication personnelle : 100 heures

### Contexte et objectifs

Ce projet a pour but de déployer et d'évaluer un système de détection d'anomalies dans une serie temporelle dans un contexte de surveillance de l'environnement (ou de l'atmosphère). Nous nous intéresserons ici à un signal de débit de dose, et séparerons le projet en 2 parties avec 2 approches différentes :

- La première partie, basée sur l'algorithme de la Matrix Profile, détectera dans le signal des motifs récurrents et les classifiera. Elle permettra ainsi de détecter les anomalies ou comportements du rayonnement qui se sont déjà produits dans le passé et de les classifier en différents groupes par ressemblance.

- La deuxième partie, basée sur la prédiction du signal par un réseau de neurones récurrents LSTM puis la comparaison entre le signal et le modèle, détectera toutes les anomalies majeures du signal. Elle permettra de détecter les anomalies, peu importe qu'elles se soient déjà produites ou non : cette deuxième approche permettra donc, entre autres, de détecter des anomalies qui ne se sont jamais produites, complétant ainsi les fonctionnalité de la première approche.

Ainsi, dans un contexte, par exemple, de surveillance nucléaire, ce système permettra de détecter en temps réel des potentielles anomalies ou comportements caractéristiques dans la mesure du rayonnement. Ce système pourra ainsi alerter les opérateurs qu'une anomalie est en train de se produire (2ème approche) et sera même capable d'indiquer de quel type d'anomalie ou de comportement il s'agit, dans l'hypothèse où une situation similaire s'est déjà produite dans le passé (1ère approche). Cette 1ère approche apportera même une aide aux experts, pour comprendre les comportements du système nucléaire étudié, en leur fournissant les motifs récurrents regroupés par catégories.

### Technologies utilisées

- 1ère approche : Matrix Profile, K-means
- 2ème approche : Réseau de neurones récurrents LSTM (Tensorflow), utilisation d'un seuil intelligent pour déduire les anomalies de l'erreur de prédiction, méthode de Pruning pour écarter les faux-positifs

### Références bibliographiques

- Yeh and al, “Matrix Profile I: all pairs similarity joins for time series: a unifying view that includes motifs discords and shapelets”, Proc of 16th IEEE ICDM, 2016,
- NASA Article : K. Hundman, V. Constantinou, C. Laporte, I. Colwell, and T. Soderstrom, “Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding,” in Proc. of the 24th ACM SIGKDD, 2018,

</details>
