# What a rugby match does to Dublin's bikes

**What a city (or a stadium) would do with this:** on match days, Dublin Bikes docks near the Aviva and Croke Park fill and empty in a rush. The operator can rebalance bikes ahead of time, and the stadium can tell fans which docks will have space. This needs two things: a forecast of normal demand, and an honest estimate of the extra demand a match adds. This project builds both with ensembles.

## Data

- **[Dublin Bikes history](https://data.smartdublin.ie/dataset/dublinbikes-api) (Smart Dublin), 2023–2025:**
  - station snapshots turned into hourly bikes **taken + returned** per station;
  - then summed over the stations within 1.2 km of each stadium (11 near the Aviva, 15 near Croke Park);
  - **52,272 venue-hours.**
- **[Open-Meteo](https://open-meteo.com):** hourly temperature, rain and wind for Dublin.
- **Matches** from ESPN's public scoreboards, where the venue is the Aviva or Croke Park:

  | Venue | Matches |
  | --- | --- |
  | Aviva | 30 Leinster, 7 Ireland rugby, 16 Ireland football |
  | Croke Park | 5 Leinster |

  GAA isn't on ESPN, so All-Ireland days aren't flagged; see Limitations.

## Method

- **Features:**
  - hour of day, day of week, month and weekend;
  - weather;
  - leak-free time-series features: the same hour yesterday, the same hour last week, and the mean of the previous 168 hours;
  - match flags for every hour from 3 hours before kick-off to 4 hours after.
- **Train:** 2023–2024. **Test:** 2025.
- **Ensembles (scikit-learn), against a single tree and a seasonal-naive baseline:**
  - **bagging:** 100 bootstrap trees, with out-of-bag R²;
  - **random subspace:** each tree sees half the features and no bootstrap;
  - **random forest:** bootstrap + random feature subsets, with OOB R²;
  - **gradient boosting;**
  - **weighted soft voting:** RF + GB + ridge, 2:2:1.
- **The match effect:**
  - fit a forest **only on hours with no match**;
  - predict every match-window hour as if there were no match;
  - compare with what happened.

## Results (`python run.py`)

![Match effect](figures/match_effect.png)

| Model (2025, mean absolute error, trips per venue-hour) | MAE | OOB R² |
| --- | ---: | ---: |
| Seasonal naive (same hour last week) | 12.9 | |
| Single deep tree | 12.7 | |
| Ridge | 12.1 | |
| Random subspace | 12.1 | |
| Gradient boosting | 10.3 | |
| Bagging | 10.2 | 0.86 |
| Voting (RF + GB + ridge) | 10.2 | |
| **Random forest** | **9.9** | **0.87** |

- **Ensembles work, through diversity.**
  - Bagging cuts the single tree's error by 20%.
  - The forest's extra feature randomness takes a little more off.
  - The OOB R² (0.87) agrees with the held-out year, so OOB is an honest free validation set.
  - Random subspace without bootstrap barely beats one tree. Here the bootstrap's variance reduction matters more than feature subsets.
- **Voting doesn't beat its best member.** The forest and boosting make similar mistakes, and ridge adds bias.
- **What a match does (actual against the no-match forecast, around kick-off):**

  | Matches | Bike trips nearby |
  | --- | ---: |
  | Aviva, Ireland rugby | **+23%** |
  | Aviva, Ireland football | +22% |
  | Aviva, Leinster | +14% |
  | Croke Park, Leinster (5 big games) | **+31%** |

- **The shape:**
  - at the Aviva, the bump starts the hour before kick-off (+24%), dips while the game is on, and returns 2–4 hours after (+18% to +35%) as fans ride home;
  - at Croke Park it's sharper: +84% the hour before kick-off and +75% two hours after.

## Limitations

- **Approximate trips:** "trips" are inferred from changes between snapshots, so two trips in the same interval look like none. The numbers are good relative to each other, not absolute counts.
- **Missing event days:** GAA at Croke Park and concerts aren't in the event list, so some "quiet" hours are really event hours. That biases the match effect towards zero.
- **Small sample:** Croke Park has only 5 matches, so read its effects as indications.

## Rebuild

```
pip install -r requirements.txt
python fetch.py && python run.py && pytest
```

Data: Smart Dublin (CC BY 4.0), Open-Meteo (CC BY 4.0), ESPN public API.
