# Cold start, alarms and anomaly length

## What changed since the previous stage

The previous stage compared all methods on the 22 SMD servers, with LSTM and GRU trained on the full training part of each server. This stage asks four further questions. How much history do LSTM and GRU need before they are as good as the pretrained models, which need none? How do the methods behave with an alarm threshold set without labels? Do they differ on short and long anomalies? Does the result of the pretrained models change when they forecast one minute ahead, like LSTM, instead of ten? While answering the first question we also added one more simple method, the distance from normal.

## Distance from normal

After scaling, every value of a metric says how many standard deviations it lies from the mean of that metric in the training part. A value of 0 is exactly the average, and a value of 6 is six standard deviations above it. The distance from normal of a minute is the mean of the squares of its 38 scaled values. It is 0 for a minute that looks exactly like the average training minute and grows the further any metric moves from its usual level. Squaring makes large deviations count much more than small ones. The method needs no training, only the mean and the standard deviation of each metric. It orders the minutes in the same way as the L2-norm baseline of Sarfraz et al. (ICML 2024), which measures the size of the vector of all scaled metrics in each minute.

We added it because of the cold-start experiment. An LSTM that was not trained at all, with random weights, reached almost the same mean VUS-PR as the trained one, 0.445 against 0.448 on the 22 servers. An untrained network predicts almost the same value for every minute, close to 0, and after scaling 0 is the mean of the training part. Its prediction error then only measures how far a minute is from that mean. The distance from normal computes the same thing directly, without a network.

| Method | Mean VUS-PR | Median VUS-PR | Best on | Average place | Mean F1 |
|---|---|---|---|---|---|
| LSTM (3 seeds) | 0.448 | 0.402 | 2 | 3.68 | 0.505 |
| GRU (3 seeds) | 0.448 | 0.398 | 2 | 3.98 | 0.507 |
| Distance from normal | 0.444 | 0.375 | 4 | 3.84 | 0.502 |
| Moving-window variance | 0.418 | 0.398 | 8 | 3.36 | 0.482 |
| TiRex-2 | 0.360 | 0.280 | 0 | 5.18 | 0.386 |
| Toto 2.0 | 0.352 | 0.254 | 0 | 5.55 | 0.379 |
| Last-3 | 0.343 | 0.260 | 3 | 5.09 | 0.393 |
| Isolation Forest (5 seeds) | 0.298 | 0.260 | 3 | 5.32 | 0.453 |

VUS-PR and F1 are computed as in the previous stage. The average place is now among eight methods (1 is best, 8 is worst), and some servers where LSTM or GRU used to be the best now go to the distance from normal.

On a server, LSTM and the distance from normal differ by 0.017 on average and by at most 0.085, and the correlation of their results over the 22 servers is 0.993. Their alarms and their results on short and long anomalies, given below, are also almost the same. On SMD the score of LSTM therefore behaves like a measure of how far a minute is from the average of the training part, and what the network learns adds little to it. GRU shows the same: untrained it reached 0.445, trained 0.448, and GRU and the distance from normal differ by 0.020 on a server on average and by at most 0.092, with a correlation of 0.990.

TiRex-2 scored higher than the distance from normal on 7 servers: 058, 064, 067, 068, 071, 077 and 078.

## Cold start

A new server has only its first minutes of data. LSTM is trained again on only the first 250, 500, 1,000 and 2,000 minutes of each server, about 4, 8, 17 and 33 hours, and on its full training part, with three seeds, and every version is tested on the same test part. History is given in minutes rather than in percent, because the training parts are short. A history is used only on servers whose training part is at least that long: all 22 servers for 250 and 500 minutes, 18 for 1,000 and 13 for 2,000. To compare like with like, the tables and the figure below use only the 13 servers that have every history.

In TSB-AD the last 20% of the training data is held out to decide when to stop training. With 250 or 500 minutes this part is shorter than the 100 minutes LSTM looks at, so no held-out example can be built and training stops after a few epochs. We therefore let the held-out examples take their 100-minute context from the minutes before, while the minutes they predict stay in the last 20%. With the full training part the results match the main table within 0.004.

Every method also needs the mean and the standard deviation of each metric for scaling, and a new server knows them only from its first minutes. We therefore ran two variants. In the first, the scaling also comes from the first minutes only, as it would for a real new server. In the second, it comes from the full training part for every method, so only the data LSTM learns from gets shorter. The second variant is not realistic, but it separates the effect of training from the effect of scaling. TiRex-2 and Toto 2.0 were not run again. Their saved errors were rescaled to the new statistics, which is equivalent to running them again, because both models normalise their input themselves.

![Cold start](figures/coldstart.png)

Scaling from the first minutes only (mean VUS-PR, 13 servers):

| Method | 250 | 500 | 1,000 | 2,000 | Full |
|---|---|---|---|---|---|
| LSTM | 0.374 | 0.380 | 0.431 | 0.459 | 0.479 |
| GRU | 0.374 | 0.381 | 0.432 | 0.458 | 0.478 |
| Distance from normal | 0.374 | 0.379 | 0.434 | 0.458 | 0.476 |
| Moving-window variance | 0.437 | 0.433 | 0.473 | 0.468 | 0.474 |
| TiRex-2 | 0.376 | 0.378 | 0.422 | 0.391 | 0.379 |
| Toto 2.0 | 0.361 | 0.355 | 0.399 | 0.377 | 0.365 |

In this variant LSTM and TiRex-2 are level at 250 and 500 minutes. At 1,000 minutes LSTM is slightly ahead, 0.431 against 0.422, and from 2,000 minutes it is clearly ahead, 0.459 against 0.391. LSTM scored higher than TiRex-2 on 7 of the 13 servers at 250 minutes, on 6 at 500, 7 at 1,000, 9 at 2,000 and 11 with the full training part. LSTM therefore catches up with TiRex-2 after about 1,000 to 2,000 minutes, between 17 and 33 hours of history. The distance from normal follows LSTM at every point. The moving-window variance is ahead of all of them at 250 and 500 minutes.

GRU gives almost the same means as LSTM at every history, at most 0.001 apart. Toto 2.0 stays a little below TiRex-2 at every history and scored higher than it on only 3 to 5 of the 13 servers. GRU scored higher than Toto 2.0 on 7 of the 13 servers at 250 minutes, 7 at 500, 8 at 1,000, 9 at 2,000 and 11 with the full training part, almost the same counts as against TiRex-2.

The low values at the start come from the scaling. In the first few hours some metrics hardly move, so their standard deviation is very small. In the test part their scaled values then become very large, on one server up to about 234,000 standard deviations, and these few metrics decide the score of every method. With 250 minutes the three seeds of LSTM gave exactly the same VUS-PR on 8 of the 22 servers, because the network made no difference next to these values. TiRex-2 itself needs no history, but its score is a mean over metrics scaled in the same way, so it changes too.

Scaling from the full training part (mean VUS-PR, 13 servers):

| Method | No training | 250 | 500 | 1,000 | 2,000 | Full |
|---|---|---|---|---|---|---|
| LSTM | 0.476 | 0.477 | 0.481 | 0.474 | 0.486 | 0.479 |
| GRU | 0.477 | 0.478 | 0.483 | 0.482 | 0.487 | 0.478 |
| Distance from normal | 0.476 | 0.476 | 0.476 | 0.476 | 0.476 | 0.476 |
| Moving-window variance | 0.474 | 0.474 | 0.474 | 0.474 | 0.474 | 0.474 |
| TiRex-2 | 0.379 | 0.379 | 0.379 | 0.379 | 0.379 | 0.379 |
| Toto 2.0 | 0.365 | 0.365 | 0.365 | 0.365 | 0.365 | 0.365 |

Here only LSTM changes, and it hardly does. LSTM trained on 250 minutes is as good as LSTM trained on the full training part, 0.477 against 0.479, and an untrained LSTM reaches 0.476. LSTM trained on 250 minutes ran 49 epochs on average, so the result does not come from training that stopped early. LSTM scored higher than TiRex-2 on 11 of the 13 servers at every history. What a new server lacks is therefore not data to train the network on, but knowledge of the usual level and spread of each metric.

GRU behaves the same: 0.477 without training, 0.478 after 250 minutes and 0.478 with the full training part, 49 epochs on average at 250 minutes. It scored higher than TiRex-2 and than Toto 2.0 on 11 of the 13 servers at every history.

## Alarm threshold and false alarms

The threshold of a method on a server is the level exceeded by only 1% of its scores on the last 20% of the training part. LSTM is not trained on this part, it only uses it to decide when to stop. No labels are used. Every test minute above the threshold is an alarm, and alarm minutes that follow each other form one alarm event. An anomaly counts as found if at least one of its minutes is in alarm, and an alarm event counts as correct if it overlaps an anomaly. A method that is always in alarm finds every anomaly, so we also report the share of test time in alarm and, minute by minute, the share of alarm minutes that are anomalous (precision) and the share of anomalous minutes that are in alarm (recall). The test parts of the 22 servers contain 194 anomalies.

| Method | Time in alarm | Anomalies found | Correct alarm events | False alarm events per day | Minute precision | Minute recall |
|---|---|---|---|---|---|---|
| LSTM | 40.2% | 99.0% | 7.8% | 30.4 | 16.4% | 69.4% |
| GRU | 39.3% | 99.0% | 7.4% | 32.0 | 16.8% | 68.7% |
| Distance from normal | 39.0% | 99.5% | 9.7% | 25.7 | 16.4% | 69.3% |
| Moving-window variance | 25.3% | 94.3% | 15.5% | 3.6 | 19.3% | 80.7% |
| TiRex-2 | 4.6% | 97.9% | 14.6% | 27.1 | 31.2% | 39.9% |
| Toto 2.0 | 4.5% | 97.4% | 14.5% | 28.6 | 31.7% | 39.9% |
| Last-3 | 4.7% | 96.4% | 13.6% | 22.8 | 34.0% | 40.7% |
| Isolation Forest | 16.4% | 51.3% | 7.1% | 15.0 | 20.1% | 54.0% |

LSTM and the distance from normal are in alarm about 40% of the time, and on 10 of the 22 servers more than half of the time. Both compare every minute with the level of the training part, and the servers slowly move away from that level, so in the test part their scores are often higher than anything seen at the end of the training part. They find almost every anomaly, but only 16% of their alarm minutes are anomalous. TiRex-2 and Last-3 compare a minute with the minutes just before it. They are in alarm only about 5% of the time, and about a third of their alarm minutes are anomalous, but their alarms are short and frequent, so they still raise more than 20 false alarm events per day. The moving-window variance raises the fewest false alarm events, 3.6 per day, but its events are long and together cover a quarter of the test time. GRU behaves like LSTM: it is in alarm 39.3% of the time, also more than half of the time on 10 of the 22 servers, and 16.8% of its alarm minutes are anomalous. Toto 2.0 behaves like TiRex-2: 4.5% of the time in alarm, 31.7% of alarm minutes anomalous and 28.6 false alarm events per day. With a threshold this simple, every method either raises tens of false alarm events per day or stays in alarm for a large part of the time.

## Short and long anomalies

The 194 anomalies were split by length into 61 short ones (up to 10 minutes), 63 medium ones (11 to 60 minutes) and 70 long ones (over 60 minutes). For each anomaly we measure how well its minutes stand out from the normal test minutes of the same server: the chance that a random minute of the anomaly has a higher score than a random normal minute. 1 means always, 0.5 means no better than chance. No threshold is needed. For long anomalies we also compare the first and the second half, to see whether a method gets used to an anomaly that lasts.

| Method | Short | Medium | Long | Long, first half | Long, second half |
|---|---|---|---|---|---|
| LSTM | 0.738 | 0.757 | 0.809 | 0.808 | 0.810 |
| GRU | 0.743 | 0.758 | 0.806 | 0.805 | 0.807 |
| Distance from normal | 0.728 | 0.761 | 0.802 | 0.800 | 0.805 |
| Moving-window variance | 0.847 | 0.843 | 0.866 | 0.851 | 0.881 |
| TiRex-2 | 0.829 | 0.806 | 0.797 | 0.793 | 0.801 |
| Toto 2.0 | 0.826 | 0.799 | 0.790 | 0.791 | 0.789 |
| Last-3 | 0.929 | 0.793 | 0.768 | 0.771 | 0.766 |
| Isolation Forest | 0.570 | 0.767 | 0.795 | 0.793 | 0.797 |

Last-3 and TiRex-2, which compare a minute with the minutes just before it, separate short anomalies much better than LSTM and the distance from normal, 0.929 and 0.829 against 0.738 and 0.728. LSTM and the distance from normal do better on long anomalies than on short ones. On average TiRex-2 does not get used to long anomalies: their second half stands out at least as much as the first. The moving-window variance does well on every length, and Isolation Forest hardly separates short anomalies from normal minutes. GRU gives almost the same values as LSTM, and Toto 2.0 almost the same as TiRex-2: 0.826 on short anomalies against 0.790 on long ones, and the same values in the first and the second half of long anomalies, 0.791 and 0.789.

## Two servers up close

Each figure shows the test part of one server. The top three panels are the metrics that change most during anomalies, in standard deviations from the training mean. Below them are the scores of the methods (the first seed for LSTM and GRU) on a logarithmic scale, where each step is many times larger than the previous one. The dashed line is the threshold from the previous section, and labeled anomalies are shaded.

![Server 071](figures/server_071.png)

On server 071 TiRex-2 scored 0.65 and LSTM 0.39. The anomalies here are short bursts, for example around day 3 and day 18.6. TiRex-2 and the variance rise sharply in them and stay below the threshold almost everywhere else, above it only 1% and 2% of the time. The score of LSTM grows slowly over the test part, and from day 3 it is above the threshold most of the time, 56% in total. The server drifts away from its training level, and LSTM compares every minute with that level.

![Server 065](figures/server_065.png)

On server 065 TiRex-2 scored 0.23 and LSTM 0.73. The main anomaly is long: from about day 1.5 to day 2.4 two metrics jump to a new level and stay there for almost a day. The score of LSTM stays high during the whole anomaly. TiRex-2 reacts only to its start. A few minutes later the new level is already in the 512 minutes it looks at, it forecasts that level and its error falls back to normal. The variance, which reacts to jumps and not to a steady shift, also misses most of it. LSTM is still above the threshold 51% of the time on this server, and 80% of its alarm minutes fall outside anomalies, for example on day 6, when it is in alarm 98% of the time without any anomaly. GRU gives almost the same picture as LSTM, 0.73 and 51% of the time above the threshold, and Toto 2.0 almost the same as TiRex-2, 0.23 and 8%, so the two kinds of models behave the same way on this server too. On average TiRex-2 does not get used to long anomalies, so server 065 shows what can happen rather than what usually happens.

## Same forecast horizon

In the previous stage TiRex-2 and Toto 2.0 forecast 10 minutes ahead, while LSTM and GRU forecast one minute. A forecast further ahead is harder, so the comparison could favour the trained models. Here both pretrained models run again with a forecast of one minute and a step of one minute, everything else unchanged.

| Method | Forecast | Mean VUS-PR | Median VUS-PR | Short | Medium | Long | Time in alarm |
|---|---|---|---|---|---|---|---|
| TiRex-2 | 10 minutes | 0.360 | 0.280 | 0.829 | 0.806 | 0.797 | 4.6% |
| TiRex-2 | 1 minute | 0.318 | 0.223 | 0.875 | 0.774 | 0.779 | 4.2% |
| Toto 2.0 | 10 minutes | 0.352 | 0.254 | 0.826 | 0.799 | 0.790 | 4.5% |
| Toto 2.0 | 1 minute | 0.310 | 0.218 | 0.861 | 0.756 | 0.772 | 3.8% |

Short, medium and long are the measures from the section on anomaly length, and the time in alarm uses the threshold from the section on alarms.

With a one-minute forecast TiRex-2 became worse, not better. Its mean VUS-PR fell from 0.360 to 0.318, it improved on only one server, 067, and the largest drop was on server 071, by 0.147. A forecast for the next minute probably stays closer to the last few values, so the model behaves more like Last-3: short anomalies stand out more, medium and long ones less. It still scored higher than the better of LSTM and GRU on the same six servers as before. The 10-minute forecast therefore did not put TiRex-2 at a disadvantage, and its gap to the trained models does not come from the different horizon. The run also took 33 to 46 minutes per server on one V100 instead of about 6, because the model is called once for every minute.

Toto 2.0 changed in the same way. Its mean VUS-PR fell from 0.352 to 0.310, it improved on only two servers, 061 and 067, and the largest drop was again on server 071, by 0.171. Short anomalies stand out more, 0.861 against 0.826, and medium and long ones less. With a one-minute forecast it scored higher than the better of LSTM and GRU on six servers, the same six as TiRex-2 (064, 067, 068, 071, 077, 078), and no longer on 058. So for Toto 2.0, too, the 10-minute forecast did not cause its gap to the trained models.

## Was SMD in the pretraining data?

If a pretrained model had seen SMD during pretraining, its zero-shot results on SMD would be too optimistic. We therefore checked the data sources named for each model.

TiRex-2 is pretrained on the training collection of Chronos (Ansari et al., 2024), the LOTSA archive (Woo et al., 2024), the pretraining part of GIFT-Eval (Aksu et al., 2024), synthetic series drawn from Gaussian processes and a small share of synthetic chaotic systems (Gilpin, 2021), as listed in the TiRex-2 paper (NX-AI, 2026). Its multivariate examples are not taken from real data but built by combining univariate series. We searched the 174 subsets of LOTSA, the datasets of Chronos and the pretraining part of GIFT-Eval for SMD and for the related anomaly-detection benchmarks PSM, MSL and SMAP, and found none of them.

TiRex-2 may still have seen server metrics of other companies. LOTSA and the pretraining part of GIFT-Eval contain three cloud datasets: Azure virtual machine traces from 2017, Borg cluster data from 2011 and the Alibaba cluster trace from 2018. The paper marks the Azure and Borg data as used for one of its checkpoints, and it does not say exactly which data the default checkpoint we used was trained on. So TiRex-2 did not see SMD, but server metrics are probably not completely new to it.

Toto 2.0 is described in its technical report (Khwaja et al., 2026). Its base models are pretrained on two sources only: internal observability metrics of Datadog, 42.5% of the data, and synthetic series, 57.5%. The report states that Toto 2.0 sees no public forecasting data during pretraining. Public datasets, among them the pretraining part of GIFT-Eval and the Chronos collection, are used only to fine-tune a separate 2.5B checkpoint, which we did not use. The model page lists the 313M checkpoint we used among the five base checkpoints. SMD, PSM, MSL and SMAP are not mentioned in the report. So Toto 2.0 did not see SMD either. It did, however, see far more server metrics than TiRex-2: almost half of its pretraining data are observability metrics, sampled every 10 seconds, every minute and every 5 minutes or more. Even so, it did not do better than TiRex-2 on SMD, so pretraining on this kind of data did not give it an advantage here. The report says that public data was excluded for the base models in general and does not name the 313M checkpoint separately.

## Comparison with earlier work

| Paper | What they found | What we see |
|---|---|---|
| Sarfraz et al. (ICML 2024) | Simple baselines, among them the L2-norm, are on par with deep models, also on SMD | The same: the distance from normal, which orders minutes like the L2-norm, is almost equal to LSTM and GRU |
| Audibert et al. (Pattern Recognition 2022) | Over 16 methods and 5 datasets, deep networks are not better than classical methods | The same: the networks add little to a simple formula |
| Liu and Paparrizos (TSB-AD, NeurIPS 2024) | Simple statistical methods often beat neural networks, and pretrained models do well on point anomalies | The same: TiRex-2 and Toto 2.0 separate short anomalies better than LSTM and GRU |
| Zhu et al. (ICLR 2026) | Pretrained models are not better than simple methods | The same, also in a cold start and with a one-minute forecast |

These works compare methods mainly by their final scores. This study differs in four ways. It explains why the trained models lead on SMD: an untrained network and the distance from normal give the same result, so the lead comes from comparing every minute with the training level, not from learning. It tests the pretrained models of 2026 in a cold start, where needing no training should help them most, and shows that a new server lacks the usual level of its metrics rather than data to train on. It looks at the methods with a threshold set without labels, through the time in alarm and the false alarms per day, and not only at the best threshold chosen on the test part. It checks two other explanations of the weaker result of the pretrained models, the forecast horizon and the pretraining data, and rules out both.

## Conclusions

1. On SMD, LSTM and GRU work like the distance from normal. Without any training they reach 0.445, after training 0.448, and their results follow the distance from normal closely, with a correlation of 0.993 for LSTM and 0.990 for GRU. Their lead over the pretrained models comes from comparing every minute with the level of the training part, not from what the networks learn.
2. A new server needs to know the usual level and spread of its metrics more than it needs data for training. When the scaling also comes from the first minutes, LSTM and GRU are level with TiRex-2 after 250 and 500 minutes and get ahead after 1,000 to 2,000 minutes, between 17 and 33 hours. When the scaling comes from the full training part, 250 minutes of training, or none at all, is enough.
3. The methods fall into two groups. LSTM, GRU and the distance from normal compare a minute with the training part. They separate long anomalies better, but react to a slow drift of the server and are in alarm about 40% of the time. TiRex-2, Toto 2.0 and Last-3 compare a minute with the minutes just before it. They separate short anomalies better and are in alarm about 5% of the time, but on a long shift to a new level they may stop reacting after a few minutes, as on server 065.
4. With a threshold set without labels from the end of the training part, every method either raises tens of false alarm events per day or stays in alarm for a large part of the time. The moving-window variance raises the fewest false alarm events, 3.6 per day, but is in alarm a quarter of the time.
5. A one-minute forecast made both pretrained models worse, TiRex-2 from 0.360 to 0.318 and Toto 2.0 from 0.352 to 0.310. Their gap to LSTM and GRU does not come from the longer forecast.
6. Neither pretrained model saw SMD during pretraining, so their results are not inflated by it. Toto 2.0 saw far more server metrics than TiRex-2 and still stayed slightly below it, in the main comparison and at every length of history.
