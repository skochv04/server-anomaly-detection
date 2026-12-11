# Cold start, alarms and anomaly length

## What changed since the previous stage

The previous stage compared all methods on the 22 SMD servers, with LSTM and GRU trained on the full training part of each server. This stage asks four further questions. How much history do LSTM and GRU need before they are as good as the pretrained models, which need none? How do the methods behave with an alarm threshold set without labels? Do they differ on short and long anomalies? Does the result of the pretrained models change when they forecast one minute ahead, like LSTM, instead of ten? While answering the first question we also added one more simple method, the distance from normal.

## Distance from normal

After scaling, every value of a metric says how many standard deviations it lies from the mean of that metric in the training part. The distance from normal of a minute is the mean of the squares of its 38 scaled values. It is 0 for a minute that looks exactly like the average training minute and grows the further any metric moves from its usual level, and squaring makes large deviations count much more than small ones. The method needs no training. It orders the minutes in the same way as the L2-norm baseline of Sarfraz et al. (ICML 2024), which measures the size of the vector of all scaled metrics in each minute.

We added it because an LSTM that was not trained at all, with random weights, reached almost the same mean VUS-PR as the trained one, 0.445 against 0.448 on the 22 servers, and the same holds for GRU. An untrained network predicts almost the same value for every minute, close to 0, and after scaling 0 is the mean of the training part. Its prediction error then only measures how far a minute is from that mean, which is what the distance from normal computes directly.

The distance from normal reaches a mean VUS-PR of 0.444, between LSTM and GRU (0.448) and the moving-window variance (0.418), and is the best method on 4 servers. On a server it differs from LSTM by 0.017 on average, and the correlation of their results over the 22 servers is 0.993 (0.990 for GRU). Their alarms and their results on short and long anomalies, given below, are also almost the same. On SMD the score of LSTM and GRU therefore behaves like a measure of how far a minute is from the average of the training part, and what the network learns adds little to it.

## Cold start

A new server has only its first minutes of data. LSTM and GRU are trained again on only the first 250, 500, 1,000 and 2,000 minutes of each server, about 4, 8, 17 and 33 hours, and on its full training part, and every version is tested on the same test part. To compare like with like, the results below use the 13 servers whose training part has at least 2,000 minutes.

Every method also needs the mean and the standard deviation of each metric for scaling, and a new server knows them only from its first minutes. We therefore ran two variants. In the first, the scaling also comes from the first minutes only, as it would for a real new server. In the second, it comes from the full training part, so only the data the networks learn from gets shorter. The second variant is not realistic, but it separates the effect of training from the effect of scaling.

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

In the realistic variant LSTM and GRU are level with TiRex-2 at 250 and 500 minutes, slightly ahead at 1,000 and clearly ahead from 2,000 minutes, so they pull ahead after about 17 to 33 hours of history. The distance from normal follows them at every point, and Toto 2.0 stays a little below TiRex-2. The low values of LSTM, GRU and the distance from normal at the start come from the scaling. In the first few hours some metrics hardly move, so their standard deviation is very small, and in the test part their scaled values become very large, on one server up to about 234,000 standard deviations. These few metrics then decide their score, while TiRex-2 and Toto 2.0 score about as well as with the full training part.

With the scaling from the full training part, shown on the right of the figure, only LSTM and GRU change, and they hardly do. LSTM trained on 250 minutes reaches 0.477, on the full training part 0.479, and without any training 0.476. GRU behaves the same. Both still score higher than TiRex-2 and Toto 2.0 on 11 of the 13 servers at every history. What a new server lacks is therefore not data to train the network on, but knowledge of the usual level and spread of each metric.

## Alarm threshold and false alarms

The threshold of a method on a server is the level exceeded by only 1% of its scores on the last 20% of the training part, so no labels are used. Every test minute above the threshold is an alarm, and alarm minutes that follow each other form one alarm event. An anomaly counts as found if at least one of its minutes is in alarm. A method that is always in alarm finds every anomaly, so we also report the share of test time in alarm and the share of alarm minutes that are anomalous (precision). The test parts of the 22 servers contain 194 anomalies.

| Method | Time in alarm | Anomalies found | False alarm events per day | Precision |
|---|---|---|---|---|
| LSTM | 40.2% | 99.0% | 30.4 | 16.4% |
| GRU | 39.3% | 99.0% | 32.0 | 16.8% |
| Distance from normal | 39.0% | 99.5% | 25.7 | 16.4% |
| Moving-window variance | 25.3% | 94.3% | 3.6 | 19.3% |
| TiRex-2 | 4.6% | 97.9% | 27.1 | 31.2% |
| Toto 2.0 | 4.5% | 97.4% | 28.6 | 31.7% |
| Last-3 | 4.7% | 96.4% | 22.8 | 34.0% |
| Isolation Forest | 16.4% | 51.3% | 15.0 | 20.1% |

LSTM, GRU and the distance from normal compare every minute with the level of the training part. The servers slowly move away from that level, so these methods are in alarm about 40% of the time, on 10 of the 22 servers more than half of the time, and only 16% of their alarm minutes are anomalous. TiRex-2, Toto 2.0 and Last-3 compare a minute with the recent past, the last 512 minutes for the pretrained models and the last three for Last-3. They are in alarm only about 5% of the time, but their alarms are short and frequent, so they still raise more than 20 false alarm events per day. The moving-window variance raises the fewest false alarm events, 3.6 per day, but is in alarm a quarter of the time. With a threshold this simple, every method either raises tens of false alarm events per day or stays in alarm for a large part of the time.

## Short and long anomalies

The 194 anomalies were split into 61 short ones (up to 10 minutes), 63 medium ones (11 to 60 minutes) and 70 long ones (over 60 minutes). For each anomaly we measure the chance that a random minute of the anomaly has a higher score than a random normal minute of the same server. 1 means always, 0.5 means no better than chance, and no threshold is needed.

| Method | Short | Medium | Long |
|---|---|---|---|
| LSTM | 0.738 | 0.757 | 0.809 |
| GRU | 0.743 | 0.758 | 0.806 |
| Distance from normal | 0.728 | 0.761 | 0.802 |
| Moving-window variance | 0.847 | 0.843 | 0.866 |
| TiRex-2 | 0.829 | 0.806 | 0.797 |
| Toto 2.0 | 0.826 | 0.799 | 0.790 |
| Last-3 | 0.929 | 0.793 | 0.768 |
| Isolation Forest | 0.570 | 0.767 | 0.795 |

The methods that compare a minute with the recent past, Last-3, TiRex-2 and Toto 2.0, separate short anomalies much better than LSTM, GRU and the distance from normal, which are only slightly better on long anomalies. To see whether TiRex-2 gets used to an anomaly that lasts, we also compared the first and the second half of long anomalies: on average the second half stands out as much as the first. The moving-window variance does well on every length.

## Two servers up close

Each figure shows the test part of one server: at the top the three metrics that change most during anomalies, below them the scores of the methods on a logarithmic scale, with the threshold from above as a dashed line and labeled anomalies shaded.

![Server 071](figures/server_071.png)

On server 071 TiRex-2 scored 0.65 and LSTM 0.39. The anomalies here are short bursts. TiRex-2 and the variance rise sharply in them and are above the threshold only 1% and 2% of the time. The score of LSTM grows slowly over the test part and is above the threshold 56% of the time, because the server drifts away from its training level.

![Server 065](figures/server_065.png)

On server 065 TiRex-2 scored 0.23 and LSTM 0.73. The main anomaly is long: two metrics jump to a new level and stay there for almost a day. The score of LSTM stays high during the whole anomaly. TiRex-2 reacts only to its start, because a few minutes later the new level is already in the 512 minutes it looks at and it forecasts that level. LSTM still pays for this with alarms outside anomalies, 80% of its alarm minutes on this server. GRU looks almost the same as LSTM, and Toto 2.0 almost the same as TiRex-2. On average TiRex-2 does not get used to long anomalies, so server 065 shows what can happen rather than what usually happens.

## Same forecast horizon

TiRex-2 and Toto 2.0 forecast 10 minutes ahead, while LSTM and GRU forecast one minute, so the comparison could favour the trained models. We ran both pretrained models again with a one-minute forecast.

| Method | Forecast | Mean VUS-PR | Short | Long | Time in alarm |
|---|---|---|---|---|---|
| TiRex-2 | 10 minutes | 0.360 | 0.829 | 0.797 | 4.6% |
| TiRex-2 | 1 minute | 0.318 | 0.875 | 0.779 | 4.2% |
| Toto 2.0 | 10 minutes | 0.352 | 0.826 | 0.790 | 4.5% |
| Toto 2.0 | 1 minute | 0.310 | 0.861 | 0.772 | 3.8% |

Both models became worse, not better, and improved on only one or two servers. A forecast for the next minute probably stays closer to the last few values, so short anomalies stand out more and long ones less. Their gap to the trained models therefore does not come from the longer forecast.

## Was SMD in the pretraining data?

If a pretrained model had seen SMD, its results on SMD would be too optimistic. TiRex-2 is pretrained on the Chronos collection (Ansari et al., 2024), the LOTSA archive (Woo et al., 2024), the pretraining part of GIFT-Eval (Aksu et al., 2024) and synthetic series, as listed in the TiRex-2 paper (NX-AI, 2026). None of these contains SMD or the related benchmarks PSM, MSL and SMAP. They do contain three cloud datasets from Azure, Borg and Alibaba, so server metrics are probably not completely new to TiRex-2.

Toto 2.0 is pretrained only on internal observability metrics of Datadog and on synthetic series, with no public data (Khwaja et al., 2026). The report states this for the base models in general and does not name the 313M checkpoint we used separately. So Toto 2.0 did not see SMD either, but almost half of its pretraining data are server metrics. Even so, it did not do better than TiRex-2 on SMD, so this kind of pretraining did not give it an advantage here.

## Comparison with earlier work

| Paper | What they found | What we see |
|---|---|---|
| Sarfraz et al. (ICML 2024) | Simple baselines, among them the L2-norm, are on par with deep models, also on SMD | The same: the distance from normal, which orders minutes like the L2-norm, is almost equal to LSTM and GRU |
| Audibert et al. (Pattern Recognition 2022) | Over 16 methods and 5 datasets, deep networks are not better than classical methods | The same: the networks add little to a simple formula |
| Liu and Paparrizos (TSB-AD, NeurIPS 2024) | Simple statistical methods often beat neural networks, and pretrained models do well on point anomalies | The same: TiRex-2 and Toto 2.0 separate short anomalies better than LSTM and GRU |
| Zhu et al. (ICLR 2026) | Pretrained models are not better than simple methods | The same, also in a cold start and with a one-minute forecast |

These works compare methods mainly by their final scores. This study differs in four ways. It explains why the trained models lead on SMD: an untrained network and the distance from normal give the same result, so the lead comes from comparing every minute with the training level, not from learning. It tests the pretrained models of 2026 in a cold start, where needing no training should help them most, and shows that a new server lacks the usual level of its metrics rather than data to train on. It looks at the methods with a threshold set without labels, and not only at the best threshold chosen on the test part. It checks two possible distortions of the comparison, the longer forecast of the pretrained models and SMD in their pretraining data, and finds neither.

## Conclusions

1. On SMD, LSTM and GRU work like the distance from normal. Without any training they reach 0.445, after training 0.448. Their lead over the pretrained models comes from comparing every minute with the level of the training part, not from what the networks learn.
2. A new server needs to know the usual level and spread of its metrics more than it needs data for training. With realistic scaling, LSTM and GRU are level with TiRex-2 at first and pull ahead of it after 17 to 33 hours of history. With the scaling known in advance, 250 minutes of training, or none at all, is enough.
3. The methods fall into two groups. Those that compare a minute with the training part (LSTM, GRU, distance from normal) separate long anomalies slightly better but react to a slow drift of the server and are in alarm about 40% of the time. Those that compare it with the recent past (TiRex-2, Toto 2.0, Last-3) separate short anomalies better and are in alarm about 5% of the time, but on a long shift to a new level they may stop reacting, as on server 065.
4. With a threshold set without labels, every method either raises tens of false alarm events per day or stays in alarm for a large part of the time.
5. A one-minute forecast made both pretrained models worse, so their gap to LSTM and GRU does not come from the longer forecast.
6. Neither pretrained model saw SMD during pretraining. Toto 2.0 saw far more server metrics than TiRex-2 and still stayed slightly below it.
