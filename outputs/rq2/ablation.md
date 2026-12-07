# RQ2: ablation of the best chain

Full chain on 195 train excerpts: mean P(tape) 0.861, fool rate 0.918.

| Effect removed | Drop in mean P(tape) [95% CI] | Drop in fool rate [95% CI] |
|---|---|---|
| hiss | 0.837 [0.787, 0.884] | 0.892 [0.841, 0.939] |
| saturation | 0.216 [0.165, 0.269] | 0.236 [0.168, 0.304] |
| lowpass | 0.165 [0.119, 0.217] | 0.174 [0.112, 0.242] |
| compressor | 0.078 [0.054, 0.104] | 0.072 [0.041, 0.108] |
| high_shelf | 0.032 [0.019, 0.047] | 0.031 [0.010, 0.053] |
| wow_flutter | 0.029 [0.016, 0.042] | 0.021 [0.005, 0.041] |
| low_bump | 0.027 [0.013, 0.042] | 0.005 [-0.010, 0.021] |
