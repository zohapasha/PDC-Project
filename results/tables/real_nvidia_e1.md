Mean over 10 scenes (scene_061, scene_062, scene_063, scene_064, scene_065, scene_066, scene_067, scene_068, scene_069, scene_070); 6637 test tracklets in total.

| Method | pw_p | pw_r | pw_f1 | b3_f1 | idf1 | violations | agree_offline | agree_centralized |
|---|---|---|---|---|---|---|---|---|
| ours | 0.844 | 0.658 | 0.738 | 0.760 | 0.929 | 0.0 | 0.922 | nan |
| ours_two_level | 0.846 | 0.656 | 0.738 | 0.759 | 0.928 | 0.0 | 0.925 | 0.987 |
| ours_two_level_a | 0.818 | 0.643 | 0.718 | 0.743 | 0.919 | 0.0 | 0.885 | 0.917 |
| B1_offline | 0.808 | 0.666 | 0.729 | 0.760 | 0.928 | 0.0 | 1.000 | nan |
| B3_no_correction | 0.705 | 0.610 | 0.653 | 0.702 | 0.872 | 0.0 | 0.777 | nan |
| B4_no_constraints | 0.117 | 0.859 | 0.183 | 0.379 | 0.309 | 2.0 | 0.188 | nan |
