# Failure Analysis Report

## Overview
This report analyzes the top 10 images where DrishtiEnhance resulted in the highest degradation of YOLOv8 object detection performance compared to the original foggy image.

## Top Failures
| fname                                      |   cnt_foggy |   cnt_drishti |   delta_cnt_drishti |
|:-------------------------------------------|------------:|--------------:|--------------------:|
| pedestrian_20161201_102527_leftImg8bit.png |           4 |             3 |                  -1 |
| pedestrian_20161212_094945_leftImg8bit.png |           9 |             8 |                  -1 |
| public_20161213_082127_leftImg8bit.png     |          14 |            13 |                  -1 |
| public_20161213_082746_leftImg8bit.png     |          14 |            13 |                  -1 |
| web_15593947834_c5711418f3_leftImg8bit.png |           3 |             2 |                  -1 |
| web_20080313_Foggy_leftImg8bit.png         |           5 |             4 |                  -1 |
| web_3128331518_0a9792c082_leftImg8bit.png  |           2 |             1 |                  -1 |
| web_Foggy_Portland_leftImg8bit.png         |           9 |             8 |                  -1 |
| pedestrian_20161201_101324_leftImg8bit.png |           0 |             0 |                   0 |
| pedestrian_20161201_101436_leftImg8bit.png |           4 |             4 |                   0 |

## Potential Causes (Based on Data)
- False Negative Exacerbation: In some cases, extreme fog removal may blur small objects that were barely visible in the original image.
- Model Bias: YOLOv8 may be well-trained on specific types of fog but fails when enhancement introduces unnatural contrast or colors.
