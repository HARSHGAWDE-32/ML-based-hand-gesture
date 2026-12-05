# Laptop Evaluation Report

Measured on Windows 11 with Python 3.13.12
and a 1920 x 1080 virtual desktop.

## Cursor jitter

| Replay | Raw RMS error (px) | One Euro RMS error (px) | Reduction |
| --- | ---: | ---: | ---: |
| 200 stationary frames at 60 FPS | 5.272 | 1.930 | 63.39% |

RMS is the two-axis pixel distance from the known stationary target after
mapping each sample to the same desktop. Noise uses seed 6 and a standard
deviation of 0.0015 normalized units per axis.

## Response time

| Path | Samples | p50 (ms) | p95 (ms) | Max (ms) |
| --- | ---: | ---: | ---: | ---: |
| Landmark classification, gesture evaluation and control dispatch | 1000 | 0.209850 | 0.510890 | 1.922900 |
| Live RAG query submission through response | 50 | 3.352150 | 4.263035 | 4.659800 |

Control timing starts with prepared synthetic landmarks and ends at in-memory
mouse/keyboard dispatch. Camera capture, MediaPipe inference, rendering and
Windows input injection are outside the measured interval. RAG includes
worker scheduling, retrieval, event lookup and response construction after a
warm-up query builds the index. Percentiles use linear interpolation.

## Accidental triggers and drag-and-drop

| Scenario | Successful outcomes or triggers | Rate |
| --- | ---: | ---: |
| Accidental triggers across 500 non-trigger frames | 0 triggers on 0 frames | 0.00% false-positive frames |
| Normal drag and drop | 40/40 completed | 100.00% |
| Mid-drag tracking loss | 10/10 clean releases | 100.00% |
| Combined drag trials | 50/50 passed | 100.00% |

The negative replay covers cursor sweeps, short open-palm rests, small
finger twitches, 1.50-second fist passes and 0.42-second thumbs-down passes.
Each drag trial checks movement while the button is held, exactly one release
on the first ending frame for the expected reason, and resumed cursor motion.
