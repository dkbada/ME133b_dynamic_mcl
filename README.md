# Monte Carlo localization with simulated LiDAR

![Particle filter finding a robot on a map with distinct obstacles](docs/demo.gif)

*Green is the true robot, red dashed is the filter's estimate, blue is the particles, and red dots are LiDAR hits.*

A robot is placed on a known map without being told where it is. This particle filter works out its position and heading from noisy motion and a simulated 2D LiDAR.

## What we found

We tested the filter on four maps while changing the number of particles, LiDAR rays, sensor noise and motion noise.

- **Particles:** accuracy improved up to about 500 particles on the map with distinct obstacles, then leveled off.
- **LiDAR rays:** 60 to 90 worked best. More rays made the filter overconfident.
- **Look-alike hallways stayed hard even with 1,000 particles.** The limit there is the map, not the particle count.

The filter can lock onto the wrong place before it recovers. In the recorded run below it was wrong for about the first 450 of 635 steps, then tracked the robot to within 15 cm.

![Position error, heading error and effective sample size over one run](data/mcl_errors_varied.png)

## How it works

1. **Move:** shift every particle by the robot's motion plus noise. Particles that land in obstacles are nudged out or replaced.
2. **Weigh:** compare each particle's expected LiDAR scan with the real one using a Gaussian likelihood.
3. **Estimate:** take the weighted average pose, with a circular mean for heading.
4. **Resample:** when the effective sample size drops below half, redraw the particles and replace 5% with random ones so the filter can recover.

## Run it

```bash
pip install -r requirements.txt
cd src
python main.py
```

Press Escape to stop. Each run saves its errors as a CSV and a plot. Change the map (`varied`, `hallways`, `circle` or `hexagon`), particle count and noise in `src/config.py`.

## Code

| File | What it does |
|---|---|
| `src/main.py` | Runs the demo and logs errors |
| `src/particle_filter.py` | Motion update, weighting and resampling |
| `src/lidar.py` | Ray casting for the robot and all particles |
| `src/maps.py`, `src/path.py` | Maps, waypoints and path following |
| `src/config.py` | Settings |

## Team

Final project for Caltech ME/CS/EE 133b, March 2026, by Donavan Borges, Jabri Garcia-Jimenez and Dami Kim.
