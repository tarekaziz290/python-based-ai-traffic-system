### AI-Based Dynamic Traffic Control

This prototype demonstrates how multi-layer sensing, priority scheduling, and reinforcement learning can cooperate to optimize signal timing while enforcing strict safety guarantees. The system focuses on four pillars:

1. **Sensor fusion** – Audio siren recognition (MFCC + SVM), LiDAR vehicle tracking (Kalman filter), pedestrian pressure mats, and Faster R‑CNN object classification feed the controller with dense context.
2. **Priority reasoning** – Highways, transit corridors, emergency responders, and special-event zones outrank regular traffic. The controller can override static plans when low-density approaches waste green time.
3. **AI optimization core** – A lightweight multi-agent RL loop learns green allocations with the reward `R = -0.7·Delay - 0.2·Stops + 0.1·FuelEfficiency`, while deterministic formulas (green time, platoon spacing, TTC, lane activation) keep actions safe and explainable.
4. **Actuation & alerts** – Dynamic lane allocation, pedestrian hold times, and reckless-driver warnings keep the network safe whenever overrides occur.

#### Repository layout

```
README.md
run_demo.py                # Entry point for Monte‑Carlo style evaluation
models/
    __init__.py
    object_classifier.py   # Faster R‑CNN style classification stub
sensors/
    __init__.py
    audio.py               # MFCC + siren E_score calculation
    lidar.py               # Kalman vehicle tracker
    pedestrian.py          # Pressure sensor logic
control/
    __init__.py
    priority.py            # Priority tables, green-time math
    rl_agent.py            # Multi-agent RL controller
    alert_system.py        # Warning logic against red-light violations
simulation/
    __init__.py
    environment.py         # Glue code that ties everything together
```

#### Running the demo

```
python run_demo.py --steps 30 --seed 7
```

The script will synthesize random traffic, pedestrian, and emergency events, run them through the optimization stack, and print KPI summaries (delay, stops, fuel, pedestrian safety window, alerts triggered, etc.).

#### Feeding real SUMO/TraCI data

1. Install SUMO so that the `traci` Python module is available.
2. Define your intersections/lanes in a JSON file (example below) so the RL agent knows which controlled approaches exist.
3. Map SUMO lane IDs to priorities and signal phases so the bridge can translate controller decisions into `traci` calls.

Example `lane_config.json`:

```
{
  "intersections": [
    {
      "id": "TLS0",
      "lanes": [
        {"id": "edge_0_0", "priority": "HIGHWAY"},
        {"id": "edge_1_0", "priority": "CITY", "tram_present": true}
      ]
    }
  ]
}
```

Sample command (headless):

```
python run_demo.py \
  --lane-config lane_config.json \
  --sumo-config nets/city.sumocfg \
  --sumo-binary sumo \
  --sumo-step 0.5 \
  --lane-priority-map edge_0_0:HIGHWAY,edge_1_0:CITY \
  --phase-map TLS0:edge_0_0:0,TLS0:edge_1_0:2 \
  --crosswalk-widths TLS0:9
```

Add `--use-gui` to drive `sumo-gui` for visual validation. The new `integration/TraCIBridge` layer handles connection lifecycle, lane sensing, pedestrian pressure estimation, and phase actuation, while the rest of the stack (priority logic, RL agent, safety monitors) stays unchanged.

#### Extending the prototype

- Hook real SUMO/TraCI traffic feeds into `TrafficEnvironment.step`.
- Replace the Faster R‑CNN stub with an actual detector (PyTorch `torchvision.models.detection.fasterrcnn_resnet50_fpn`).
- Connect audio sensors (e.g., Raspberry Pi microphones) to `AudioDetector.detect_siren`.
- Feed LiDAR point clouds into `LidarTracker` to keep continuous state over hundreds of objects.
- Log every decision and metric to a time-series database for field diagnostics.

# python-based-ai-traffic-system
