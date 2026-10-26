# Navigation Decision / Fallback Reference

The navigation work defines a reference interface between the learned VLA
control path and the localization-based navigation path.

The proposed priority is:

1. Use a valid VLA output as the primary control/navigation source.
2. If a usable VLA navigation output is unavailable, use the perception
   pipeline to reacquire the requested object with Grounding DINO.
3. Convert the detected object's RGB-D observation into a map-frame target
   using the target-localization pipeline.
4. Validate the resulting navigation goal.
5. Apply stand-off distance so the robot approaches the target without
   attempting to occupy the target's exact location.
6. Forward the selected goal to the ROS2/Nav2 interface.
7. If neither source produces a valid goal, issue no navigation goal and
   remain stopped.

The VLA and localization outputs are not averaged together. The decision
layer selects one valid source.

## Project status

Target localization, coordinate-frame conversion, goal validation, and the
navigation decision interface are implemented as hardware-independent
reference components.

Physical Nav2 integration and tuning were not completed during this phase
of the project because the team pivoted away from the navigation work due
to the remaining project timeline. The ROS2 adapter is therefore retained
as a reference interface for future integration and should not be treated
as a hardware-validated deployment.
