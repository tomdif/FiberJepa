# Can the point of contact follow the object?

The [full first-search replay](../candidates/README.md) found that 249 of 252 failed candidate sets involved large turns. Even a perfect decision on those sets could not solve those goals in 25 moves without replanning. The original geometric proposals connect a pair of points on the object by a straight segment. For a half turn the line passes through its center and loses leverage.

## Replace the chord with a curve

Use the same learned estimates of center, orientation and scale that the interaction model receives. Choose a point relative to the measured center. Rotate this offset while moving the center to the target. For a rigid turn the center can also follow an arc about the transformation's fixed point. A numerically stable sine ratio gives the center at any fraction of this rotation.

Sample six segments along the resulting contact path with two segments at entry and exit. Vary the angular speed, offset direction and contact radius. Some variants include the other direction of rotation, gradual sliding, or an approach and exit that can skirt the object. Allocate time in proportion to the predicted control distance, with variation between contact and free motion. Keep the contribution of unobserved actuator components. Project into the same bounded fiber as the base action plan. The policy sees no simulator geometry, identifier, commands used to construct the goal or grade.

Keep the direct plan and the possible previous suffix. Replace up to 63 of the other programmed options, keeping all 64 learned options and the 641-forecast budget. Apply the same rule at every horizon, including retries. Keep the [selected pose score](../uncertainty/README.md) and clocks unchanged. The earlier first-search diagnostics used ordinary Unified and are motivation only.

## Development only

Compare the [12 settings](../../../fiber/swept.py), including unchanged search, on the 128 archive and 256 generated practice tasks, both camera rates, and all three fixed fits. Keep all 27,648 trials and verify each by simulator replay. Repeat the earlier selected score as a control and compare the exact first-hit times. Use CPU, two threads and batch size 16. Score two points for success by 25, one by 50 and four by 90. Count the archive attempts twice to give both sources equal weight. Select one common setting by highest points, then lower similarly weighted cost charging 90 for a miss, then name. Include all gains and losses. Selecting a variant here does not change the independent studies.
