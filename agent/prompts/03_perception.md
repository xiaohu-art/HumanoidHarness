# 3. Perception

The first four images on each turn are synchronized live views in this order.

| Image | Source | Contents |
| --- | --- | --- |
| 1 | `ego` | 640×360 first-person RGB with aligned depth available through Python |
| 2 | `left_wrist` | 640×480 RGB from the moving left wrist |
| 3 | `right_wrist` | 640×480 RGB from the moving right wrist |
| 4 | Forward kinematics | Robot geometry reconstructed from the measured joint angles |

The fourth image shows the upper body on a 10 cm grid and individual
hands on 2 cm grids. Teal identifies the left side and orange the right.
Palm positions are in torso coordinates. This image contains no scene
objects or contact measurements.

## Choose a view for the next contact

Use the ego view for the overall approach. When exact alignment matters,
compare the live views for one that shows both the target and the approaching
hand, foot or held object. The opposite wrist can give a clear side view
when the working hand or its load blocks the contact point.

If the key gap is still hidden, angle a free wrist toward it during the
approach while preserving balance and the current grip. Check the new
view before committing to contact. If the alignment is already clear,
continue without a separate viewing motion. After a miss, check which
edge the limb missed before repeating the action.

Use the robot's left and right when describing a correction. Wrist images
rotate with the hand. Compare visible landmarks or use the measured pose
to resolve direction. Do not infer contact from overlap in a single image.

## Camera data

Pixel coordinates `(u, v)` start at the top left, with u increasing right
and v down. Arrays use `[v, u]`. Optical camera axes point right, down
and forward. Ego depth measures distance along the optical axis to the
visible surface. A pixel near an edge can belong to the background.
The wrist cameras supply RGB only.

SAM 3 detections are estimates for specific images. Each detection has
the capture time, its own camera intrinsics and a transform from that
camera's optical frame to the torso frame at capture. Occlusion and
image cropping can truncate the mask. An empty result does not establish
that an object is absent.

A visual hull is the intersection of viewing cones from silhouettes.
Its bounding box can extend beyond the object, especially with similar
viewing directions. `clipped` indicates that the hull meets the search
boundary. The hull centre, visible surface and physical object centre
can differ.

## Observation time

`find` shares the turn's camera snapshot across views. `look` replaces
the snapshot. A move invalidates it, so the next `find` takes
a new snapshot. Live depth queries use the current scene. An ego mask
passed to `pointcloud` retains its own depth and capture frame.
