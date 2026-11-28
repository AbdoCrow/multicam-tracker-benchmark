# Recording and annotating a custody session

Use one session ID for all cameras recording the same take. Assign each participating person and physical prop an anonymous ground-truth ID. Keep the prop log with the annotations. Film a common synchronization signal, measure any clock offset and enter it in seconds in the camera manifest. A positive offset moves that camera's first frame later on the shared clock.

1. Film two rooms with a blind passage. Measure travel windows from separate calibration walks in both directions. For overlapping views, identify the overlapping pair and optionally supply a pixel-to-floor homography in metres for each camera.
2. Film one scene for commissioning, then collect separate development and held-out sessions. Target 30 verifiable transfers and 30 negative or ambiguous interactions across held-out sessions. Vary the people, props, clothing, route, lighting and distractors. Keep synchronized views together when splitting.
3. Include a visible carry, identical items with only one moved, a concealed carry followed by visible placement, stationary occlusion, reaching without pickup, a competing entrant, and a carrier who leaves without a visible placement.
4. In CVAT, draw visible person and object tracks. Use the detector's canonical class label and a track attribute named `global_id` on each track. Reuse that value for the same physical entity in every camera. Mark objects outside while fully invisible. Export each camera as CVAT for video XML. Use the video FPS in the manifest.
5. Add the event sidecar below. Event times are seconds on the synchronized session clock. Anchor boundaries are original, zero-based source frames. A recovery window allows time for track confirmation after the item reappears. Define negative windows at the destination where a false transfer would complete.
6. Have a second annotator review held-out IDs, occlusion intervals, carriers and timestamps. Record completed transfers only where the team can establish the physical item and carrier. For unresolved scenes, use an ambiguous interval, or mark the chain `verifiable: false`.

```json
{
  "exhaustive_classes": ["person", "laptop", "bottle"],
  "events": [
    {"type":"PICKED_UP","camera":"roomA","start":2.2,"end":2.2,"person":"p1","object":"laptop1"},
    {"type":"PLACED","camera":"roomB","start":14.7,"end":14.7,"person":"p1","object":"laptop1"}
  ],
  "chains": [
    {"source":"roomA","destination":"roomB","pickup":2.2,"placement":14.7,"person":"p1","object":"laptop1","verifiable":true}
  ],
  "anchors": [
    {"camera":"roomA","object":"bottle1","before_start":30,"before":45,"after":75,"after_end":90}
  ],
  "negative_intervals": [{"camera":"roomB","start":20.0,"end":25.0}],
  "ambiguous_intervals": [{"camera":"roomB","start":31.0,"end":36.0}]
}
```

The staged importer interpolates visible CVAT box keyframes. Set `labeled_frames` in the sidecar when only selected source frames have exhaustive box annotations. Its rows have `camera` and `frame`. Use `event_windows` with `camera`, `start`, and `end` for partially labeled event timelines. Review all frames inside each declared scoring window. Prediction code never receives the annotation sidecar.
