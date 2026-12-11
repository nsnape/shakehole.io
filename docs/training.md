# Model provenance and training ideas

## Current detector

The app ships two pretrained OpenCV Haar cascade XMLs, run independently with `detectMultiScale`. `detection.py` maps `cascade_8_s12_pos733.xml` to **large** and `cascade_8_s19_pos600.xml` to **small**. They were trained against Google Static Maps imagery at zoom 18. The XMLs are usable model artifacts, not a reproducible training dataset or recipe. Neither tuning inference parameters nor saving a set retrains them.

There is no accuracy benchmark yet. Imagery sources and zoom can change what the detector sees, even over identical coordinates. Treat alternative imagery and zoom levels as unvalidated rather than inferring accuracy from how good the basemap looks.

## Proposed labeling workflow (not implemented)

- **True positives:** Confirm detections, but also let a reviewer mark known shakeholes independently, including missed features. Detector-selected positives alone bias the dataset toward what the current model already finds. Permissive detection can surface borderline proposals but is not an independent source. Don't treat all existing saved sets as verified positives.
- **Negatives:** Explicitly flag false detections such as trees and shadows as hard negatives; ordinary deletion is not a training label. Also collect representative background across terrain, imagery conditions and locations from areas reviewed for shakeholes. Never treat "the detector didn't fire" as proof a patch is empty.
- **Uncertain or context-dependent cases:** Record the verdict separately from its evidence (crop, surrounding imagery, field knowledge or terrain data). A field-confirmed negative that looks identical in a tight crop isn't unknown on the ground, but can be excluded from a crop-only dataset and retained for review or a context-aware experiment. Leave genuinely unresolved cases out of supervised exports.
- **Capture:** If the source terms permit storing and using imagery for training, save the actual crop at label time rather than silently refetching changed imagery later. Keep the candidate box within the crop, provider, zoom, model/settings, label source, and optional reason. Start with compressed local crops and measure their size and quality before storing larger context for every sample. Do not commit keys, personal field notes or imagery datasets by default.

## Experiment sequence

Start with dataset export and offline experiments, not automatic retraining in the serving process. Compare the current cascades against a patch classifier used as a second-stage filter to reject lookalikes. A filter cannot recover detections the proposal stage never generated; better recall needs broader proposals or a different detector. To test terrain context, compare tight crops with a wider aligned view and, where useful, a suitably resolved elevation/slope layer. Don't hard-code rules like rejecting every candidate near a cliff.

Hold out entire geographic areas (including nearby crops from the same location) to avoid leakage. Use independently reviewed areas to measure missed shakeholes and false alarms; compare by provider and size class before replacing the bundled baseline.
