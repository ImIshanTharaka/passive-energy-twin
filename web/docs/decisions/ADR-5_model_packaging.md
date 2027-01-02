# ADR-5: Models are packed into the container and checked at start

**Status:** accepted, 31 December 2026

**Situation.** The two models are small files (1.3 and 4.3 MB) already in git with a registry (`surrogate/outputs/models/registry.json`) that records their SHA-256 fingerprints and the library versions. They are pickle files, a Python format that can run code when opened and depends on library versions.

**Decision.** Copy the registry and both model files into the container when it is built. Install exactly the library versions in the registry. The tool refuses to start if a fingerprint differs. `/health` reports the model version.

**Rejected**
- *A model server or registry service* (for example MLflow or TensorFlow Serving). Made for many models that change often. Here two models are final.
- *Downloading the models at start.* Adds a way to fail and to be tampered with.
- *Converting to ONNX* (a neutral model format). Safer and possibly smaller, but predictions could change in the last digits and every test of Phases 3 and 4 would need repeating.

**Consequences**
- (+) One version number of the container fixes code, models and prices together.
- (+) Only our own, fingerprint-checked pickle files are ever opened. Users cannot upload a model.
- (−) A new model means a new container.
- PyTorch is installed as the processor-only build of the same version, and XGBoost as `xgboost-cpu`, because the normal Linux packages bring several GB of graphics-card files. LightGBM stays: the surrogate code imports it for its start-up order.
- (−) Predictions on the Mac and in the Linux container can differ in the last digits, so "same answers" is tested inside one container.
