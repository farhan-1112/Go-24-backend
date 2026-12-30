# Model Card — Go-24 Civic Vision Classifier (`v0.3.0-mobilenetv2_logreg`)

> **Advisory Notice:** Non-binding advisory category signal (`pothole`, `garbage`, `other`). Severity stays `pending` for officer assignment.

- **Backbone:** `MobileNetV2-12` (`Apache-2.0`, SHA-256 `c0c3f76d93fa3fd6...`) + `mobilenetv2_logreg` head
- **ONNX SHA-256:** `0e3d77cccfaf2394da19b03bd57763cfcc433509e54cf91c31ebbbbd9de2108e` | **File Size:** `8.46 MB`
- **Numerical Parity (`50` images):** max abs diff = `1.91e-06`
- **Test Macro-F1 (3-class):** `0.9099` (95% CI: `[0.8581, 0.9584]`) | **Unrelated Rejection:** `0.95`
- **Controlled 2-vCPU Latency (1600px JPEG):** single p50/p95=`31.59/48.23 ms`, 2-concurrent p50/p95=`30.79/46.54 ms` | **RSS:** `327.47 MB`