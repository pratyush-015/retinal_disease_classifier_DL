---
title: Retinal OCT Classifier
sdk: static
app_file: index.html
---
# Retinal OCT classifier

Educational, four-class image classifier. Open the Classifier or Benchmark tab. Inference runs on the device through ONNX Runtime Web. A local web server or an HTTPS static host can serve these files as-is.

The four example PNGs reproduce the first validation image in each class from OCTMNIST 64 (indices CNV 1, DME 5, Drusen 11, Normal 0). The source is the Kermany retinal OCT dataset, preprocessed by Yang et al. for MedMNIST, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Dataset release](https://doi.org/10.5281/zenodo.10519652). The interface enlarges these images and generates activation overlays. The ONNX Runtime Web distribution is from Microsoft, version 1.23.2. Its license and third-party notices are in vendor/.
