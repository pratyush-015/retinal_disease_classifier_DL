# Retinal Disease Classification Using Deep Learning

**Category 10 · Application-Oriented and Mini-Project · Topic 62**

A trained residual CNN assigns a retinal optical coherence tomography (OCT) B-scan to one of four benchmark classes. The browser app runs the model locally, shows all four calibrated scores, and displays a class activation map. Both the model and inference runtime ship with the project. No API key, GPU, training step or paid subscription is needed to try it.

![Retinal OCT demo displaying the predicted class, score distribution and activation overlay](media/demo.png)

## Run the demo

Extract the submission ZIP. Open a terminal in the folder containing this README and run the following using Python 3.

~~~shell
python -m http.server 8000 --bind 127.0.0.1 --directory docs
~~~

On Windows, use `py` in place of `python` if needed. Visit **http://127.0.0.1:8000/** in a modern browser. Keep the terminal open. The page uses a local HTTP server to load the model and WebAssembly files.

1. Select **CNV**, then **Activation map**, to compare the input with the relative contribution overlay.
2. Select **Drusen** to see a genuine error. The reference label is drusen and this validation example is predicted as normal. Examples are the first validation image in each class.
3. Open **Benchmark** to see the confusion matrix and baseline comparison. **Choose scan** accepts a grayscale PNG or JPEG OCT B-scan up to 8 MiB. The browser performs inference locally. Use de-identified images.

## Assignment and Overleaf

The assignment ZIP includes the source, fitted weights, test predictions, web demo and three-page IEEE conference report. The PDF is in `report/Retinal_OCT_IEEE_Report.pdf`. To edit it on Overleaf, select **New project → Existing project (.zip)** and import `report/Retinal_OCT_Overleaf.zip`. Use `main.tex` as the main document and `pdfLaTeX` as the compiler. The source includes the IEEEtran conference class, references and all figures. The source was compiled with pdfLaTeX and the PDF page count was checked. The author block uses Pratyush Deoghare, Department of Electrical Engineering, NIT Silchar. Edit the three commands above the document body if your submission requires a roll number, co-authors or a different affiliation. Recompile before downloading the final PDF.

## Results you can reproduce

| Model | Official test images | Accuracy | Macro F1 | Macro one-vs-rest ROC-AUC |
|---|---:|---:|---:|---:|
| Grid features + logistic regression | 1,000 | 58.5% | 0.567 | 0.825 |
| Residual CNN + temperature scaling | 1,000 | **84.6%** | **0.845** | **0.970** |

The 83,768-parameter PyTorch network was trained from random initialization on 16,000 distinct 64 × 64 images (4,000 per class). The sampler reserves 1,200 separate images to rank checkpoints and another 1,200 to fit one temperature. It excludes pixel groups with conflicting development labels and prevents exact duplicates within and across these three cohorts. The best checkpoint was epoch 13 of 14. The temperature of 1.188 changes score sharpness while preserving the top class.

The official test set contains 250 images per class. No test row matched a selected development image exactly. Removing 25 repeated test rows gives 84.4% accuracy on 975 unique images. The benchmark lacks patient identifiers, so image hashes cannot establish patient-level independence. These results describe a balanced research benchmark. The model has no clinical validation or reliable mechanism for identifying arbitrary non-OCT inputs.

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| CNV (choroidal neovascularization) | 0.742 | 0.944 | 0.831 |
| DME (diabetic macular edema) | 0.875 | 0.920 | 0.897 |
| Drusen | 0.858 | 0.700 | 0.771 |
| Normal | 0.953 | 0.820 | 0.882 |

## Publish a free demo

**GitHub Pages.** Create a public repository and upload the extracted project, keeping `docs/` at the repository root. Under **Settings → Pages**, select **Deploy from a branch**, choose your branch and the **/docs** folder, then save. The generated Pages URL runs the complete classifier. The site uses relative paths and bundles its ONNX graph and runtime. [GitHub Pages documentation](https://docs.github.com/en/pages/getting-started-with-github-pages/what-is-github-pages)

**Hugging Face Static Spaces.** Create a Space with the **Static HTML** SDK. Upload the *contents* of `docs/` to its root, preserving `vendor/`, `examples/` and the supplied static-SDK README. Open the Space after the upload finishes. Static hosting runs inference in the visitor's browser. [Static Spaces documentation](https://huggingface.co/docs/hub/spaces-sdks-static)

## Use the Python API

Use Python 3.12 for the pinned environment. From the project root run:

~~~shell
python -m venv .venv
~~~

Activate with `.venv\Scripts\activate` in Windows Command Prompt, or `source .venv/bin/activate` on macOS/Linux. Then run:

~~~shell
python -m pip install -r requirements.txt
python -m uvicorn app:app --host 127.0.0.1 --port 7860
~~~

Open **http://127.0.0.1:7860/** for the same browser UI or **http://127.0.0.1:7860/docs** for API documentation. In a second terminal, send raw image bytes:

~~~shell
curl -X POST http://127.0.0.1:7860/api/predict -H "Content-Type: image/png" --data-binary "@docs/examples/cnv.png"
~~~

Windows PowerShell users can call `curl.exe` with those arguments. The response contains `prediction`, the expanded class name, `scores`, `input_size`, and two PNG data URLs (`input_preview` and `activation_overlay`). `GET /health` returns readiness and `GET /api/benchmark` returns the metrics. API requests send the scan to the server; the handler processes the bytes in memory. The static UI processes its selected file on the device. Browser and Python image resizing may differ for images that are not already 64 × 64.

An optional container uses the same API entry point:

~~~shell
docker build -t retinal-oct .
docker run --rm -p 7860:7860 retinal-oct
~~~

## Reproduce the experiment

The app already contains trained weights. To rerun the research pipeline, use Python 3.12 and an activated virtual environment from the project root. On Linux/Windows, the first command selects the CPU build of PyTorch. On macOS, install the training requirements directly.

~~~shell
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-train.txt
python -m retina.data
python -m retina.train
python -m retina.evaluate
python -m retina.publish
python -m retina.figures
python -m unittest discover -s tests -v
~~~

The official archive downloads to `data/octmnist_64.npz` (approximately 312 MB) and its published checksum is verified. Training defaults to CPU, four threads, batch size 128, 14 epochs and seed 62. The default commands replace the corresponding model, metrics, static assets and figures in this working copy. To preserve the delivered results, retrain in a separate extracted copy. Numerical results may vary across platforms or library builds. After a different run, update the prose and tables in the LaTeX paper before submitting it. Running the offline regression tests alone requires only `requirements.txt` and the bundled files.

| Path | Contents |
|---|---|
| `retina/data.py`, `train.py`, `model.py` (under `retina/`) | Data verification, deduplication, sampling, optimization and network architecture |
| `retina/evaluate.py` | Matched logistic regression, calibration, split audit, per-class metrics, PyTorch/ONNX parity |
| `retina/inference.py`, `app.py` | Image validation, preprocessing, inference, overlay and HTTP endpoints |
| `artifacts/` | PyTorch checkpoint, ONNX graph, configuration, training history and exact partition indices |
| `results/` | Aggregate metrics, duplicate audit and all 1,000 row-level predictions |
| `docs/` | Complete portable static deployment with local inference runtime and four real example scans |
| `report/` | Compiled paper, Overleaf import, LaTeX source and reproducible figures |
| `tests/` | Checks on saved predictions, exported files, image handling and the live HTTP service |

## Explain it in a project interview

- **Why a CNN?** The baseline summarizes fixed 8 × 8 cells using brightness, contrast and gradients. The CNN learns filters jointly with the class objective. On the same splits this increased accuracy by 26.1 percentage points.
- **Why separate selection and calibration?** One set decides which epoch to keep. The other fits score sharpness after the weights are frozen. Test data serve neither role.
- **How does the heatmap work?** The last convolution outputs one 8 × 8 map per class. Its spatial mean is the class logit. The overlay displays the relative contribution across the winning map. It has no lesion-level ground truth.
- **What failed?** Drusen recall was 70.0%. Of 250 drusen images, 59 were predicted as CNV. In test row 16, the incorrect CNV prediction had a calibrated score of 95.1%.
- **What would you test next?** Use patient IDs for group-level splitting, then compare multiple resolutions on the same patients and validate on another site. Hashing removes exact copies but cannot identify neighboring slices from a shared patient.

**Résumé wording:** Built and evaluated a four-class retinal OCT classifier on 16,000 unique scans, achieving 84.6% accuracy and 0.845 macro F1 on 1,000 held-out images. Exported the PyTorch CNN to ONNX for browser-based inference with class activation maps.

## Attribution

The example images and image-based figures derive from the Kermany retinal OCT dataset as processed by Yang et al. for OCTMNIST 64. OCTMNIST is licensed under CC BY 4.0. Examples are re-encoded as PNG. Display enlargement, colormaps and model-generated overlays are adaptations. The complete raw dataset is available from the official release. [Dataset release](https://doi.org/10.5281/zenodo.10519652) · [Original study](https://doi.org/10.1016/j.cell.2018.02.010) · [MedMNIST paper](https://doi.org/10.1038/s41597-022-01721-8) · [Image license](https://creativecommons.org/licenses/by/4.0/)

ONNX Runtime Web 1.23.2 is redistributed with its MIT license and third-party notices in `docs/vendor/`. The unmodified IEEEtran class retains its upstream LPPL notice in `report/IEEEtran.cls`. [ONNX Runtime Web deployment](https://onnxruntime.ai/docs/tutorials/web/deploy.html) · [IEEE conference template](https://www.overleaf.com/latex/templates/ieee-conference-template/grfzhhncsfqn)
