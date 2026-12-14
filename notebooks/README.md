# Face authentication evaluation

The webcam app remains unchanged when run with no options. The command-line
image modes are:

```powershell
py -3.12 verifly.py --image "C:\path\to\face.jpg"
py -3.12 verifly.py --evaluate "notebooks\data\evaluation_run_YYYYMMDD_HHMMSS"
```

`--image` classifies one image against the enrollment images in `admin/`. It
does not calculate an accuracy score or add that image to the enrollment set.

## Prepare evaluation images

The notebook expects **held-out** images that were not used for enrollment:

```text
notebooks/
  data/
    source/
      admin/       # fresh photos of the enrolled admin
      impostor/    # photos of consenting non-admin volunteers
```

Keep the existing `admin/` folder at the project root for enrollment/training.
Do not copy those same source photos into the held-out test folders. The
notebook creates a new, timestamped evaluation folder with clean copies and
low/medium/high Gaussian-noise variants. It never changes the source images.

The evaluator requires at least 20 held-out images in **each** class for every
condition. A condition passes only when ordinary accuracy is strictly greater
than 70%; it also reports overall error rate, false-accept and false-reject
rates, and sample counts. Missing or insufficient data is an incomplete
evaluation, not a pass.

Face images are sensitive biometric data. Keep them local and obtain permission
from everyone represented in the evaluation images. The reported results
describe only this dataset and are not a security guarantee.
