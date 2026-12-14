# Verifly

Verifly is a Windows Python face-authentication demo. It uses a webcam and OpenCV to enroll an administrator, authenticate a live person against enrolled images, classify one stored image, and evaluate authentication accuracy under Gaussian noise.

This is a binary authentication prototype: it determines whether a person matches the enrolled admin, not the identity of a named person. It does not support fingerprints or provide a real-world security guarantee.

## Features

- Live webcam authentication through a camera preview
- Password-protected admin enrollment using 20 photos
- Recursive use of every supported image under `admin/`
- Single-image classification from the command line
- Held-out batch evaluation with clean and Gaussian-noise conditions
- Accuracy, error rate, false-accept rate, false-reject rate, and no-face count
- Git protection for sensitive source and generated evaluation data

## Current settings

- **LBPH distance threshold:** `65.0`
- **Acceptance accuracy:** strictly greater than `70%`
- **Live stability:** five consecutive matching or non-matching frames
- **Admin enrollment photos:** 20
- **Minimum evaluation images per class:** 20
- **Gaussian standard deviations:** low `5`, medium `15`, high `30`

LBPH distance is a similarity score, not a percentage or confidence score. Lower distances are more similar under this recognizer. A detected face with distance `<= 65.0` is classified as the enrolled admin.

## Requirements

- Windows
- Python 3.12
- A webcam for live verification and enrollment
- `opencv-contrib-python`
- `numpy`

Install dependencies:

```powershell
py -3.12 -m pip install -r requirements.txt
```

## Run the application

From the project directory:

```powershell
py -3.12 verifly.py
```

With no options, the application asks:

```text
Add Admin? (y/n):
```

### Enroll an admin

Enter `y`, then provide the password:

```text
1234
```

The camera preview opens. Press **Space** once for each photo, for a total of 20 photos. Press **Esc** to cancel.

The photos are saved in a timestamped session under `admin/`. The live app exits without opening a website after enrollment completes.

### Authenticate live

Enter `n` at the startup prompt. The camera preview opens and no verification photo is saved.

The application waits for:

- a detected face;
- five consecutive frames with the same verdict; and
- a final authenticated-admin or not-authenticated decision.

Press **Esc** to cancel.

A match opens the dashboard page. A non-match opens the home page.

All supported image files recursively discovered under `admin/` participate in recognition. All existing admin sessions are used together.

## Classify one image

Compare one stored image against the enrolled admin images:

```powershell
py -3.12 verifly.py --image "C:\path\to\image.jpg"
```

Example output:

```text
Authenticated admin (LBPH distance: 52.80)
```

or:

```text
Not authenticated (LBPH distance: 70.25)
```

This mode gives one image-level classification. It does not calculate accuracy, estimate confidence, add the image to `admin/`, or establish real-world security reliability.

## Evaluate a test dataset

The evaluation workflow requires separate held-out genuine and impostor images. Do not use the project-root `admin/` training photos as held-out test photos.

### Prepare the image folders

Place at least 20 fresh, consenting held-out admin images here:

```text
notebooks/data/source/admin/
```

Place at least 20 consenting non-admin or impostor images here:

```text
notebooks/data/source/impostor/
```

Supported extensions are:

```text
.jpg
.jpeg
.png
.bmp
.webp
```

These are sensitive biometric data. The repository's `notebooks/data/.gitignore` excludes source images and generated evaluation runs.

### Generate and evaluate variants

Open [notebooks/evaluate_authentication.ipynb](notebooks/evaluate_authentication.ipynb), select the Python 3.12 environment that has the required packages, and choose:

```text
Restart Kernel and Run All
```

The notebook:

1. Verifies both held-out folders contain at least 20 readable images.
2. Checks for overlap with enrollment images.
3. Copies source images into a timestamped clean condition.
4. Creates low, medium, and high Gaussian-noise copies.
5. Leaves every source image unchanged.
6. Prints the command for CLI batch evaluation.

A generated run contains:

```text
<evaluation_run>/clean/admin/
<evaluation_run>/clean/impostor/
<evaluation_run>/gaussian_low/admin/
<evaluation_run>/gaussian_low/impostor/
<evaluation_run>/gaussian_medium/admin/
<evaluation_run>/gaussian_medium/impostor/
<evaluation_run>/gaussian_high/admin/
<evaluation_run>/gaussian_high/impostor/
```

Run the generated batch:

```powershell
py -3.12 verifly.py --evaluate "C:\Users\eyado\VsCodeProjects\verifly\notebooks\data\evaluation_run_..."
```

If `verifly.py` is changed while a notebook kernel is already running, restart the kernel before running the evaluation again. Otherwise, Python may continue using the previously imported module.

## Evaluation metrics

Each condition is evaluated independently.

### Accuracy

```text
(correct admin decisions + correct impostor decisions) / all test images
```

### Error rate

```text
1 - accuracy
```

### False-accept rate

```text
false accepts / impostor images
```

A false accept occurs when an impostor image is classified as the admin.

### False-reject rate

```text
false rejects / genuine admin images
```

A false reject occurs when a genuine admin image is classified as not authenticated or has no detectable face.

### No-face count

No-face count is the number of test images in which the Haar face detector could not locate a face.

For admin images:

- a match is correct;
- a non-match or no detected face is a false reject.

For impostor images:

- a non-match is correct;
- a match is a false accept;
- no detected face is a correct rejection.

### 70% acceptance gate

A condition passes only if accuracy is **strictly greater than 70%**.

Exactly `70.0%` does not pass. A passing condition still does not prove real security effectiveness.

## Project structure

```text
verifly.py                 Live app and image/batch evaluation CLI
requirements.txt           Python dependencies
admin/                     Admin enrollment sessions
notebooks/
  evaluate_authentication.ipynb
  README.md
  data/
    source/
      admin/               Held-out genuine admin images
      impostor/            Held-out non-admin test images
    evaluation_run_*/      Generated clean/noisy evaluation data
tests/                     Local code tests
```

## Troubleshooting

### `python` is not recognized

Use the Windows Python launcher:

```powershell
py -3.12 verifly.py
```

If `py` is unavailable, use the full selected Python executable or VS Code's **Python: Select Interpreter** command.

### `No module named cv2`

Install dependencies:

```powershell
py -3.12 -m pip install -r requirements.txt
```

### The camera does not open

- Close other applications that may be using the webcam.
- Check Windows camera privacy permissions.
- Verify that OpenCV can access camera index `0`.
- Press `Esc` to cancel the preview.

### No face is detected

- Face the camera directly.
- Improve lighting.
- Move closer to the camera.
- Remove obstructions from the face.

### The evaluation reports incomplete data

The batch evaluator requires at least 20 images in both the admin and impostor folders for every evaluated condition. Add fresh held-out images and rerun the notebook.

### Notebook output does not match the current code

Restart the notebook kernel and run all cells. This ensures the notebook imports the current version of `verifly.py`.

## Privacy and limitations

Face data is biometric and sensitive. Obtain permission before capturing or adding a person's images, store the folders locally, and do not commit them to source control.

LBPH and Haar cascades are suitable for learning and controlled evaluation, but they do not provide modern production-grade face verification or reliable identity security. Results depend on camera quality, lighting, face detection, enrollment diversity, and the held-out test set.
