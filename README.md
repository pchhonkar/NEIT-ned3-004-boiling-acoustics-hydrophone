# NEIT: Datamerge ned3-004 (Boiling Acoustics – Hydrophone)

This repository merges **bubble images** with **acoustic** and **heat flux** data from the ned3-004 pool boiling dataset, producing a single table ready for machine learning.

---

## What Does This Do?

We have three types of data from the same experiment:

| Data type      | Source                        | How it’s timed                              |
|----------------|-------------------------------|---------------------------------------------|
| Bubble images  | Phantom camera (200 fps)      | Frame index in filename (e.g., `Boiling-32-00000.tif`) |
| Sound (acoustics) | Hydrophone (~2 kHz)       | Time in seconds in `sound_heat_flux.csv`    |
| Heat flux      | Temperature-derived           | Already aligned to acoustic time in CSV     |

Images are stored as frames. Sound and heat flux are already aligned in the CSV. Our script aligns images to the acoustic/heat-flux timeline and writes one row per image with its corresponding sound and heat flux.

---

## How We Merge the Data

### 1. Image timestamps (frames → seconds)

- Images are named `Boiling-32-NNNNN.tif`, where the number is the **frame index**.
- From `videoInfo.txt` we read the frame rate (200 fps).
- Each frame is converted to time in seconds:  
  **`timestamp = frame_index ÷ fps`**  
  Example: frame 100 → `100 ÷ 200 = 0.5` seconds.

### 2. Acoustic and heat flux

- These come from `sound_heat_flux.csv`.
- Each row has: `time`, `sound`, and `heat flux`.
- Heat flux is already interpolated to the acoustic time marks (per dataset README), so **sound and heat flux are aligned** within the CSV.

### 3. Matching images to acoustic/heat flux

- For each image, we compute its timestamp as above.
- We match that timestamp to the CSV rows and take the corresponding sound and heat flux.
- Because acoustic data is sampled much faster than the video, we use a **time window**:
  - Window: frame timestamp ± half the frame period.
  - For each frame, we average the `sound` and `heat flux` over all CSV rows whose `time` falls in that window.

This gives one row per image with smoothed acoustic and heat flux values.

---

## What We Assume

1. **Shared time zero**  
   Frame 0 and acoustic `time = 0` refer to the same moment. We assume both recording systems share the same trigger.

2. **Frame numbering**  
   Frame indices in the filenames increase monotonically and start at 0.

3. **Constant frame rate**  
   The camera runs at the stated 200 fps with no drops or gaps.

These assumptions are standard for this type of setup, but the dataset does not explicitly confirm them.

---

## Output

The script writes `synchronized_multimodal_data.csv` with:

| Column       | Description                             |
|-------------|-----------------------------------------|
| `image_path`| Full path to the image file             |
| `frame_idx` | Frame number                            |
| `timestamp_s` | Time in seconds from trigger          |
| `sound`     | Acoustic value (a.u.) for that frame    |
| `heat_flux` | Heat flux (W/cm²) for that frame        |

---

## How to Run

### 1. Install dependencies

```bash
pip install pandas numpy
```

### 2. Run the script

From the repo root:

```bash
python synchronize_ned3_multimodal.py
```

Default paths expect the ned3-004 data at:

`Data/doi_10_5061_dryad_q573n5tvq__v20250613/ned3-004_BoilingAcousticsHydrophone/`

Use options to override paths:

```bash
python synchronize_ned3_multimodal.py --base-dir /path/to/ned3-004_BoilingAcousticsHydrophone --output my_output.csv
```

To use nearest-neighbor matching instead of windowed averaging:

```bash
python synchronize_ned3_multimodal.py --no-windowing
```

---

## Dataset

Data source: [Dryad – Nonintrusive heat flux quantification using acoustic emissions during pool boiling](https://doi.org/10.5061/dryad.q573n5tvq)

Used for the SeqReg framework for sequence regression in pool boiling.
