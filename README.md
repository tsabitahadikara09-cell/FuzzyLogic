# Fuzzy Logic Controller — Intelligent Systems Lab

Streamlit implementation for the EB4504 Fuzzy Logic assignment.

## Scope from HW#1 DSC

- Input X1: Temperature (°C), domain 0–50
- Input X2: Humidity (%), domain 0–100
- Output Y: AC Fan Speed, domain 0–3
- Inference: Mamdani Max–Min
- Defuzzification: Centroid
- Rule base: 3 × 3 rules from Figure 3 in the supplied HW#1 PDF

## Run locally

Recommended Python version: 3.11.

Windows:
```bash
py -3.11 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
streamlit run app.py
```

macOS/Linux:
```bash
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
streamlit run app.py
```

## Deploy to Streamlit Community Cloud

1. Upload the contents of this folder to the root of a GitHub repository.
2. Open https://share.streamlit.io/.
3. Create a new app and select the repository and branch.
4. Set the main file path to `app.py`.
5. Deploy.

## Membership function note

The assignment PDF supplies plotted IMF/OMF curves rather than a numerical breakpoint table. Therefore, the numerical breakpoints in `modules/fuzzy_logic.py` are approximate readings of the curves:

- Temperature: Low shoulder (0, 0, 10, 20), Medium triangle (10, 20, 30), High shoulder (20, 30, 50, 50).
- Humidity: Low shoulder (0, 0, 20, 40), Medium triangle (20, 40, 60), High shoulder (40, 60, 100, 100).
- Fan speed: Slow shoulder (0, 0, 1, 1.5), Medium triangle (1, 1.5, 2), Fast shoulder (1.5, 2, 3, 3).

If the lecturer provides exact breakpoints, update these constants. The app uses the fan-speed output domain 0–3 shown in the assignment OMF; it does not silently normalize the crisp result to 0–1.
