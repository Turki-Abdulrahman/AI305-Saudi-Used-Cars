# AI305 · Saudi Arabia used cars

University of Prince Mugrin · Fall 2026  
Turki Aljohani (4410685) · Ahmed Aloufi (4410062) · Khalid Salem (4312738)

Estimate a positive advertised price and classify transmission or equipment level from vehicle details. The data provide listings, not verified sale prices. Use the estimates for the course demonstration only.

## Repository map

| File | Purpose |
|---|---|
| AI305_Task1_Data_Exploration.ipynb | Audit, shared split, descriptive statistics, associations and plots |
| AI305_Task2_Regression.ipynb | Five regressors, grouped search, test comparison and price export |
| AI305_Task3_Classification.ipynb | Two targets, ten searches, confusion matrices and two exports |
| models/AI305_Price_SVR.joblib | Lowest validation MAE. Test MAE 14,058.04 SAR |
| models/AI305_Gear_Type_MLP.joblib | Highest transmission validation macro F1. Test macro F1 0.8652 |
| models/AI305_Options_RandomForest.joblib | Highest equipment validation macro F1. Test macro F1 0.5491. Retained for analysis |
| app.py · Dockerfile · requirements.txt | FastAPI service and pinned runtime dependencies |
| test_api.py · verify_docker.py | HTTP checks and automated Docker verification |
| [Docker evidence](docker-evidence-20261212T104228Z.txt) | Successful 12 December run with terminal logs |

The last cells of earlier notebooks reflect milestones when those notebooks were closed. All four technical tasks are complete. The assignment report and slides are separate deliverables.

## Reproduce the analysis
The notebooks should be executed in numerical order from Task 1 through Task 3.

1. Obtain the English **UsedCarsSA_Unclean_EN.csv** from the [dataset by turkibintalib](https://www.kaggle.com/datasets/turkibintalib/saudi-arabia-used-cars-dataset) or use the original course copy. Optional KaggleHub call after installing kagglehub: `kagglehub.dataset_download("turkibintalib/saudi-arabia-used-cars-dataset")`. Put the original bytes in `data/UsedCarsSA_Unclean_EN.csv`. Do not resave in Excel. The notebooks check 8,248 rows and 15 fields. SHA-256 must be `38478d5942120c23640103c71a8cca5a0ab245664f351422f30cc8e928d4c185`. If it differs, recover the matching original. The CSV is excluded from version control.
2. Use Python 3.12 (tested with 3.12.16). From the repository root create a virtual environment with `python -m venv .venv`. Activate with `.venv\Scripts\activate.bat` in Windows Command Prompt or `source .venv/bin/activate` on macOS/Linux.
3. Run `python -m pip install -r requirements-notebooks.txt` and `python -m jupyterlab`. Open Tasks 1, 2 and 3 in order. Select the environment kernel and restart and run all cells in each notebook. If your editor treats notebooks as untrusted, inspect the source before executing. Saved outputs allow review without training.
4. Use a fresh working copy for reruns. Tasks 2 and 3 write to models/ and replace their corresponding exports. Each reconstructs the shared seed-42 partition. Use the supplied package versions and keep the holdout closed during development. New tuning based on reported test results needs a new evaluation set.

## Run the two routes

No CSV or retraining is needed. Only load trusted joblib files. Use Docker Desktop in Linux container mode or Docker Engine. Ensure Docker Desktop or Docker Engine is running before executing the verification script. From the root run `python verify_docker.py`. It builds an image, starts a private container, streams tests into the container, checks both routes and prints Docker logs. It removes the temporary container and writes timestamped evidence after success. The original run recorded 9 successes and 20 intentional validation errors. The image includes only the two deployed models.

For an interactive demo use a free host port 8000.

```sh
docker build -t ai305-cars .
docker run -d --name ai305-demo -p 127.0.0.1:8000:8000 ai305-cars
```

Open http://127.0.0.1:8000/docs and submit this JSON to POST /predict/gear.

```json
{"Make":"Chrysler","Type":"C300","Year":2018,"Mileage":103000,"Engine_Size":5.7,"Origin":"Saudi","Color":"Black","Options":"Full","Fuel_Type":"Gas","Region":"Riyadh"}
```

Expect `{"gear_type":"Automatic"}`. For POST /predict/price add the observed field `"Gear_Type":"Automatic"` to the object. Expect `{"price_sar":124908.45}`. Neither endpoint calls the other. Mileage is in km and engine size in litres. Use model years 1936–2022 and the original spellings. Unknown models have higher observed price errors. The API rejects unusable nonpositive estimates. Never send Price or Negotiable.

To check the published port, install `python -m pip install -r requirements.txt` locally, then run `python test_api.py`. Inspect `docker logs ai305-demo` before `docker stop ai305-demo` and `docker rm ai305-demo`. Alternatively, without Docker run `python -m uvicorn app:app --port 8000` and test from another terminal with the same environment.

## Sources and access

AI305 Fall 2026 brief, pp. 4–6, the linked original data, executed notebooks and supplied Docker evidence. Keep access restricted to team members and the instructor. The archive includes notebook outputs with listing examples. Never commit the raw data, environment files or credentials.
