"""Black-box HTTP tests against a running local or containerized server."""
import json
import os
from pathlib import Path
import time
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import joblib
import pandas as pd

BASE = os.getenv("AI305_URL", "http://127.0.0.1:8000").rstrip("/")
MODELS = Path(__file__).resolve().parent / "models"
# First original listing. Exclude identifiers, seller pricing and constant Condition.
CAR = dict(Make="Chrysler", Type="C300", Year=2018, Mileage=103000, Engine_Size=5.7,
           Origin="Saudi", Color="Black", Options="Full", Fuel_Type="Gas", Region="Riyadh")


def post(route, data):
    request = Request(BASE + "/predict/" + route, data=json.dumps(data).encode(),
                      headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=10) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        return error.code, json.load(error)


class Endpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Docker starts the container before both fitted models finish loading.
        for _ in range(60):
            try:
                with urlopen(BASE + "/openapi.json", timeout=2) as response:
                    paths = json.load(response)["paths"]
                if all("post" in paths.get(path, {}) for path in ("/predict/price", "/predict/gear")):
                    return
                raise RuntimeError("Unexpected API schema")
            except OSError:
                time.sleep(1)
        raise RuntimeError("API startup timed out")

    def test_model_parity(self):
        # Compute references outside the API using each saved model directly.
        for route, filename in [("price", "AI305_Price_SVR.joblib"),
                                ("gear", "AI305_Gear_Type_MLP.joblib")]:
            model = joblib.load(MODELS / filename)
            full = CAR | {"Gear_Type": "Automatic"} if route == "price" else CAR
            sparse = {k: v for k, v in CAR.items() if k not in ("Engine_Size", "Options", "Origin")}
            for case, payload in [("original", full), ("omitted", sparse),
                                  ("explicit null", full | {"Engine_Size": None}),
                                  ("unknown type", full | {"Type": "Unseen example"})]:
                with self.subTest(route=route, case=case):
                    observed = {k: v for k, v in payload.items() if v is not None}
                    x = pd.DataFrame([observed]).reindex(columns=model.feature_names_in_)
                    value = model.predict(x)[0]
                    status, result = post(route, payload)
                    self.assertEqual(status, 200, result)
                    expected = ({"price_sar": round(float(value), 2)} if route == "price"
                                else {"gear_type": str(value)})
                    self.assertEqual(result, expected)
                    print(route, case, result)

    def test_manual(self):
        patrol = CAR | dict(Year=1992, Engine_Size=4.6, Mileage=357000, Make="Nissan",
                            Type="Patrol", Color="White", Region="Dammam", Options="Standard")
        self.assertEqual(post("gear", patrol), (200, {"gear_type": "Manual"}))

    def test_rejections(self):
        for route in ["price", "gear"]:
            for patch in [{"Mileage": -1}, {"Price": 1000}, {"Negotiable": True},
                          {"Year": "2018"}, {"Make": " "}, {"Engine_Size": 0},
                          {"Options": "Invalid"}, {"Year": 2023}]:
                with self.subTest(route=route, patch=patch):
                    self.assertEqual(post(route, CAR | patch)[0], 422)
            self.assertEqual(post(route, {})[0], 422)
        self.assertEqual(post("gear", CAR | {"Gear_Type": "Manual"})[0], 422)
        self.assertEqual(post("price", CAR | {"Gear_Type": "Invalid"})[0], 422)


if __name__ == "__main__":
    unittest.main(verbosity=2)
