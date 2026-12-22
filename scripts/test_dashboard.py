"""Regresi dashboard: python -m unittest scripts.test_dashboard -v."""
import unittest
from unittest.mock import patch
import numpy as np
from fastapi import HTTPException
from backend.app import build_eda, TRAIN_RAW, OPTIONS, CarInput, predict, contoh, clean_brand

class DashboardTests(unittest.TestCase):
    def test_profile(self):
        d=build_eda()
        self.assertEqual(d["summary"]["rows"],len(TRAIN_RAW))
        self.assertEqual(len(OPTIONS["brand"]),len(TRAIN_RAW.CarName.apply(clean_brand).unique()))
        self.assertEqual(d["summary"]["missing"],0)

    def test_bad_numbers(self):
        for values in [dict(enginesize=0),dict(wheelbase=float("nan")),dict(horsepower=-1)]:
            with self.subTest(values=values):
                with self.assertRaises(HTTPException) as cm:
                    predict(CarInput(**values))
                self.assertEqual(cm.exception.status_code,400)

    def test_unknown_brand(self):
        with self.assertRaises(HTTPException) as cm:
            predict(CarInput(CarName="unknown car"))
        self.assertEqual(cm.exception.status_code,400)

    def test_example_brand(self):
        row=TRAIN_RAW[TRAIN_RAW.CarName.str.startswith("toyouta")].iloc[[0]]
        with patch.object(type(TRAIN_RAW),"sample",return_value=row):
            self.assertEqual(clean_brand(contoh()["brand"]),"toyota")

    def test_skew(self):
        d=build_eda()
        self.assertEqual(d["summary"],dict(rows=205,columns=26,missing=0,duplicates=0))
        for r in d["skewness"]:
            self.assertTrue(np.isclose(r["after_log"],r["after_standard"]))

if __name__=="__main__":
    unittest.main()
