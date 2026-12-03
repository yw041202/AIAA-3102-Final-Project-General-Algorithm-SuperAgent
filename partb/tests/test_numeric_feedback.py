import json
import unittest
import numpy as np
import pandas as pd
from partb import DataSplit, Preprocessor
from partb.numeric import column_profile, validate_numeric_columns, NumericColumnsError
from partd.advanced_preprocessing import AdvancedPreprocessor


def split(frame):
    return DataSplit("train", frame, np.array([0, 1]), np.array(["a", "b"]))


class NumericFeedbackTests(unittest.TestCase):
    def test_profile_missing_and_mixed(self):
        p=column_profile(pd.Series(["1", "50plus", "?", ""]))
        self.assertEqual(p["numeric_convertible_ratio"], .5)
        self.assertEqual(p["invalid_numeric_examples"], ["50plus"])

    def test_all_missing_not_recommended_but_allowed(self):
        self.assertIsNone(column_profile(pd.Series([None, "?"]))["numeric_convertible_ratio"])
        validate_numeric_columns(pd.DataFrame({"x":[None, "?"]}), ["x"])

    def test_all_errors_in_one_payload(self):
        frame=pd.DataFrame({"time":["10PM", "7AM"], "age":["50plus", "21"], "expiration":["1d", "2h"]})
        with self.assertRaises(NumericColumnsError) as caught:
            validate_numeric_columns(frame, ["time", "age", "expiration", "absent"])
        self.assertEqual(len(caught.exception.feedback["invalid_columns"]),4)
        self.assertEqual(json.loads(str(caught.exception)), caught.exception.feedback)

    def test_normal_and_native_both_reject_at_fit(self):
        train=split(pd.DataFrame({"age":["50plus", "21"]}))
        for processor in [Preprocessor("tabular", {"numeric_columns":["age"]}),
                          AdvancedPreprocessor("tabular", {"numeric_columns":["age"], "encoding":"native"}, "catboost"),
                          AdvancedPreprocessor("tabular", {"numeric_columns":["age"], "encoding":"native"}, "hist")]:
            with self.subTest(processor=processor), self.assertRaises(NumericColumnsError): processor.fit(train)
            self.assertFalse(processor.fitted)

    def test_corrected_categorical_config_works(self):
        train=split(pd.DataFrame({"age":["50plus", "21"]}))
        processor=Preprocessor("tabular", {"numeric_columns":[]}).fit(train)
        self.assertEqual(processor.transform(train.x).shape,(2,2))
        self.assertEqual(train.x.age.tolist(),["50plus","21"])

    def test_transform_error_does_not_expose_values_or_refit(self):
        processor=Preprocessor("tabular", {"numeric_columns":["n"]}).fit(split(pd.DataFrame({"n":[1,3]})))
        before=processor.transformer.named_transformers_["numeric"].named_steps["impute"].statistics_.copy()
        with self.assertRaises(NumericColumnsError) as caught: processor.transform(pd.DataFrame({"n":["private_val"]}))
        self.assertNotIn("private_val",str(caught.exception))
        np.testing.assert_equal(before,processor.transformer.named_transformers_["numeric"].named_steps["impute"].statistics_)

    def test_infinite_and_bad_override(self):
        with self.assertRaises(NumericColumnsError): validate_numeric_columns(pd.DataFrame({"n":["inf"]}),["n"])
        for columns in ([[]], ["n","n"], "n"):
            with self.assertRaises(ValueError): validate_numeric_columns(pd.DataFrame({"n":[1]}),columns)
