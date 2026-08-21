# coding: utf-8
# pylint: skip-file
import ctypes
import os
import subprocess
import tempfile
import unittest

import lightgbm as lgb
import numpy as np
from sklearn.datasets import load_breast_cancer, dump_svmlight_file
from sklearn.model_selection import train_test_split

try:
    import pandas as pd
    IS_PANDAS_INSTALLED = True
except ImportError:
    IS_PANDAS_INSTALLED = False


class TestBasic(unittest.TestCase):

    def test(self):
        X_train, X_test, y_train, y_test = train_test_split(*load_breast_cancer(True), test_size=0.1, random_state=2)
        train_data = lgb.Dataset(X_train, label=y_train)
        valid_data = train_data.create_valid(X_test, label=y_test)

        params = {
            "objective": "binary",
            "metric": "auc",
            "min_data": 10,
            "num_leaves": 15,
            "verbose": -1,
            "num_threads": 1,
            "max_bin": 255
        }
        bst = lgb.Booster(params, train_data)
        bst.add_valid(valid_data, "valid_1")

        for i in range(30):
            bst.update()
            if i % 10 == 0:
                print(bst.eval_train(), bst.eval_valid())
        bst.save_model("model.txt")
        pred_from_matr = bst.predict(X_test)
        with tempfile.NamedTemporaryFile() as f:
            tname = f.name
        with open(tname, "w+b") as f:
            dump_svmlight_file(X_test, y_test, f)
        pred_from_file = bst.predict(tname)
        os.remove(tname)
        self.assertEqual(len(pred_from_matr), len(pred_from_file))
        for preds in zip(pred_from_matr, pred_from_file):
            self.assertAlmostEqual(*preds, places=15)

        # check saved model persistence
        bst = lgb.Booster(params, model_file="model.txt")
        pred_from_model_file = bst.predict(X_test)
        self.assertEqual(len(pred_from_matr), len(pred_from_model_file))
        for preds in zip(pred_from_matr, pred_from_model_file):
            # we need to check the consistency of model file here, so test for exact equal
            self.assertEqual(*preds)

        # check early stopping is working. Make it stop very early, so the scores should be very close to zero
        pred_parameter = {"pred_early_stop": True, "pred_early_stop_freq": 5, "pred_early_stop_margin": 1.5}
        pred_early_stopping = bst.predict(X_test, pred_parameter=pred_parameter)
        self.assertEqual(len(pred_from_matr), len(pred_early_stopping))
        for preds in zip(pred_early_stopping, pred_from_matr):
            # scores likely to be different, but prediction should still be the same
            self.assertEqual(preds[0] > 0, preds[1] > 0)


class TestBasicHelpers(unittest.TestCase):
    """Tests of the low-level helpers of the basic module."""

    def test_is_numeric(self):
        for value in [1, 1.0, np.float32(1.0), '1.5', True]:
            self.assertTrue(lgb.basic.is_numeric(value))
        for value in ['a', None, [1], {}, np.array([1, 2])]:
            self.assertFalse(lgb.basic.is_numeric(value))

    def test_is_numpy_1d_array(self):
        self.assertTrue(lgb.basic.is_numpy_1d_array(np.array([1, 2])))
        self.assertFalse(lgb.basic.is_numpy_1d_array(np.array([[1], [2]])))
        self.assertFalse(lgb.basic.is_numpy_1d_array([1, 2]))

    def test_is_1d_list(self):
        self.assertTrue(lgb.basic.is_1d_list([]))
        self.assertTrue(lgb.basic.is_1d_list([1, 2]))
        self.assertFalse(lgb.basic.is_1d_list([[1], [2]]))
        self.assertFalse(lgb.basic.is_1d_list(np.array([1, 2])))
        self.assertFalse(lgb.basic.is_1d_list((1, 2)))

    def test_list_to_1d_numpy(self):
        array = np.array([1, 2], dtype=np.float32)
        self.assertIs(lgb.basic.list_to_1d_numpy(array), array)  # no copy needed
        converted = lgb.basic.list_to_1d_numpy(np.array([1, 2], dtype=np.float64))
        self.assertEqual(converted.dtype, np.float32)
        self.assertEqual(list(converted), [1.0, 2.0])
        if IS_PANDAS_INSTALLED:
            converted = lgb.basic.list_to_1d_numpy(pd.Series([1, 2]), dtype=np.int32)
            self.assertEqual(converted.dtype, np.int32)
            self.assertEqual(list(converted), [1, 2])
        self.assertRaises(TypeError, lgb.basic.list_to_1d_numpy, {'a': 1})
        self.assertRaises(TypeError, lgb.basic.list_to_1d_numpy, np.array([[1], [2]]))

    def test_c_str_and_c_array(self):
        self.assertEqual(lgb.basic.c_str('lightgbm').value, b'lightgbm')
        array = lgb.basic.c_array(ctypes.c_int, [1, 2, 3])
        self.assertEqual(len(array), 3)
        self.assertEqual(list(array), [1, 2, 3])

    def test_c_pointer_to_numpy_conversions(self):
        cases = [(lgb.basic.cfloat32_array_to_numpy, ctypes.c_float, np.float32),
                 (lgb.basic.cfloat64_array_to_numpy, ctypes.c_double, np.float64),
                 (lgb.basic.cint32_array_to_numpy, ctypes.c_int32, np.int32)]
        for func, ctype, dtype in cases:
            pointer = ctypes.cast(lgb.basic.c_array(ctype, [1, 2, 3]),
                                  ctypes.POINTER(ctype))
            converted = func(pointer, 3)
            self.assertEqual(converted.dtype, dtype)
            self.assertEqual(list(converted), [1, 2, 3])
            # a pointer of a different type is rejected
            wrong_type = ctypes.c_int8 if ctype is not ctypes.c_int8 else ctypes.c_float
            wrong_pointer = ctypes.cast(lgb.basic.c_array(wrong_type, [1]),
                                        ctypes.POINTER(wrong_type))
            self.assertRaises(RuntimeError, func, wrong_pointer, 1)

    def test_c_float_array(self):
        for dtype, expected_type in [(np.float32, lgb.basic.C_API_DTYPE_FLOAT32),
                                     (np.float64, lgb.basic.C_API_DTYPE_FLOAT64)]:
            data = np.array([1, 2], dtype=dtype)
            ptr, type_data = lgb.basic.c_float_array(data)
            self.assertEqual(type_data, expected_type)
            self.assertEqual(ptr[0], 1)
        self.assertRaises(TypeError, lgb.basic.c_float_array, np.array([1, 2], dtype=np.int32))
        self.assertRaises(TypeError, lgb.basic.c_float_array, 'abc')

    def test_c_int_array(self):
        for dtype, expected_type in [(np.int32, lgb.basic.C_API_DTYPE_INT32),
                                     (np.int64, lgb.basic.C_API_DTYPE_INT64)]:
            data = np.array([1, 2], dtype=dtype)
            ptr, type_data = lgb.basic.c_int_array(data)
            self.assertEqual(type_data, expected_type)
            self.assertEqual(ptr[0], 1)
        self.assertRaises(TypeError, lgb.basic.c_int_array, np.array([1, 2], dtype=np.float32))
        self.assertRaises(TypeError, lgb.basic.c_int_array, 'abc')

    def test_param_dict_to_str(self):
        self.assertEqual(lgb.basic.param_dict_to_str(None), '')
        self.assertEqual(lgb.basic.param_dict_to_str({}), '')
        self.assertEqual(lgb.basic.param_dict_to_str({'objective': 'binary'}),
                         'objective=binary')
        self.assertEqual(lgb.basic.param_dict_to_str({'num_leaves': 7}), 'num_leaves=7')
        self.assertEqual(lgb.basic.param_dict_to_str({'metric': ['auc', 'l2']}),
                         'metric=auc,l2')
        self.assertEqual(lgb.basic.param_dict_to_str({'metric': ('auc', 'l2')}),
                         'metric=auc,l2')
        self.assertEqual(lgb.basic.param_dict_to_str({'w': np.array([1, 2])}), 'w=1,2')
        self.assertEqual(lgb.basic.param_dict_to_str({'metric': None}), '')
        self.assertRaises(TypeError, lgb.basic.param_dict_to_str, {'metric': {'a': 1}})

    def test_temp_file(self):
        with lgb.basic._temp_file() as tmp:
            name = tmp.name
            self.assertFalse(os.path.isfile(name))
            tmp.writelines(['first\n', 'second\n'])
            self.assertTrue(os.path.isfile(name))
            self.assertEqual(tmp.readlines(), ['first\n', 'second\n'])
        self.assertFalse(os.path.isfile(name))

    def test_safe_call_passes_on_success(self):
        self.assertIsNone(lgb.basic._safe_call(0))
        self.assertRaises(lgb.basic.LightGBMError, lgb.basic._safe_call, -1)
