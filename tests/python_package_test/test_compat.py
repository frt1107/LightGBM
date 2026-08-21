# coding: utf-8
# pylint: skip-file
import unittest
import warnings

import numpy as np
from lightgbm.compat import (LGBMDeprecationWarning, argc_, integer_types,
                             json_default_with_numpy, numeric_types, range_,
                             string_type)


class TestCompatTypes(unittest.TestCase):

    def test_type_aliases(self):
        self.assertTrue(isinstance('a', string_type))
        self.assertTrue(isinstance(1, integer_types))
        self.assertFalse(isinstance(1.0, integer_types))
        for value in [1, 1.0, True]:
            self.assertTrue(isinstance(value, numeric_types))
        self.assertFalse(isinstance('1', numeric_types))

    def test_range(self):
        self.assertEqual(list(range_(3)), [0, 1, 2])
        self.assertEqual(list(range_(1, 3)), [1, 2])


class TestArgc(unittest.TestCase):

    def test_functions(self):
        self.assertEqual(argc_(lambda: None), 0)
        self.assertEqual(argc_(lambda x: x), 1)
        self.assertEqual(argc_(lambda x, y=1: x), 2)

    def test_methods_and_builtin_like_callables(self):
        class Callable(object):
            def method(self, x, y):
                return x + y

            def __call__(self, x):
                return x

        obj = Callable()
        # bound methods do not count `self`
        self.assertEqual(argc_(obj.method), 2)
        self.assertEqual(argc_(obj), 1)


class TestJsonDefaultWithNumpy(unittest.TestCase):

    def test_numpy_scalars_are_converted_to_python_types(self):
        for value, expected in [(np.int32(3), 3), (np.float64(0.5), 0.5),
                                (np.bool_(True), True)]:
            converted = json_default_with_numpy(value)
            self.assertEqual(converted, expected)
            self.assertFalse(isinstance(converted, np.generic))

    def test_numpy_arrays_are_converted_to_lists(self):
        self.assertEqual(json_default_with_numpy(np.array([1, 2])), [1, 2])
        self.assertEqual(json_default_with_numpy(np.array([[1.5], [2.5]])),
                         [[1.5], [2.5]])

    def test_other_objects_are_returned_unchanged(self):
        obj = object()
        self.assertIs(json_default_with_numpy(obj), obj)
        self.assertEqual(json_default_with_numpy('abc'), 'abc')


class TestDeprecationWarning(unittest.TestCase):

    def test_is_shown_by_default(self):
        self.assertTrue(issubclass(LGBMDeprecationWarning, UserWarning))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            warnings.warn('deprecated', LGBMDeprecationWarning)
        self.assertEqual(len(caught), 1)
        self.assertTrue(issubclass(caught[0].category, LGBMDeprecationWarning))
