import numpy as np
import sr_harness_engine as engine


def test_sympy_abs_alias_preserves_negative_zero_and_positive_inputs():
    values = np.array([-3.0, -0.25, 0.0, 0.25, 3.0])
    expression = engine.parse("exp(-Abs(x)) * cos(x)")
    np.testing.assert_allclose(expression.eval({"x": values}), np.exp(-np.abs(values)) * np.cos(values))
