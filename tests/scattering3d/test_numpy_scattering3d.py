""" This script will test the submodules used by the scattering module"""
import os
import io
import numpy as np
import pytest
from kymatio import HarmonicScattering3D

backends = []

from kymatio.scattering3d.backend.numpy_backend import backend
backends.append(backend)


def relative_difference(a, b):
    return np.sum(np.abs(a - b)) / max(np.sum(np.abs(a)), np.sum(np.abs(b)))


@pytest.mark.parametrize("backend", backends)
def test_against_standard_computations(backend):
    file_path = os.path.abspath(os.path.dirname(__file__))
    with open(os.path.join(file_path, 'test_data_3d.npz'), 'rb') as f:
        buffer = io.BytesIO(f.read())
        data = np.load(buffer)
    x = data['x']
    scattering_ref = data['Sx']
    J = data['J']
    L = data['L']
    integral_powers = data['integral_powers']

    M = x.shape[1]

    batch_size = x.shape[0]

    N, O = M, M
    sigma = 1

    scattering = HarmonicScattering3D(J=J, shape=(M, N, O), L=L,
                                      sigma_0=sigma, method='integral',
                                      integral_powers=integral_powers,
                                      max_order=2, backend=backend,
                                      frontend='numpy')

    order_0 = backend.compute_integrals(x, integral_powers)
    scattering.max_order = 2
    scattering.method = 'integral'
    scattering.integral_powers = integral_powers
    orders_1_and_2 = scattering(x)

    order_0 = order_0.reshape((batch_size, -1))
    start = 0
    end = order_0.shape[1]
    order_0_ref = scattering_ref[:, start:end]

    orders_1_and_2 = orders_1_and_2.reshape((batch_size, -1))
    start = end
    end += orders_1_and_2.shape[1]
    orders_1_and_2_ref = scattering_ref[:, start:end]

    order_0_diff_cpu = relative_difference(order_0_ref, order_0)
    orders_1_and_2_diff_cpu = relative_difference(
        orders_1_and_2_ref, orders_1_and_2)

    assert order_0_diff_cpu < 1e-6, "CPU : order 0 do not match, diff={}".format(order_0_diff_cpu)
    assert orders_1_and_2_diff_cpu < 1e-6, "CPU : orders 1 and 2 do not match, diff={}".format(orders_1_and_2_diff_cpu)
    assert orders_1_and_2.dtype == np.dtype(np.float32)


@pytest.mark.parametrize("backend", backends)
def test_scattering_batch_shape_agnostic(backend):
    J = 2
    shape = (16, 16, 16)

    S = HarmonicScattering3D(J=J, shape=shape, frontend='numpy', backend=backend)
    for k in range(3):
        with pytest.raises(RuntimeError) as ve:
            S(np.zeros(shape[:k]))
        assert 'at least three' in ve.value.args[0]

    x = np.zeros(shape=shape)

    Sx = S(x)

    assert len(Sx.shape) == 3
    assert Sx.dtype == np.dtype(np.float32)

    coeffs_shape = Sx.shape[-3:]

    test_shapes = ((1,) + shape, (2,) + shape, (2, 2) + shape,
                   (2, 2, 2) + shape)

    for test_shape in test_shapes:
        x = np.zeros(shape=test_shape)
        x = x

        Sx = S(x)

        assert len(Sx.shape) == len(test_shape)
        assert Sx.shape[-3:] == coeffs_shape
        assert Sx.shape[:-3] == test_shape[:-3]
        assert Sx.dtype == np.dtype(np.float32)


@pytest.mark.parametrize("shape", [(8, 10, 12), (9, 10, 12), (8, 11, 12),
                                 (8, 10, 13), (9, 11, 13)])
def test_scattering_of_constant_volume(shape):
    scattering = HarmonicScattering3D(J=1, shape=shape, L=2, max_order=1,
                                      integral_powers=(1.0,), frontend='numpy')
    volume = np.full(shape, 0.5, dtype=np.float32)
    per_voxel = scattering(volume)[..., 0] / volume.size
    assert per_voxel.shape == (2, 3)
    np.testing.assert_allclose(per_voxel[:, 0], 0.5, rtol=1e-6)
    np.testing.assert_allclose(per_voxel[:, 1:], 0, atol=1e-6)


@pytest.mark.parametrize("fourier", [True, False])
def test_gaussian_filter_origin_on_odd_grid(fourier):
    from kymatio.scattering3d.filter_bank import gaussian_3d

    shape, sigma = (9, 7, 11), 1.5
    kernel = gaussian_3d(*shape, sigma, fourier=fourier)
    coords = [np.fft.fftfreq(n) * (2 * np.pi if fourier else n) for n in shape]
    squared_radius = sum(grid**2 for grid in np.meshgrid(*coords, indexing='ij'))
    if fourier:
        expected = np.exp(-0.5 * squared_radius * sigma**2)
    else:
        expected = np.exp(-0.5 * squared_radius / sigma**2)
        expected /= (2 * np.pi)**1.5 * sigma**3
    np.testing.assert_allclose(kernel, expected, atol=1e-7, rtol=1e-6)
