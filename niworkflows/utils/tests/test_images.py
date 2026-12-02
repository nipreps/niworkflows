# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
#
# Copyright 2021 The NiPreps Developers <nipreps@gmail.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# We support and encourage derived works from this project, please read
# about our expectations at
#
#     https://www.nipreps.org/community/licensing/
#
import nibabel as nb
import numpy as np
import pytest

from ...interfaces.images import RegridToZooms as ImagesRegridToZooms
from ...interfaces.nibabel import RegridToZooms as NibabelRegridToZooms
from ..images import (
    dseg_label,
    overwrite_header,
    resample_by_spacing,
    unsafe_write_nifti_header_and_data,
    update_header_fields,
)


def random_image():
    return nb.Nifti1Image(np.random.random((5, 5, 5, 5)), np.eye(4))


@pytest.mark.parametrize(
    'fields',
    [
        {},
        {'intent_code': 0},
        {'intent_code': 0, 'sform_code': 4},
        {'sform_code': 3},
        # Changes to these fields have no effect
        {'scl_slope': 3.0, 'scl_inter': 3.0},
        {'vox_offset': 20.0},
    ],
)
@pytest.mark.parametrize(('slope', 'inter'), [(None, None), (1.0, 0.0), (2.0, 2.0)])
def test_update_header_fields(tmp_path, fields, slope, inter):
    fname = str(tmp_path / 'test_file.nii')

    # Generate file
    init_img = random_image()
    init_img.header.set_slope_inter(slope, inter)
    init_img.to_filename(fname)

    # Reference load
    pre_img = nb.load(fname, mmap=False)
    pre_data = pre_img.get_fdata()

    update_header_fields(fname, **fields)

    # Post-rewrite load
    post_img = nb.load(fname)

    # Data should be identical
    assert np.array_equal(pre_data, post_img.get_fdata())


@pytest.mark.parametrize('fields', [{'datatype': 2}])
@pytest.mark.parametrize(('slope', 'inter'), [(None, None), (2.0, 2.0)])
def test_update_header_fields_exceptions(tmp_path, fields, slope, inter):
    fname = str(tmp_path / 'test_file.nii')

    # Generate file
    img = random_image()
    img.header.set_slope_inter(slope, inter)
    img.to_filename(fname)

    with pytest.raises(ValueError, match=r'data blocks are not the same size'):
        update_header_fields(fname, **fields)


def test_overwrite_header_reject_mmap(tmp_path):
    fname = str(tmp_path / 'test_file.nii')

    random_image().to_filename(fname)

    img = nb.load(fname, mmap=True)
    with pytest.raises(ValueError, match=r'mmap.*unsafe'):
        overwrite_header(img, fname)


def test_dseg_label(tmp_path):
    fname = str(tmp_path / 'test_file.nii.gz')

    data = np.dstack(
        (
            np.zeros((20, 20), dtype='int16'),
            np.ones((20, 20), dtype='int16'),
            np.ones((20, 20), dtype='int16') * 2,
            np.ones((20, 20), dtype='int16') * 3,
        )
    )
    nb.Nifti1Image(data, np.eye(4), None).to_filename(fname)

    new_im = nb.load(dseg_label(fname, label=2, newpath=tmp_path))
    assert np.all((data == 2).astype('int16') == np.int16(new_im.dataobj))


def test_resample_by_spacing():
    """Check the output zooms and data."""
    img_shape = (193, 229, 193)  # Size from MNI152NLin2009cAsym, res=1
    img_affine = nb.affines.from_matvec(np.eye(3), (-96, -132, -78))

    data = np.random.normal(size=img_shape).astype(float)
    new_affine = nb.affines.from_matvec(2.0 * np.eye(3), (-96.5, -132.5, -78.5))

    nii = nb.Nifti1Image(data, img_affine, None)
    nii.set_qform(img_affine, code=4)
    resampled = resample_by_spacing(nii, (2.0, 2.0, 2.0), order=1, clip=False)
    assert resampled.header.get_zooms()[:3] == (2.0, 2.0, 2.0)
    assert np.all(resampled.affine == new_affine)

    # Create a rotation matrix
    rot = nb.affines.from_matvec(nb.eulerangles.euler2mat(0.01, 0.02, 0.004))
    # Check this works with oblique images
    nii = nb.Nifti1Image(data, rot.dot(img_affine), None)
    nii.set_qform(img_affine, code=4)
    nii.set_sform(rot.dot(img_affine), code=4)
    resampled = resample_by_spacing(nii, (2.0, 2.0, 2.0), order=1, clip=False)
    assert resampled.header.get_zooms()[:3] == (2.0, 2.0, 2.0)
    assert np.allclose(resampled.affine, rot.dot(new_affine))


@pytest.mark.parametrize(
    ('shape', 'zooms', 'expected_shape'),
    [
        ((208, 300, 320), (1.6, 1.6, 1.6), (104, 150, 160)),
        ((8, 9, 10), (1.599999, 1.6, 1.6), (5, 5, 5)),
        ((8, 9, 10), (2, 2, 2), (4, 4, 4)),
    ],
)
def test_resample_by_spacing_rounding(shape, zooms, expected_shape):
    affine = nb.affines.from_matvec(np.diag([0.8] * 3), (-3, 4, 8))
    image = nb.Nifti1Image(np.zeros(shape, dtype=np.uint8), affine)
    result = resample_by_spacing(image, zooms, order=0)

    assert result.shape == expected_shape
    np.testing.assert_allclose(result.header.get_zooms(), zooms)
    np.testing.assert_allclose(
        nb.affines.apply_affine(result.affine, np.asarray(result.shape) / 2),
        nb.affines.apply_affine(image.affine, np.asarray(shape) / 2),
    )


def test_resample_by_spacing_mixed_header_precision(tmp_path):
    data = np.ones((8, 8, 8), dtype=np.uint8)
    affine = np.diag([0.7, 0.7, 0.7, 1.0])
    source = tmp_path / 'source.nii.gz'
    nb.Nifti2Image(data, affine).to_filename(source)

    target = nb.Nifti1Header()
    target.set_data_shape((4, 4, 4))
    target.set_zooms((1.4, 1.4, 1.4))
    zooms = target.get_zooms()
    assert resample_by_spacing(source, zooms, order=0).shape == (4, 4, 4)

    smaller_zoom = np.nextafter(zooms[0], np.float32(0))
    assert resample_by_spacing(source, (smaller_zoom, *zooms[1:]), order=0).shape == (5, 4, 4)


@pytest.mark.parametrize('interface', [ImagesRegridToZooms, NibabelRegridToZooms])
def test_regrid_to_zooms_with_integer_resolution(tmp_path, interface):
    source = tmp_path / 'source.nii.gz'
    data = np.full((8, 8, 8), 7, dtype=np.uint8)
    nb.Nifti1Image(data, np.diag([0.5, 0.5, 0.5, 1.0])).to_filename(source)

    result = interface(in_file=str(source), zooms=(1, 1, 1), order=0).run(cwd=tmp_path)
    resampled = nb.load(result.outputs.out_file)
    assert resampled.header.get_zooms() == (1.0, 1.0, 1.0)
    assert resampled.shape == (4, 4, 4)
    np.testing.assert_array_equal(np.asarray(resampled.dataobj), 7)


@pytest.mark.parametrize('endianness', ['<', '>'])
def test_unsafe_write_nifti_header_and_data_endianness(tmp_path, endianness):
    """The data is written in the byte order the header advertises."""
    data = np.arange(24, dtype='<f4').reshape(2, 3, 4)
    header = nb.Nifti1Header(endianness=endianness)
    header.set_data_shape(data.shape)
    header.set_data_dtype(f'{endianness}f4')

    fname = tmp_path / 'test.nii'
    unsafe_write_nifti_header_and_data(fname, header, data)

    assert np.array_equal(np.asanyarray(nb.load(fname).dataobj), data)
