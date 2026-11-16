"""Reference timing geometry, without loading a model or any weights.

Supports valid convolutions with optional explicit waveform padding. Intervals are
half-open. CNN support is local; Transformer attention can use the whole utterance.
"""
from fractions import Fraction


def geometry(kernels, strides):
    if len(kernels) != len(strides) or not kernels:
        raise ValueError('Provide equal nonempty kernel and stride sequences')
    jump, receptive = 1, 1
    for kernel, stride in zip(kernels, strides):
        if kernel <= 0 or stride <= 0:
            raise ValueError('Kernels and strides must be positive')
        receptive += (kernel - 1) * jump
        jump *= stride
    return jump, receptive


def frame_count(n_samples, kernels, strides, left_padding=0, right_padding=0):
    length = n_samples + left_padding + right_padding
    for kernel, stride in zip(kernels, strides):
        if length < kernel:
            return 0
        length = (length - kernel) // stride + 1
    return length


def support(frame_index, sample_rate, kernels, strides, left_padding=0):
    jump, receptive = geometry(kernels, strides)
    start = Fraction(frame_index * jump - left_padding, sample_rate)
    end = start + Fraction(receptive, sample_rate)
    return start, (start + end) / 2, end


def select_frames(start_sample, end_sample, annotation_sr, n_frames, model_sr,
                  kernels, strides, left_padding=0, central_fraction=1.0):
    if not 0 < central_fraction <= 1 or end_sample <= start_sample:
        raise ValueError('Invalid segment or central fraction')
    a, b = Fraction(start_sample, annotation_sr), Fraction(end_sample, annotation_sr)
    trim = (b - a) * Fraction(str(1 - central_fraction)) / 2
    lo, hi = a + trim, b - trim
    indices, fully_inside = [], []
    for index in range(n_frames):
        start, center, end = support(index, model_sr, kernels, strides, left_padding)
        if lo <= center < hi:
            indices.append(index)
            if a <= start and end <= b:
                fully_inside.append(index)
    return {'center_indices': indices, 'cnn_support_inside_indices': fully_inside,
            'empty': not indices, 'cnn_support_is_not_transformer_context': True}


if __name__ == '__main__':
    kernels, strides = [10, 3, 3, 3, 3, 2, 2], [5, 2, 2, 2, 2, 2, 2]
    assert geometry(kernels, strides) == (320, 400)
    assert frame_count(16000, kernels, strides) == 49
    assert frame_count(16000, kernels, strides, 40, 40) == 50
    assert support(0, 16000, kernels, strides)[1] == Fraction(1, 80)
    assert support(0, 16000, kernels, strides, 40)[1] == Fraction(1, 100)
    # A five-ms phone can contain no frame center and must not become a zero vector.
    result = select_frames(0, 110, 22050, 49, 16000, kernels, strides)
    assert result['empty']
    # Center inside a phone does not imply the CNN support is contained in it.
    result = select_frames(0, 441, 22050, 49, 16000, kernels, strides)
    assert result['center_indices'] == [0]
    assert result['cnn_support_inside_indices'] == []
    # Use original annotation units; do not round each boundary to the frame grid.
    result = select_frames(441, 1323, 22050, 49, 16000, kernels, strides)
    assert result['center_indices'] == [1, 2]
    assert frame_count(1, kernels, strides) == 0
    print('Alignment checks passed: stride, support, padding, resampling units, short phones.')
