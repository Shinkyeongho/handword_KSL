"""NumPy 배열 묶음(NPZ)을 저장하고, 저장한 내용을 다시 읽어 확인합니다."""


def load_arrays(path):
    """NPZ의 배열을 모두 메모리로 읽습니다. 객체 배열(pickle)은 허용하지 않습니다."""
    import numpy as np
    with np.load(path, allow_pickle=False) as saved:
        return {name: saved[name] for name in saved.files}


def save_arrays(path, arrays, message, nan_equal=True):
    """배열을 저장한 뒤 다시 읽어 같은지 확인합니다.

    message의 {name}에는 다른 배열의 이름이 들어갑니다.
    문자열 배열이 있으면 NaN 비교를 할 수 없어 nan_equal=False로 부릅니다.
    """
    import numpy as np
    np.savez_compressed(path, **arrays)
    saved = load_arrays(path)
    for name, expected in arrays.items():
        if not np.array_equal(saved[name], expected, equal_nan=nan_equal):
            raise ValueError(message.format(name=name))
    return saved
