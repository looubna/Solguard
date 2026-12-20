"""Load third-party pickle files (e.g. pyskl skeleton annotations) without letting them run code.

Ordinary pickle loading can execute arbitrary code from the file. This loader only rebuilds plain data: builtins
containers and NumPy arrays/dtypes; any other object in the file makes it refuse to load.
"""
import pickle

ALLOWED = {
    ('numpy.core.multiarray', '_reconstruct'), ('numpy._core.multiarray', '_reconstruct'),
    ('numpy.core.multiarray', 'scalar'), ('numpy._core.multiarray', 'scalar'),
    ('numpy', 'ndarray'), ('numpy', 'dtype'),
    ('collections', 'OrderedDict'), ('builtins', 'slice'),
    ('_codecs', 'encode'),  # bytes of NumPy arrays in protocol-2 pickles (a pure text-to-bytes function)
}


class _Restricted(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f'refused to load {module}.{name} from an untrusted pickle')


def load(path):
    with open(path, 'rb') as f:
        return _Restricted(f).load()
