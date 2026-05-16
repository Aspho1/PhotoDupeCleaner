import numpy as np

def _compare_shape(tensor_shape_A, tensor_shape_B):
    # Function that checks whether the dimensions of two tensors are equal
    return tensor_shape_A == tensor_shape_B

def _check_equality(tensor_A, tensor_B):
    # Function that checks whether two tensors are equal
    return (tensor_A==tensor_B).all()

# def _find_matches(args):
#     ids, tensor_A, tensor_B, threshold = args
#     print(f" On {ids}")
    
#     if tensor_A.shape != tensor_B.shape:
#         return None

#     if (tensor_A == tensor_B).all():
#         return (ids[0], ids[1], 0.0)

#     mse = np.square(np.subtract(tensor_A, tensor_B)).mean()
#     return (ids[0], ids[1], mse) if mse <= threshold else None


def _find_matches(pair, threshold=5):
    a, b = pair
    tensor_A, tensor_B = _WORKER_TENSORS[a], _WORKER_TENSORS[b]

    if tensor_A.shape != tensor_B.shape:
        return None

#     if (tensor_A == tensor_B).all():
#         return (ids[0], ids[1], 0.0)


    mse = np.square(np.subtract(tensor_A, tensor_B)).mean()
    return (a, b, mse) if mse <= threshold else None
