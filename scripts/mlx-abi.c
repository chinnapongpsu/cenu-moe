#include <mlx/c/mlx.h>

_Static_assert(MLX_GPU == 1 && MLX_FLOAT32 == 10, "mlx-c enum values changed");
#define HANDLE(type) \
    _Static_assert(sizeof(type) == sizeof(void *) && _Alignof(type) == _Alignof(void *), \
                   #type " handle ABI changed")
HANDLE(mlx_array);
HANDLE(mlx_device);
HANDLE(mlx_stream);

#define SIGNATURE(symbol, signature) \
    _Static_assert(_Generic(&(symbol), signature: 1, default: 0), #symbol " ABI changed")
SIGNATURE(mlx_set_error_handler, void (*)(mlx_error_handler_func, void *, void (*)(void *)));
SIGNATURE(mlx_metal_is_available, int (*)(bool *));
SIGNATURE(mlx_device_new_type, mlx_device (*)(mlx_device_type, int));
SIGNATURE(mlx_stream_new_device, mlx_stream (*)(mlx_device));
SIGNATURE(mlx_array_new_data, mlx_array (*)(const void *, const int *, int, mlx_dtype));
SIGNATURE(mlx_matmul, int (*)(mlx_array *, mlx_array, mlx_array, mlx_stream));
SIGNATURE(mlx_array_eval, int (*)(mlx_array));
SIGNATURE(mlx_array_size, size_t (*)(mlx_array));
SIGNATURE(mlx_array_data_float32, const float *(*)(mlx_array));
SIGNATURE(mlx_transpose, int (*)(mlx_array *, mlx_array, mlx_stream));
SIGNATURE(mlx_astype, int (*)(mlx_array *, mlx_array, mlx_dtype, mlx_stream));
