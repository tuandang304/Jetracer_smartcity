# -*- coding: utf-8 -*-
"""Bọc ONNX Runtime cho Jetson Nano: TensorRT FP16 -> CUDA -> CPU.

Khác với bản cũ:
  * Hỗ trợ mô hình NHIỀU đầu vào (mô hình quỹ đạo nhận ảnh + lệnh tuyến đường).
  * Tự đọc kích thước đầu vào từ graph, không hardcode 224/640/160 nữa.
  * Có warmup: lần chạy đầu của TensorRT phải build/nạp engine, mất hàng chục
    giây. Nếu không warmup thì frame đầu tiên trong lượt thi sẽ trễ khủng khiếp.
  * Đo thời gian từng lần suy luận để phục vụ yêu cầu <= 300 ms (đề bài 4.9).
"""

import os
import time

import numpy as np

from . import config


class ONNXEngine(object):
    """Một phiên ONNX Runtime, ưu tiên TensorRT rồi tới CUDA rồi CPU."""

    def __init__(
        self,
        model_path,
        cache_dir=None,
        workspace_bytes=None,
        fp16=None,
        warmup_iters=3,
        verbose=True,
        force_cpu=False,
    ):
        import onnxruntime as ort

        if not os.path.exists(model_path):
            raise IOError('Không tìm thấy mô hình ONNX: %s' % model_path)

        cache_dir = cache_dir or config.TRT_CACHE_DIR
        workspace = int(workspace_bytes or config.TRT_WORKSPACE_BYTES)
        fp16 = config.TRT_FP16 if fp16 is None else bool(fp16)

        if not os.path.isdir(cache_dir):
            os.makedirs(cache_dir)

        trt_options = {
            'device_id': 0,
            'trt_max_workspace_size': workspace,
            'trt_fp16_enable': fp16,
            'trt_engine_cache_enable': True,
            'trt_engine_cache_path': cache_dir,
        }
        if force_cpu:
            providers = ['CPUExecutionProvider']
        else:
            providers = [
                ('TensorrtExecutionProvider', trt_options),
                'CUDAExecutionProvider',
                'CPUExecutionProvider',
            ]

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # Suy luận chạy tuần tự trong luồng gọi; hai engine cùng lúc sẽ tranh
        # bộ nhớ trên Nano (báo cáo, Mục VI "Design shaped by constraints").
        opts.intra_op_num_threads = 2

        available = set(ort.get_available_providers())
        providers = [
            p for p in providers
            if (p[0] if isinstance(p, tuple) else p) in available
        ]
        if not providers:
            providers = ['CPUExecutionProvider']

        self.session = self._build_session(ort, model_path, providers, opts)
        self.model_path = model_path

        self.input_names = [i.name for i in self.session.get_inputs()]
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.input_shapes = [list(i.shape) for i in self.session.get_inputs()]
        self.input_types = [i.type for i in self.session.get_inputs()]

        self.last_latency_ms = 0.0
        self._infer_count = 0

        if verbose:
            print('[ONNXEngine] %s' % os.path.basename(model_path))
            print('             provider = %s' % self.session.get_providers()[0])
            for name, shape in zip(self.input_names, self.input_shapes):
                print('             input  %-16s %s' % (name, shape))
            for name in self.output_names:
                print('             output %s' % name)

        if warmup_iters > 0:
            self.warmup(warmup_iters, verbose=verbose)

    @staticmethod
    def _build_session(ort, model_path, providers, opts):
        """Thử lần lượt các provider; hỏng cái nào thì bỏ cái đó."""
        last_error = None
        while providers:
            try:
                return ort.InferenceSession(
                    model_path, sess_options=opts, providers=providers
                )
            except Exception as exc:            # pragma: no cover - phụ thuộc máy
                dropped = providers[0]
                name = dropped[0] if isinstance(dropped, tuple) else dropped
                print('[ONNXEngine] %s lỗi (%s), thử provider kế tiếp.' % (name, exc))
                last_error = exc
                providers = providers[1:]
        raise RuntimeError('Không tạo được InferenceSession: %s' % last_error)

    # -- thông tin graph ----------------------------------------------------

    def input_hw(self, index=0):
        """(height, width) của đầu vào ảnh; None nếu chiều là động."""
        shape = self.input_shapes[index]
        if len(shape) != 4:
            return None
        height, width = shape[2], shape[3]
        if not isinstance(height, int) or not isinstance(width, int):
            return None
        return (height, width)

    def _dummy_inputs(self):
        feed = {}
        for name, shape, dtype in zip(
            self.input_names, self.input_shapes, self.input_types
        ):
            dims = [d if isinstance(d, int) and d > 0 else 1 for d in shape]
            if 'int64' in dtype:
                feed[name] = np.zeros(dims, dtype=np.int64)
            elif 'int32' in dtype:
                feed[name] = np.zeros(dims, dtype=np.int32)
            else:
                feed[name] = np.zeros(dims, dtype=np.float32)
        return feed

    def warmup(self, iters=3, verbose=True):
        """Chạy vài lần với tensor rỗng để TensorRT build/nạp engine trước.

        Bắt buộc gọi TRƯỚC hiệu lệnh xuất phát: lần build engine đầu tiên có thể
        mất vài phút, và ngay cả khi đã có cache thì lần nạp đầu vẫn tốn ~1 s.
        """
        feed = self._dummy_inputs()
        t0 = time.time()
        for _ in range(max(1, int(iters))):
            try:
                self.session.run(self.output_names, feed)
            except Exception as exc:            # pragma: no cover
                print('[ONNXEngine] warmup bỏ qua: %s' % exc)
                return
        if verbose:
            print('[ONNXEngine] warmup %d lần trong %.2f s' % (iters, time.time() - t0))

    # -- suy luận -----------------------------------------------------------

    def infer(self, *args, **kwargs):
        """Chạy suy luận.

        Cách gọi:
            engine.infer(tensor)                       # mô hình 1 đầu vào
            engine.infer(image, command)               # theo đúng thứ tự graph
            engine.infer(image_input=img, command_input=cmd)   # theo tên
        Trả về output[0] nếu mô hình chỉ có 1 output, ngược lại trả list.
        """
        if kwargs:
            feed = dict(kwargs)
        else:
            if len(args) != len(self.input_names):
                raise ValueError(
                    'Mô hình cần %d đầu vào (%s) nhưng nhận %d'
                    % (len(self.input_names), self.input_names, len(args))
                )
            feed = dict(zip(self.input_names, args))

        # Tự thêm chiều batch cho tensor ảnh bị thiếu.
        for name, value in list(feed.items()):
            value = np.asarray(value)
            index = self.input_names.index(name)
            rank = len(self.input_shapes[index])
            if value.ndim == rank - 1:
                value = np.expand_dims(value, axis=0)
            feed[name] = value

        start = time.time()
        outputs = self.session.run(self.output_names, feed)
        self.last_latency_ms = (time.time() - start) * 1000.0
        self._infer_count += 1

        return outputs[0] if len(outputs) == 1 else outputs

    @property
    def provider(self):
        providers = self.session.get_providers()
        return providers[0] if providers else 'unknown'
