# -*- coding: utf-8 -*-
"""Ghi log lượt chạy ra CSV - đề bài Mục 7, và là dữ liệu đo cho báo cáo.

Đề bài yêu cầu tám cột (Mục 7) và BTC có quyền đòi log để phân xử khi tranh chấp
điểm hoặc kiểm tra ràng buộc 300 ms (Mục 4.9). Tám cột đó được ghi ĐÚNG TÊN,
đúng thứ tự, ở đầu file:

    timestamp, fps, sign, confidence, decision, latency_ms, control_output, event

Các cột sau đó là phần đo bổ sung phục vụ những số liệu mà báo cáo còn bỏ ngỏ
(Mục V): tách thời gian từng tầng của phương trình (3) và độ trễ đầu-cuối của
phương trình (4).

Thống kê dùng phân vị 99 chứ không dùng trung bình, vì 300 ms là một CẬN TRÊN:
độ trễ trung bình đạt yêu cầu mà đuôi phân phối vượt ngưỡng thì vẫn là vi phạm.
"""

import csv
import io
import os
import time

import numpy as np

from . import config


FIELDS = [
    # Tám cột bắt buộc theo đề bài, Mục 7.
    'timestamp', 'fps', 'sign', 'confidence', 'decision', 'latency_ms',
    'control_output', 'event',
    # Phần đo bổ sung.
    'state', 'command', 'steering', 'throttle', 'stop_line_y',
    'lane_confidence', 'turn_strength',
    't_pre_ms', 't_det_ms', 't_lane_ms', 't_ctrl_ms', 't_loop_ms', 't_e2e_ms',
    'num_detections', 'signs_read', 'elapsed_s',
]


class RunLogger(object):
    """Ghi một dòng CSV cho mỗi chu kỳ điều khiển."""

    def __init__(self, log_dir=None, run_name=None, flush_every=20):
        log_dir = log_dir or config.LOG_DIR
        if not os.path.isdir(log_dir):
            os.makedirs(log_dir)

        run_name = run_name or time.strftime('smartcity_%Y%m%d_%H%M%S')
        self.path = os.path.join(log_dir, run_name + '.csv')
        self.events_path = os.path.join(log_dir, run_name + '_events.csv')

        # UTF-8 tường minh + newline='': log chứa tiếng Việt ("cấm", "đèn đỏ"),
        # mà `open()` mặc định dùng bảng mã của hệ thống - cp1252 trên Windows,
        # ASCII khi locale là C/POSIX. Ghi ký tự có dấu vào đó sẽ ném
        # UnicodeEncodeError NGAY GIỮA LƯỢT CHẠY và làm mất chính cái log mà BTC
        # cần để phân xử. `newline=''` là yêu cầu của module csv.
        self._handle = io.open(self.path, 'w', encoding='utf-8', newline='')
        self._writer = csv.DictWriter(
            self._handle, fieldnames=FIELDS, extrasaction='ignore'
        )
        self._writer.writeheader()

        self._events_handle = io.open(
            self.events_path, 'w', encoding='utf-8', newline=''
        )
        self._events_writer = csv.DictWriter(
            self._events_handle, fieldnames=['time', 'type', 'detail']
        )
        self._events_writer.writeheader()

        self.flush_every = max(1, int(flush_every))
        self._rows = 0
        self.latencies = []
        self.loop_times = []
        self.e2e_times = []

        # FSM đo thời gian bằng đồng hồ đơn điệu (không nhảy khi hệ thống chỉnh
        # giờ), nhưng BTC cần mốc thời gian thực để đối chiếu với video và biên
        # bản. Ghi lại độ lệch một lần để quy đổi khi ghi sự kiện.
        self._mono_ref = time.monotonic()
        self._wall_ref = time.time()

    def to_wall_clock(self, monotonic_time):
        """Đổi mốc đơn điệu của FSM sang thời gian thực."""
        return self._wall_ref + (monotonic_time - self._mono_ref)

    # -- ghi ----------------------------------------------------------------

    def log_cycle(self, row):
        """Ghi một chu kỳ. `row` là dict với các khoá trong FIELDS."""
        self._writer.writerow(row)
        self._rows += 1

        if row.get('latency_ms') is not None:
            self.latencies.append(float(row['latency_ms']))
        if row.get('t_loop_ms') is not None:
            self.loop_times.append(float(row['t_loop_ms']))
        if row.get('t_e2e_ms') is not None:
            self.e2e_times.append(float(row['t_e2e_ms']))

        if self._rows % self.flush_every == 0:
            self._handle.flush()

    def log_events(self, events):
        for event in events or []:
            self._events_writer.writerow({
                'time': '%.3f' % self.to_wall_clock(event['time']),
                'type': event['type'],
                'detail': event['detail'],
            })
        if events:
            self._events_handle.flush()

    # -- thống kê -----------------------------------------------------------

    @staticmethod
    def _percentile(values, percentile):
        if not values:
            return 0.0
        return float(np.percentile(np.asarray(values, dtype=np.float64), percentile))

    def summary(self):
        loop = self.loop_times
        fps = [1000.0 / t for t in loop if t > 0]
        return {
            'cycles': self._rows,
            'loop_ms_median': self._percentile(loop, 50),
            'loop_ms_p99': self._percentile(loop, 99),
            'fps_median': self._percentile(fps, 50),
            'fps_p5': self._percentile(fps, 5),
            'latency_ms_p99': self._percentile(self.latencies, 99),
            'e2e_ms_p99': self._percentile(self.e2e_times, 99),
            'e2e_budget_ms': config.LATENCY_BUDGET_MS,
            'e2e_within_budget': (
                self._percentile(self.e2e_times, 99) <= config.LATENCY_BUDGET_MS
                if self.e2e_times else None
            ),
        }

    def close(self, extra_summary=None):
        summary = self.summary()
        if extra_summary:
            summary.update(extra_summary)

        summary_path = self.path.replace('.csv', '_summary.csv')
        with io.open(summary_path, 'w', encoding='utf-8', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(['metric', 'value'])
            for key in sorted(summary):
                writer.writerow([key, summary[key]])

        self._handle.close()
        self._events_handle.close()
        return summary


def load_run(path):
    """Đọc lại một file log để chấm điểm hoặc phân tích ngoại tuyến."""
    with io.open(path, 'r', encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))
