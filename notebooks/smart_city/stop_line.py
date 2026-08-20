# -*- coding: utf-8 -*-
"""Phát hiện vạch dừng bằng xử lý ảnh cổ điển (không dùng mạng nơ-ron).

Đề bài phạt hai mức khác nhau quanh cái vạch này (Mục 4.8):

* **Vượt đèn đỏ** -> hủy cả lượt chạy.
* **Không dừng trước vạch dừng khi gặp đèn đỏ** -> -10 điểm/lần.

Nên xe cần biết vạch đang ở đâu, chứ không chỉ biết đèn đang đỏ. Việc này cố ý
KHÔNG dùng mạng nơ-ron: trên Jetson Nano hai engine TensorRT đã chiếm gần hết
ngân sách bộ nhớ và thời gian (báo cáo, Mục VI), thêm engine thứ ba sẽ phá vỡ
ràng buộc 300 ms. Vạch dừng là một dải trắng nằm ngang trên nền đường tối - đặc
trưng đủ mạnh để một bộ lọc theo hàng xử lý gọn trong khoảng 1-2 ms.

Cách làm: cắt nửa dưới ảnh, tách pixel sáng - bão hoà thấp (trắng, không màu),
đếm số pixel trắng trên từng hàng, rồi tìm dải hàng liên tiếp có đủ độ rộng.
Đếm TỔNG số pixel mỗi hàng chứ không đếm đoạn chạy dài nhất, để vạch vẫn nhận
ra được khi xe tiến vào giao lộ hơi chéo và vạch bị nghiêng trong ảnh.

Vạch tim đường đứt khúc của bài Speed Track chạy DỌC theo ảnh nên chỉ chiếm vài
pixel trên mỗi hàng - tự nhiên bị ngưỡng độ rộng loại bỏ.
"""

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

from . import config


class StopLineDetector(object):
    """Tìm vạch dừng gần xe nhất trong nửa dưới khung hình."""

    def __init__(
        self,
        roi_top=0.55,
        min_coverage=0.12,
        min_spread=0.55,
        min_contrast=35.0,
        min_thickness_px=3,
        max_thickness_frac=0.18,
        min_value=150,
        max_saturation=90,
        smooth_rows=3,
    ):
        # Chỉ xét phần dưới khung hình. Vạch dừng chỉ có ý nghĩa khi đã ở gần
        # (ngưỡng quyết định là y = 0.72 và 0.88), còn nửa trên ảnh toàn là hậu
        # cảnh phòng lab - bàn ghế, tường sáng, phản chiếu - và chính hậu cảnh đó
        # tạo ra các dải sáng rộng gây báo động giả.
        self.roi_top = roi_top
        # Đo trên ảnh sa bàn thật: dải vạch sang đường chỉ phủ 21-33% chiều rộng
        # ảnh (vì là nét ĐỨT), nhưng TRẢI RỘNG tới 91-97%. Độ phủ một mình sẽ bỏ
        # sót vạch; độ trải mới là đặc trưng phân biệt. Một vật trắng lạc trong
        # khung hình có độ phủ tương đương nhưng độ trải rất nhỏ.
        self.min_coverage = min_coverage
        self.min_spread = min_spread
        # Tương phản cục bộ: vạch sơn là dải SÁNG trên nền đường TỐI, nên các
        # hàng ngay trên và dưới nó phải tối hơn hẳn. Một mảng sáng của hậu cảnh
        # không có cấu trúc đó - đây là bộ lọc mạnh nhất chống báo động giả.
        self.min_contrast = min_contrast
        self.min_thickness_px = min_thickness_px
        self.max_thickness_frac = max_thickness_frac
        self.min_value = min_value
        self.max_saturation = max_saturation
        self.smooth_rows = max(1, int(smooth_rows))

    # -- nội bộ -------------------------------------------------------------

    def _white_mask(self, roi_bgr):
        """Mặt nạ pixel trắng: sáng và bão hoà thấp, ngưỡng tự thích nghi."""
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        saturation = hsv[:, :, 1]
        value = hsv[:, :, 2]

        # Ngưỡng thích nghi theo cảnh: đủ để bám được cả sàn sáng lẫn sàn tối,
        # nhưng không bao giờ tụt xuống dưới `min_value` (nền đường tối cũng có
        # lúc trung bình khá cao khi bị đèn trần rọi thẳng).
        adaptive = float(value.mean()) + 2.0 * float(value.std())
        threshold = max(self.min_value, min(240.0, adaptive))

        mask = (value >= threshold) & (saturation <= self.max_saturation)
        return mask

    @staticmethod
    def _bands(flags):
        """Các đoạn chỉ số liên tiếp True trong mảng bool -> [(start, end), ...]."""
        bands = []
        start = None
        for index, flag in enumerate(flags):
            if flag and start is None:
                start = index
            elif not flag and start is not None:
                bands.append((start, index - 1))
                start = None
        if start is not None:
            bands.append((start, len(flags) - 1))
        return bands

    @staticmethod
    def _contrast(value, start, end, columns):
        """Độ sáng của dải trừ đi độ sáng của mặt đường ngay trên và dưới nó."""
        thickness = end - start + 1
        margin = max(3, thickness)
        rows = value.shape[0]

        above = value[max(0, start - margin):start, :]
        below = value[end + 1:min(rows, end + 1 + margin), :]
        context = [patch for patch in (above, below) if patch.size]
        if not context:
            return 0.0

        band = value[start:end + 1, columns]
        context_mean = float(np.mean([float(patch.mean()) for patch in context]))
        return float(band.mean()) - context_mean

    # -- API ----------------------------------------------------------------

    def detect(self, frame_bgr):
        """Trả về dict mô tả vạch dừng gần nhất.

        {'found': bool, 'y_norm': float, 'width_frac': float, 'spread': float,
         'thickness_norm': float}

        `y_norm` là toạ độ y (chuẩn hoá theo chiều cao ảnh gốc) của MÉP DƯỚI
        vạch - tức là mép gần đầu xe nhất. Càng gần 1.0 thì vạch càng sát xe.
        """
        empty = {'found': False, 'y_norm': 0.0, 'width_frac': 0.0,
                 'spread': 0.0, 'thickness_norm': 0.0}
        if frame_bgr is None or cv2 is None:
            return empty

        height, width = frame_bgr.shape[:2]
        top = int(height * self.roi_top)
        roi = frame_bgr[top:, :]
        if roi.size == 0:
            return empty

        value = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)[:, :, 2].astype(np.float32)
        mask = self._white_mask(roi)
        counts = mask.sum(axis=1).astype(np.float32)

        if self.smooth_rows > 1:
            kernel = np.ones(self.smooth_rows, dtype=np.float32) / self.smooth_rows
            counts = np.convolve(counts, kernel, mode='same')

        bands = self._bands(counts >= (self.min_coverage * width))
        if not bands:
            return empty

        max_thickness = self.max_thickness_frac * height
        candidates = []
        for start, end in bands:
            thickness = end - start + 1
            if not (self.min_thickness_px <= thickness <= max_thickness):
                continue

            # Độ trải ngang: gộp các cột trắng của cả dải rồi đo khoảng cách
            # giữa cột trái nhất và cột phải nhất. Nét đứt vẫn cho độ trải lớn.
            columns = np.nonzero(mask[start:end + 1, :].any(axis=0))[0]
            if columns.size == 0:
                continue
            spread = float(columns[-1] - columns[0]) / float(width)
            if spread < self.min_spread:
                continue

            contrast = self._contrast(value, start, end, columns)
            if contrast < self.min_contrast:
                continue

            candidates.append((start, end, spread))

        if not candidates:
            return empty

        # Vạch gần xe nhất = dải nằm thấp nhất trong ảnh.
        start, end, spread = max(candidates, key=lambda band: band[1])

        return {
            'found': True,
            'y_norm': float(top + end) / float(height),
            'width_frac': float(counts[start:end + 1].max()) / float(width),
            'spread': spread,
            'thickness_norm': float(end - start + 1) / float(height),
        }

    def draw(self, frame_bgr, result):
        """Vẽ vạch đã tìm thấy lên ảnh debug (tại chỗ)."""
        if not result or not result.get('found') or cv2 is None:
            return frame_bgr
        height, width = frame_bgr.shape[:2]
        y = int(result['y_norm'] * height)
        colour = (0, 165, 255) if result['y_norm'] < config.STOP_LINE_TRIGGER_Y \
            else (0, 0, 255)
        cv2.line(frame_bgr, (0, y), (width - 1, y), colour, 2)
        cv2.putText(
            frame_bgr, 'stop-line y=%.2f' % result['y_norm'],
            (8, max(y - 8, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 2,
        )
        return frame_bgr


def tune(folder, limit=200, montage_path=None, **overrides):
    """Quét tham số trên một thư mục ảnh CHỤP TỪ SA BÀN THẬT.

        python -m smart_city.stop_line <thư_mục_ảnh>

    Ngưỡng mặc định được đo trên `data/train/images`, mà chính đề bài (Mục 7) đã
    cảnh báo là KHÔNG giống sa bàn thi đấu: ánh sáng, độ phơi sáng và cân bằng
    trắng đều sẽ khác. Hãy quay một đoạn xe tiến vào giao lộ trên sa bàn thật,
    tách frame ra rồi chạy lệnh trên; chọn bộ tham số cho tỉ lệ phát hiện cao ở
    các frame gần vạch và thấp ở các frame giữa đoạn đường.
    """
    import glob
    import os

    paths = []
    for extension in ('*.jpg', '*.png'):
        paths.extend(glob.glob(os.path.join(folder, extension)))
    paths = sorted(paths)[:limit]
    if not paths:
        raise IOError('Không có ảnh nào trong %s' % folder)

    grid = []
    for spread in (0.45, 0.55, 0.70):
        for contrast in (20.0, 35.0, 50.0):
            settings = dict(min_spread=spread, min_contrast=contrast)
            settings.update(overrides)
            detector = StopLineDetector(**settings)

            hits, near, ys = 0, 0, []
            for path in paths:
                frame = cv2.imread(path)
                if frame is None:
                    continue
                result = detector.detect(frame)
                if result['found']:
                    hits += 1
                    ys.append(result['y_norm'])
                    if result['y_norm'] >= config.STOP_LINE_TRIGGER_Y:
                        near += 1
            grid.append({
                'min_spread': spread,
                'min_contrast': contrast,
                'detected': hits,
                'near_trigger': near,
                'median_y': float(np.median(ys)) if ys else 0.0,
            })

    print('%-12s %-13s %10s %13s %10s'
          % ('min_spread', 'min_contrast', 'phát hiện', 'y>=trigger', 'y trung vị'))
    print('-' * 62)
    for row in grid:
        print('%-12.2f %-13.1f %10s %13d %10.2f'
              % (row['min_spread'], row['min_contrast'],
                 '%d/%d' % (row['detected'], len(paths)),
                 row['near_trigger'], row['median_y']))

    if montage_path:
        detector = StopLineDetector(**overrides)
        tiles = []
        for path in paths[:8]:
            frame = cv2.imread(path)
            if frame is None:
                continue
            detector.draw(frame, detector.detect(frame))
            tiles.append(cv2.resize(frame, (320, 240)))
        while len(tiles) < 8:
            tiles.append(np.zeros((240, 320, 3), dtype=np.uint8))
        cv2.imwrite(montage_path, np.vstack([
            np.hstack(tiles[:4]), np.hstack(tiles[4:8]),
        ]))
        print('\nẢnh minh hoạ: %s' % montage_path)

    return grid


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(
        description='Hiệu chỉnh bộ dò vạch dừng trên ảnh sa bàn thật'
    )
    parser.add_argument('folder', help='thư mục ảnh chụp từ sa bàn')
    parser.add_argument('--limit', type=int, default=200)
    parser.add_argument('--montage', help='ghi ảnh minh hoạ ra file')
    parser.add_argument('--roi-top', type=float, default=0.55)
    args = parser.parse_args()

    tune(args.folder, limit=args.limit, montage_path=args.montage,
         roi_top=args.roi_top)
