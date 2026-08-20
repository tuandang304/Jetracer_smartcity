# -*- coding: utf-8 -*-
"""Bám làn bằng xử lý ảnh cổ điển - KHÔNG cần dữ liệu huấn luyện.

Đây là đường chính của bài Smart City khi đội không có dữ liệu để huấn luyện mô
hình quỹ đạo có điều kiện trong báo cáo. Bám đường theo đoạn thẳng là **vòng kín
hoàn toàn**: xe bám tim hành lang chạy được quan sát trực tiếp từ ảnh, có nhớ bề
rộng làn và làm trơn theo thời gian.

Rẽ ở giao lộ thì là **lai vòng hở + vòng kín**, và cần nói thẳng vì sao:

* Lối rẽ chỉ lọt vào khung hình khi xe đã tới rất sát giao lộ. Ở thời điểm cần
  bắt đầu cua, camera vẫn chưa nhìn thấy lối rẽ, nên nếu chỉ nhắm vào khoảng
  trống quan sát được thì xe sẽ phi thẳng qua giao lộ. Vì vậy vẫn phải có một
  **độ lệch ngang cố định** bảo đảm xe thực sự quay (`TURN_LATERAL_OFFSET`).
* Ngay khi lối rẽ hiện ra, hệ thống nhắm hẳn vào khoảng trống thật - phần vòng
  kín tiếp quản và thường kéo xe đi xa hơn mức tối thiểu vòng hở.

Đúng thành phần vòng hở này là thứ báo cáo (Mục I) thay bằng mô hình quỹ đạo có
điều kiện. Không có dữ liệu để huấn luyện mô hình đó thì không thể bỏ nó đi -
chỉ có thể thu nhỏ nó lại và đặt nó dưới sự kiểm soát của FSM.

CĂN CỨ ĐO TỪ ẢNH SA BÀN THẬT (`data/train/images`, 80 frame)
-------------------------------------------------------------
Mặt thảm và sàn văn phòng xung quanh **không tách được bằng độ sáng** (d/σ =
0.21 trên kênh L - vô dụng), nhưng tách rất tốt bằng **kênh a của LAB**
(d/σ = 2.73): thảm xanh-xám a ≈ 131 ± 5, sàn ám hồng a ≈ 148 ± 7. Vì vậy toàn
bộ module này làm việc trên kênh a, không đụng tới độ sáng - nghĩa là nó miễn
nhiễm với bóng đổ và vệt phản chiếu đèn trần, thứ phá hỏng mọi ngưỡng theo
độ sáng trong đúng cái phòng này.

HAI TẦNG NHẬN BIẾT "KHÔNG ĐI ĐƯỢC"
----------------------------------
1. **Vạch cam = tường cứng.** Vạch viền sa bàn là đặc trưng màu mạnh nhất trong
   cảnh (đo được: S ≥ 130 tách rất sạch, S ≥ 170 thì mất vạch). Đây là tín hiệu
   chính. Ở độ phân giải làm việc, vạch chỉ dày 1-2 px nên **bắt buộc phải giãn
   nở** - không giãn thì hành lang rò qua khe hở và tràn ra ngoài sa bàn.
2. **Lệch màu thảm = ra khỏi sa bàn.** Ngưỡng lấy thích nghi từ vùng ngay trước
   mũi xe (chỗ gần như chắc chắn là mặt đường), nên tự bù theo ánh sáng phòng và
   vẫn chạy được nếu sa bàn thi đấu có màu khác.

Ngưỡng thích nghi là điểm mấu chốt: đề bài (Mục 7) nói rõ dataset mẫu **không
giống sa bàn thi đấu**, nên mọi hằng số màu cứng đều sẽ sai ở vòng chung kết.

GIỚI HẠN CẦN BIẾT
-----------------
Waypoint sinh ra trong hệ ảnh đã quy đổi (`lane_model.pixels_to_body`), không
phải hệ mét - phối cảnh làm các điểm ở xa bị nén lại. Điều này chấp nhận được vì
L_d là hằng số tinh chỉnh chứ không phải khoảng cách vật lý (báo cáo, Mục III-C),
nhưng nghĩa là L_d phải chỉnh lại nếu đổi góc nghiêng camera.
"""

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

from . import config


class LaneFollower(object):
    """Bám tim hành lang chạy được; rẽ ở giao lộ theo lệnh do FSM chốt."""

    def __init__(
        self,
        work_size=(160, 120),
        roi_top=0.42,
        num_bands=12,
        colour_k=2.2,
        min_spread=3.0,
        wall_saturation=120,
        wall_dilate=1,
        max_jump=0.30,
        min_width=0.05,
        default_half_width=0.22,
        smooth_alpha=0.45,
    ):
        self.work_size = work_size
        self.roi_top = roi_top
        self.num_bands = num_bands
        self.colour_k = colour_k
        self.min_spread = min_spread
        self.wall_saturation = wall_saturation
        self.wall_dilate = wall_dilate
        self.max_jump = max_jump
        self.min_width = min_width
        # Nửa bề rộng làn dùng khi chỉ nhìn thấy MỘT bên mép đường.
        self.default_half_width = default_half_width
        self.smooth_alpha = smooth_alpha

        self.reset()

    def reset(self):
        self._lane_width = None          # bề rộng làn đã học được
        self._centres = None             # tim đường đã làm trơn theo thời gian
        self.last_bands = []

    # -- nhận biết vùng chạy được ------------------------------------------

    def _masks(self, frame_bgr):
        """(drivable, wall) ở độ phân giải làm việc."""
        width, height = self.work_size
        small = cv2.resize(frame_bgr, (width, height), interpolation=cv2.INTER_AREA)

        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
        a_channel = lab[:, :, 1].astype(np.float32)

        # Mẫu ngay trước mũi xe: coi như chắc chắn là mặt đường.
        seed = a_channel[int(height * 0.86):, int(width * 0.34):int(width * 0.66)]
        median = float(np.median(seed))
        mad = float(np.median(np.abs(seed - median))) * 1.4826
        spread = max(mad, self.min_spread)

        on_mat = np.abs(a_channel - median) <= self.colour_k * spread

        # Vạch biên cam: bão hoà cao. Giãn nở để vạch mảnh trở thành tường liền.
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hue, sat = hsv[:, :, 0], hsv[:, :, 1]
        wall = (
            ((hue <= 20) | (hue >= 165)) & (sat >= self.wall_saturation)
        ).astype(np.uint8)
        if self.wall_dilate > 0:
            size = self.wall_dilate * 2 + 1
            wall = cv2.dilate(wall, np.ones((size, size), np.uint8))

        drivable = on_mat & (wall == 0)
        return drivable, wall, median, spread

    # -- quét hành lang theo hàng ------------------------------------------

    def _scan(self, drivable):
        """Hành lang chứa xe ở từng hàng quét, từ GẦN tới XA.

        Dùng tổng tích luỹ của các pixel bị chặn làm "số hiệu đoạn": trên mỗi
        hàng, mọi pixel cùng một đoạn liên thông sẽ có cùng số hiệu, nên tìm hai
        mép chỉ còn là hai lần `searchsorted` - không cần vòng lặp Python theo
        từng pixel, vốn là thứ ăn hết ngân sách 300 ms.
        """
        height, width = drivable.shape
        top = int(height * self.roi_top)
        rows = np.linspace(height - 2, top, self.num_bands).astype(int)

        run_id = np.cumsum((~drivable).astype(np.int32), axis=1)

        centre = width * 0.5
        bands = []
        for row_index in rows:
            row = drivable[row_index]
            if not row.any():
                bands.append(None)
                continue

            column = int(round(min(max(centre, 0), width - 1)))
            if not row[column]:
                hits = np.nonzero(row)[0]
                column = int(hits[np.argmin(np.abs(hits - column))])

            run = run_id[row_index]
            target = run[column]
            left = int(np.searchsorted(run, target, 'left'))
            right = int(np.searchsorted(run, target, 'right')) - 1
            while left <= right and not row[left]:
                left += 1
            while right >= left and not row[right]:
                right -= 1
            if right < left:
                bands.append(None)
                continue

            span = (right - left + 1) / float(width)
            new_centre = 0.5 * (left + right)
            jumped = bands and abs(new_centre - centre) / width > self.max_jump
            if span < self.min_width or jumped:
                bands.append(None)
                continue

            centre = new_centre
            bands.append({
                'y_norm': row_index / float(height),
                'centre_norm': new_centre / width,
                'left_norm': left / float(width),
                'right_norm': right / float(width),
                'width_norm': span,
                # Mép có thật hay chỉ là rìa ảnh? Rìa ảnh không phải mép đường.
                'left_real': left > 0,
                'right_real': right < width - 1,
            })
        return bands

    # -- suy ra tim làn ----------------------------------------------------

    def _lane_centre(self, band):
        """Tim LÀN từ một dải quét, khác với tim khoảng trống.

        Khi thấy cả hai mép thì hai thứ đó trùng nhau. Khi chỉ thấy một mép -
        trường hợp phổ biến trên sa bàn này, vì vạch cam thường chỉ có một bên -
        thì tim khoảng trống lệch hẳn ra ngoài đường, nên phải dựng lại tim làn
        bằng cách lùi vào nửa bề rộng làn ĐÃ NHỚ từ những lúc thấy đủ hai mép.
        """
        half = self.default_half_width
        if self._lane_width is not None:
            half = self._lane_width * 0.5

        left_real = band['left_real']
        right_real = band['right_real']

        if left_real and right_real:
            return band['centre_norm'], True
        if left_real:
            return band['left_norm'] + half, False
        if right_real:
            return band['right_norm'] - half, False
        return band['centre_norm'], False

    def _update_lane_width(self, bands):
        """Học bề rộng làn từ những dải nhìn thấy đủ hai mép."""
        widths = [
            band['width_norm'] for band in bands
            if band and band['left_real'] and band['right_real']
            and band['width_norm'] < 0.85
        ]
        if not widths:
            return
        measured = float(np.median(widths))
        if self._lane_width is None:
            self._lane_width = measured
        else:
            self._lane_width = 0.8 * self._lane_width + 0.2 * measured

    # -- API ---------------------------------------------------------------

    def analyse(self, frame_bgr, command=None, turn_strength=0.0):
        """Phân tích một khung hình. Trả về dict trạng thái đầy đủ.

        `turn_strength` ∈ [0, 1] do tầng gọi quyết định (xem `runner`), KHÔNG
        phải do module này tự đoán. Đã thử hai cách tự dò giao lộ trên 200 frame
        sa bàn thật - hành lang nở rộng, và tỉ lệ bề rộng xa/gần - cả hai đều
        **không phân biệt được** frame có vạch dừng với frame giữa đoạn đường
        (0.69 so với 0.72). Ship một bộ dò như thế chỉ là trang trí.

        Thời điểm rẽ được lấy từ hai tín hiệu đã kiểm chứng thật: FSM đã chốt
        lệnh từ biển báo (có 19 test), và vạch dừng cho biết đã tới giao lộ.
        """
        empty = {
            'bands': [], 'centres': [], 'lane_width': self._lane_width,
            'confidence': 0.0, 'turn_strength': turn_strength,
        }
        if frame_bgr is None or cv2 is None:
            return empty

        drivable, wall, median, spread = self._masks(frame_bgr)
        bands = self._scan(drivable)
        self.last_bands = bands

        valid = [band for band in bands if band]
        if not valid:
            return empty

        self._update_lane_width(bands)

        command = command or config.DEFAULT_COMMAND
        half = (self._lane_width * 0.5) if self._lane_width else self.default_half_width
        turning = turn_strength > 0.0 and command in ('LEFT', 'RIGHT')

        centres = []
        for index, band in enumerate(bands):
            if band is None:
                centres.append(None)
                continue

            centre, both_sides = self._lane_centre(band)

            # Khi rẽ, điểm nhắm là hợp của HAI thành phần:
            #
            #   1. Độ lệch ngang cố định (vòng hở) - bảo đảm xe THỰC SỰ quay,
            #      kể cả khi lối rẽ chưa lọt vào khung hình. Bắt buộc phải có:
            #      lối rẽ chỉ hiện ra khi xe đã tới rất sát giao lộ, mà lúc cần
            #      bắt đầu cua thì camera vẫn chưa thấy gì.
            #   2. Khoảng trống thật sự quan sát được (vòng kín) - khi đã nhìn
            #      thấy lối rẽ thì nhắm hẳn vào đó, thường xa hơn mức tối thiểu
            #      ở (1), nên xe cua đúng theo lối ra có thật.
            #
            # Càng xa thì nhắm càng mạnh; phần gần vẫn giữ thẳng để xe tiến vào
            # giữa giao lộ rồi mới cua, tránh cắt góc vào mép trong.
            if turning:
                progress = (float(index + 1) / len(bands)) * turn_strength
                if command == 'LEFT':
                    aim = min(centre - config.TURN_LATERAL_OFFSET,
                              band['left_norm'] + half)
                else:
                    aim = max(centre + config.TURN_LATERAL_OFFSET,
                              band['right_norm'] - half)
                centre = (1.0 - progress) * centre + progress * aim

            centres.append(float(np.clip(centre, 0.0, 1.0)))

        centres = self._smooth(centres)

        # Độ tin cậy đếm số dải nhìn thấy MÉP ĐƯỜNG THẬT, không phải số dải tìm
        # được. Một dải mà cả hai mép đều là rìa ảnh nghĩa là xe đang nhìn ra
        # khoảng trống không có đường - vẫn "tìm được dải", nhưng chẳng quan sát
        # được làn nào cả. Đếm theo cách cũ sẽ cho conf = 1.00 đúng lúc xe đã
        # lạc ra ngoài sa bàn, và đó là lúc cần chạy chậm lại nhất.
        observed = [
            band for band in valid if band['left_real'] or band['right_real']
        ]
        confidence = float(len(observed)) / max(1, len(bands))

        return {
            'bands': bands,
            'centres': centres,
            'lane_width': self._lane_width,
            'confidence': confidence,
            'turn_strength': turn_strength,
            'seed_a': median,
            'seed_spread': spread,
        }

    def _smooth(self, centres):
        """Làm trơn theo thời gian, giữ nguyên các dải không quan sát được."""
        if self._centres is None or len(self._centres) != len(centres):
            self._centres = list(centres)
            return list(centres)

        alpha = self.smooth_alpha
        output = []
        for index, value in enumerate(centres):
            previous = self._centres[index]
            if value is None:
                output.append(previous)
            elif previous is None:
                output.append(value)
            else:
                output.append(alpha * value + (1.0 - alpha) * previous)
        self._centres = output
        return output

    def waypoints(self, frame_bgr, command=None, turn_strength=0.0, state=None):
        """Chuỗi waypoint trong hệ thân xe, dùng trực tiếp cho Pure Pursuit."""
        if state is None:
            state = self.analyse(frame_bgr, command, turn_strength)
        points = []
        for band, centre in zip(state['bands'], state['centres']):
            if band is None or centre is None:
                continue
            # y thân xe: đáy ảnh = 0, đỉnh ảnh = 1 (xem lane_model.pixels_to_body).
            points.append((2.0 * centre - 1.0, 1.0 - band['y_norm']))

        if not points:
            return np.zeros((0, 2), dtype=np.float32)
        points.sort(key=lambda p: p[1])
        return np.asarray(points, dtype=np.float32)

    # -- hiệu chỉnh và debug ------------------------------------------------

    def calibrate(self, frame_bgr):
        """Số liệu để chỉnh ngưỡng trên sa bàn thật.

        Chạy với xe đặt giữa một đoạn đường thẳng, nhìn thấy cả hai mép.
        """
        drivable, wall, median, spread = self._masks(frame_bgr)
        bands = self._scan(drivable)
        valid = [band for band in bands if band]
        both = [
            band for band in valid if band['left_real'] and band['right_real']
        ]
        return {
            'seed_a': median,
            'seed_spread': spread,
            'drivable_fraction': float(drivable.mean()),
            'wall_fraction': float(wall.mean()),
            'bands_found': '%d/%d' % (len(valid), len(bands)),
            'bands_with_both_edges': len(both),
            'measured_lane_width': (
                float(np.median([b['width_norm'] for b in both])) if both else None
            ),
        }

    def draw(self, frame_bgr, state):
        """Vẽ hành lang và tim làn lên ảnh debug (tại chỗ)."""
        if cv2 is None or not state or not state.get('bands'):
            return frame_bgr
        height, width = frame_bgr.shape[:2]

        for band, centre in zip(state['bands'], state['centres']):
            if band is None:
                continue
            y = int(band['y_norm'] * height)
            left = int(band['left_norm'] * width)
            right = int(band['right_norm'] * width)
            cv2.line(frame_bgr, (left, y), (right, y), (0, 170, 255), 1)
            for x, real in ((left, band['left_real']), (right, band['right_real'])):
                if real:
                    cv2.circle(frame_bgr, (x, y), 3, (0, 90, 255), -1)
            if centre is not None:
                cv2.circle(
                    frame_bgr, (int(centre * width), y), 4, (0, 255, 0), -1
                )

        if state.get('turn_strength', 0.0) > 0.0:
            cv2.putText(
                frame_bgr, 'RE %.0f%%' % (state['turn_strength'] * 100),
                (width - 130, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 255, 255), 2,
            )
        return frame_bgr


#: Tên cũ, giữ lại để mã đã viết trước đó không hỏng.
OrangeLaneTracker = LaneFollower


def tune(folder, limit=200, montage_path=None, command='STRAIGHT', **overrides):
    """Chạy bộ bám làn trên ảnh SA BÀN THẬT và báo cáo chất lượng.

        python3 -m smart_city.lane_centre <thư_mục_ảnh> --montage /tmp/lane.png

    Ba con số cần nhìn:

    * **độ tin cậy** - tỉ lệ dải quét nhìn thấy mép đường thật. Dưới 0.5 nghĩa là
      ngưỡng màu sai, xe sẽ lái mù.
    * **bề rộng làn** - phải ỔN ĐỊNH giữa các frame. Trên dataset mẫu đo được
      0.40 với IQR 0.37-0.42; nếu trên sa bàn thật nó nhảy loạn thì hành lang
      đang rò ra ngoài đường, hãy tăng `colour_k` xuống hoặc `wall_dilate` lên.
    * **ảnh minh hoạ** - nhìn bằng mắt xem chấm xanh có nằm giữa lòng đường không.
    """
    import glob
    import os

    paths = []
    for extension in ('*.jpg', '*.png'):
        paths.extend(glob.glob(os.path.join(folder, extension)))
    paths = sorted(paths)[:limit]
    if not paths:
        raise IOError('Không có ảnh nào trong %s' % folder)

    rows = []
    for colour_k in (1.8, 2.2, 2.8):
        for wall_dilate in (0, 1, 2):
            settings = dict(colour_k=colour_k, wall_dilate=wall_dilate)
            settings.update(overrides)
            follower = LaneFollower(**settings)

            confidences, widths = [], []
            for path in paths:
                frame = cv2.imread(path)
                if frame is None:
                    continue
                state = follower.analyse(frame, command)
                confidences.append(state['confidence'])
                if state['lane_width']:
                    widths.append(state['lane_width'])

            rows.append({
                'colour_k': colour_k,
                'wall_dilate': wall_dilate,
                'confidence': float(np.median(confidences)) if confidences else 0.0,
                'lane_width': float(np.median(widths)) if widths else 0.0,
                'width_iqr': (
                    float(np.percentile(widths, 75) - np.percentile(widths, 25))
                    if len(widths) > 4 else 0.0
                ),
            })

    print('%-9s %-12s %11s %11s %10s'
          % ('colour_k', 'wall_dilate', 'tin cậy', 'bề rộng', 'IQR'))
    print('-' * 58)
    for row in rows:
        print('%-9.1f %-12d %11.2f %11.2f %10.3f'
              % (row['colour_k'], row['wall_dilate'], row['confidence'],
                 row['lane_width'], row['width_iqr']))
    print('\nChọn dòng có độ tin cậy CAO và IQR bề rộng NHỎ.')

    if montage_path:
        follower = LaneFollower(**overrides)
        tiles = []
        for path in paths[:8]:
            frame = cv2.imread(path)
            if frame is None:
                continue
            state = follower.analyse(frame, command)
            follower.draw(frame, state)
            cv2.putText(
                frame, 'conf=%.2f' % state['confidence'], (8, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2,
            )
            tiles.append(cv2.resize(frame, (320, 240)))
        while len(tiles) < 8:
            tiles.append(np.zeros((240, 320, 3), dtype=np.uint8))
        cv2.imwrite(montage_path, np.vstack([
            np.hstack(tiles[:4]), np.hstack(tiles[4:8]),
        ]))
        print('Ảnh minh hoạ: %s' % montage_path)

    return rows


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(
        description='Hiệu chỉnh bộ bám làn cổ điển trên ảnh sa bàn thật'
    )
    parser.add_argument('folder', help='thư mục ảnh chụp từ sa bàn')
    parser.add_argument('--limit', type=int, default=200)
    parser.add_argument('--montage', help='ghi ảnh minh hoạ ra file')
    parser.add_argument('--command', default='STRAIGHT',
                        choices=config.ROUTE_COMMANDS)
    args = parser.parse_args()

    tune(args.folder, limit=args.limit, montage_path=args.montage,
         command=args.command)
