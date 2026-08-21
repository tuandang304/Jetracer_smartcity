# -*- coding: utf-8 -*-
"""Gán nhãn quỹ đạo trên ảnh `data/lane_following` để train mô hình có điều kiện.

Ảnh trong `data/lane_following/{free,blocked}` là frame camera thật của sa bàn và
đã ở đúng 224x224 = `config.LANE_INPUT_SIZE`, nên dùng lại được ngay. Nhãn
`free`/`blocked` cũ (phân loại né vật cản kiểu JetBot) KHÔNG dùng tới - ở đây gán
nhãn lại từ đầu bằng 5 waypoint cho từng lệnh tuyến đường.

BA ĐIỀU CẦN BIẾT TRƯỚC KHI BỎ CÔNG GÁN NHÃN
-------------------------------------------
1. **`blocked` mới là chỗ chứa frame giao lộ.** Xem lại bằng mắt: phần lớn ảnh
   `blocked` là xe đang nhìn vào mép sa bàn, chỗ đường cụt hoặc ngã ba - đúng
   những frame mà LEFT và RIGHT cho ra hai quỹ đạo khác nhau. Ảnh `free` gần như
   toàn đoạn thẳng, chỉ sinh được nhãn STRAIGHT. Bỏ `blocked` đi là vứt mất toàn
   bộ tín hiệu điều kiện hoá. Vài ảnh `blocked` là vật cản thật (ổ điện, dây)
   nằm trên đường - luật Smart City không có xử lý vật cản, bấm `x` bỏ qua.

2. **Cùng một ảnh giao lộ phải gán NHIỀU lệnh.** Ở frame ngã ba, gán cả LEFT lẫn
   RIGHT (và STRAIGHT nếu đi thẳng được) trên CÙNG một ảnh. Đó là toàn bộ lý do
   mô hình có đầu vào lệnh. Nếu mọi ảnh chỉ mang một nhãn STRAIGHT thì 32 chiều
   lệnh bị 512 chiều thị giác lấn át, `lane_model.command_efficacy()` ra gần 0,
   và chế độ hỏng chỉ lộ ra khi xe phi thẳng qua giao lộ giữa lượt thi.

3. **Gợi ý tự động chỉ là bàn đạp, không phải nhãn.** `--prelabel` mồi sẵn
   waypoint bằng chính bộ bám làn cổ điển (`lane_centre.py`). Bấm `n` nhận hết
   mà không nhìn thì mô hình chỉ học lại đúng bộ bám làn cổ điển và không thể
   tốt hơn nó - công gán nhãn coi như bỏ. Giá trị nằm ở những frame bạn PHẢI
   sửa, nên gợi ý luôn được đánh dấu SUGGESTED trên banner và `n` sẽ KHÔNG lưu
   một gợi ý chưa được xác nhận.

QUY ƯỚC TOẠ ĐỘ
--------------
JSON lưu toạ độ PIXEL trên ảnh gốc, đúng định dạng `lane_model.TrajectoryDataset`
đọc được. Phép quy đổi sang hệ thân xe nằm ở `lane_model.pixels_to_body()` và
chỉ ở đó. Waypoint bấm theo thứ tự GẦN -> XA (từ đáy ảnh đi lên), khớp thứ tự
`lane_centre.waypoints()` sinh ra lúc chạy thật.

QUY TRÌNH
---------
    cd notebooks

    # 1. Gom ảnh ra thư mục làm việc riêng (không đụng vào data gốc)
    python3 -m smart_city.label_lane prepare

    # 2. Gán nhãn
    python3 -m smart_city.label_lane label ../data/lane_waypoints --prelabel

    # 3. Kiểm lại TRƯỚC khi train
    python3 -m smart_city.label_lane stats ../data/lane_waypoints \
            --montage /tmp/labels.png

    # 4. Train + xuất ONNX
    python3 -m smart_city.lane_model ../data/lane_waypoints \
            --epochs 60 --freeze --onnx ../models/lane_conditioned.onnx

PHÍM TẮT
--------
    chuột trái   thêm waypoint (tối đa 5, theo thứ tự gần -> xa)
    chuột phải   bỏ waypoint vừa bấm
    1 / 2 / 3    đổi lệnh LEFT / STRAIGHT / RIGHT
    s            lưu nhãn cho lệnh đang chọn
    r            xoá hết waypoint đang bấm
    d            xoá file nhãn của lệnh đang chọn
    x            đánh dấu bỏ qua ảnh này (vật cản, ảnh mờ, không thấy đường)
    n / p        ảnh sau / ảnh trước (n tự lưu nếu đủ 5 điểm do người bấm)
                 bấm đủ 5 điểm là tự lưu nhưng VẪN Ở LẠI ảnh, để còn gán
                 tiếp lệnh thứ hai cho frame giao lộ
    u            nhảy tới ảnh chưa có nhãn nào
    q / Esc      thoát
"""

import glob
import json
import os
import shutil

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

from . import config
from .lane_centre import LaneFollower


IMAGE_EXTENSIONS = ('*.jpg', '*.jpeg', '*.png')

#: Ảnh bị đánh dấu bỏ qua. Hậu tố này không khớp bất kỳ lệnh nào trong
#: ROUTE_COMMANDS nên `TrajectoryDataset` bỏ qua file, không cần sửa gì bên đó.
SKIP_SUFFIX = '_SKIP.json'

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
DEFAULT_SOURCES = (
    os.path.join(_REPO_ROOT, 'data', 'lane_following', 'free'),
    os.path.join(_REPO_ROOT, 'data', 'lane_following', 'blocked'),
)
DEFAULT_DATASET = os.path.join(_REPO_ROOT, 'data', 'lane_waypoints')


def collect_images(folders):
    """Mọi ảnh trong các thư mục đã cho, sắp xếp ổn định."""
    paths = []
    for folder in folders:
        for extension in IMAGE_EXTENSIONS:
            paths.extend(glob.glob(os.path.join(folder, extension)))
    return sorted(paths)


# ---------------------------------------------------------------------------
# Bước 1 - gom ảnh ra thư mục làm việc
# ---------------------------------------------------------------------------

def prepare(sources=None, out_dir=None, limit=None):
    """Chép ảnh vào thư mục làm việc, tên có tiền tố cho biết nguồn.

    Chép chứ không gán nhãn tại chỗ, vì `data/lane_following` còn là dữ liệu của
    bộ phân loại cũ - trộn file JSON vào đó sẽ làm bẩn cả hai. Tiền tố `free_` /
    `blocked_` giữ lại nguồn gốc, và đó là thông tin có ích: `blocked_*` chính là
    nhóm ảnh cần gán nhiều lệnh.
    """
    sources = list(sources or DEFAULT_SOURCES)
    out_dir = out_dir or DEFAULT_DATASET
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)

    copied, skipped = 0, 0
    for folder in sources:
        if not os.path.isdir(folder):
            print('[prepare] bỏ qua, không có thư mục: %s' % folder)
            continue
        prefix = os.path.basename(os.path.normpath(folder))
        paths = collect_images([folder])
        if limit:
            paths = paths[:limit]
        for path in paths:
            target = os.path.join(
                out_dir, '%s_%s' % (prefix, os.path.basename(path))
            )
            if os.path.exists(target):
                skipped += 1
                continue
            shutil.copy2(path, target)
            copied += 1
        print('[prepare] %-8s %4d ảnh' % (prefix, len(paths)))

    total = len(collect_images([out_dir]))
    print('[prepare] chép %d ảnh mới, bỏ qua %d ảnh đã có.' % (copied, skipped))
    print('[prepare] thư mục làm việc: %s (%d ảnh)' % (out_dir, total))
    print('[prepare] bước tiếp: python3 -m smart_city.label_lane label %s '
          '--prelabel' % out_dir)
    return out_dir


# ---------------------------------------------------------------------------
# Bước 2 - gán nhãn
# ---------------------------------------------------------------------------

class TrajectoryLabeler(object):
    """GUI bấm 5 waypoint mỗi ảnh cho từng lệnh tuyến đường.

    Ảnh 224x224 quá nhỏ để bấm chính xác nên khung hiển thị được phóng to
    `scale` lần; toạ độ lưu xuống JSON vẫn là pixel của ảnh GỐC.
    """

    WINDOW = 'Smart City - trajectory labeler'

    def __init__(self, dataset_dir, scale=3, prelabel=False, auto_advance=False):
        if cv2 is None:
            raise ImportError('Cần opencv-python để chạy công cụ gán nhãn.')

        self.dataset_dir = os.path.abspath(dataset_dir)
        self.paths = collect_images([self.dataset_dir])
        if not self.paths:
            raise IOError('Không có ảnh nào trong %s' % self.dataset_dir)

        self.scale = max(1, int(scale))
        self.auto_advance = auto_advance
        self.follower = LaneFollower() if prelabel else None

        self.index = 0
        self.command = config.DEFAULT_COMMAND
        self.points = []
        self.suggested = False
        self.image = None

    # -- đường dẫn nhãn ----------------------------------------------------

    def _json_path(self, command=None, index=None):
        index = self.index if index is None else index
        base = os.path.splitext(self.paths[index])[0]
        return '%s_%s.json' % (base, command or self.command)

    def _skip_path(self, index=None):
        index = self.index if index is None else index
        return os.path.splitext(self.paths[index])[0] + SKIP_SUFFIX

    def _load(self, command):
        path = self._json_path(command)
        if not os.path.exists(path):
            return []
        try:
            with open(path, 'r') as handle:
                data = json.load(handle)
        except (ValueError, IOError):
            return []
        return [
            tuple(int(value) for value in point)
            for point in data.get('waypoints', [])
        ]

    def _labelled_commands(self, index=None):
        return [
            command for command in config.ROUTE_COMMANDS
            if os.path.exists(self._json_path(command, index))
        ]

    # -- gợi ý từ bộ bám làn cổ điển ---------------------------------------

    def _suggest(self):
        """Mồi waypoint bằng `lane_centre`. PHẢI kiểm bằng mắt trước khi nhận."""
        if self.follower is None or self.image is None:
            return []
        # Reset trước mỗi ảnh: các frame ở đây rời rạc, làm trơn theo thời gian
        # giữa hai ảnh không liên quan chỉ sinh ra nhãn sai.
        self.follower.reset()
        state = self.follower.analyse(self.image, self.command)

        pairs = [
            (band, centre)
            for band, centre in zip(state['bands'], state['centres'])
            if band is not None and centre is not None
        ]
        if len(pairs) < config.NUM_WAYPOINTS:
            return []

        height, width = self.image.shape[:2]
        points = []
        for position in np.linspace(0, len(pairs) - 1, config.NUM_WAYPOINTS):
            band, centre = pairs[int(position)]
            points.append((
                int(round(centre * (width - 1))),
                int(round(band['y_norm'] * (height - 1))),
            ))
        return points

    # -- hiển thị ----------------------------------------------------------

    def _mouse(self, event, x, y, flags, param):
        if self.image is None:
            return
        height, width = self.image.shape[:2]

        if event == cv2.EVENT_LBUTTONDOWN:
            if self.suggested:
                # Bấm chuột lên một gợi ý nghĩa là muốn tự bấm lại từ đầu.
                self.points = []
                self.suggested = False
            if len(self.points) >= config.NUM_WAYPOINTS:
                return
            self.points.append((
                int(min(max(x // self.scale, 0), width - 1)),
                int(min(max(y // self.scale, 0), height - 1)),
            ))
            if len(self.points) == config.NUM_WAYPOINTS:
                # Lưu ngay nhưng Ở LẠI ảnh: frame giao lộ cần gán tiếp lệnh thứ
                # hai trên cùng ảnh này. Nhảy sang ảnh khác ngay sau điểm thứ 5
                # là cách chắc chắn nhất để quên mất chuyện đó.
                self._save()
                if self.auto_advance:
                    self._go(1)
        elif event == cv2.EVENT_RBUTTONDOWN and self.points:
            self.points.pop()
            self.suggested = False

    def _draw(self):
        if self.image is None:
            return
        canvas = cv2.resize(
            self.image, None, fx=self.scale, fy=self.scale,
            interpolation=cv2.INTER_NEAREST,
        )
        scaled = [(x * self.scale, y * self.scale) for x, y in self.points]

        # Gợi ý chưa xác nhận vẽ màu cam để không nhầm với nhãn của người.
        colour = (0, 165, 255) if self.suggested else (0, 235, 0)
        for first, second in zip(scaled, scaled[1:]):
            cv2.line(canvas, first, second, (0, 255, 255), 2)
        for number, point in enumerate(scaled, start=1):
            cv2.circle(canvas, point, 6, colour, -1)
            cv2.putText(canvas, str(number), (point[0] + 8, point[1] + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        height, width = canvas.shape[:2]
        done = self._labelled_commands()
        banner = '[%d/%d] %s | WP %d/%d | saved: %s%s%s' % (
            self.index + 1, len(self.paths), self.command,
            len(self.points), config.NUM_WAYPOINTS,
            ','.join(done) if done else '-',
            '  SUGGESTED' if self.suggested else '',
            '  SKIPPED' if os.path.exists(self._skip_path()) else '',
        )
        cv2.rectangle(canvas, (0, 0), (width, 26), (30, 30, 30), -1)
        cv2.putText(canvas, banner, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 255, 0), 1)

        # Vừa lưu xong là đúng lúc phải nhắc chuyện gán lệnh thứ hai.
        if done and len(self.points) == config.NUM_WAYPOINTS:
            hint = 'saved. junction? press 1/2/3 for another command - n = next image'
            tint = (0, 200, 255)
        else:
            hint = '1/2/3 cmd  s save  r reset  d del  x skip  n/p move  u todo  q quit'
            tint = (200, 200, 200)
        cv2.rectangle(canvas, (0, height - 24), (width, height), (30, 30, 30), -1)
        cv2.putText(canvas, hint, (6, height - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, tint, 1)
        cv2.imshow(self.WINDOW, canvas)

    # -- thao tác ----------------------------------------------------------

    def _open(self):
        self.image = cv2.imread(self.paths[self.index])
        if self.image is None:
            print('[!] không đọc được %s' % self.paths[self.index])
            return
        self.points = self._load(self.command)
        self.suggested = False
        if not self.points:
            suggestion = self._suggest()
            if suggestion:
                self.points = suggestion
                self.suggested = True

    def _go(self, step):
        self.index = int(min(max(self.index + step, 0), len(self.paths) - 1))
        self._open()

    def _set_command(self, command):
        self.command = command
        self._open()
        print('[*] lệnh: %s' % command)

    def _save(self):
        if len(self.points) != config.NUM_WAYPOINTS:
            print('[!] cần đúng %d waypoint, hiện có %d.'
                  % (config.NUM_WAYPOINTS, len(self.points)))
            return False
        path = self._json_path()
        with open(path, 'w') as handle:
            json.dump({
                'image_path': os.path.basename(self.paths[self.index]),
                'route_command': self.command,
                'waypoints': [list(point) for point in self.points],
            }, handle, indent=2)
        self.suggested = False
        print('[+] %s' % os.path.basename(path))
        return True

    def _delete(self):
        path = self._json_path()
        if os.path.exists(path):
            os.remove(path)
            print('[-] xoá %s' % os.path.basename(path))
        self.points = []
        self.suggested = False

    def _toggle_skip(self):
        path = self._skip_path()
        if os.path.exists(path):
            os.remove(path)
            print('[*] bỏ đánh dấu skip.')
            return
        with open(path, 'w') as handle:
            json.dump({
                'image_path': os.path.basename(self.paths[self.index]),
                'skipped': True,
            }, handle, indent=2)
        print('[*] bỏ qua ảnh này.')
        self._go(1)

    def _next_unlabelled(self):
        for step in range(1, len(self.paths) + 1):
            candidate = (self.index + step) % len(self.paths)
            if self._labelled_commands(candidate):
                continue
            if os.path.exists(self._skip_path(candidate)):
                continue
            self.index = candidate
            self._open()
            return
        print('[*] mọi ảnh đều đã có nhãn hoặc đã bỏ qua.')

    def run(self):
        cv2.namedWindow(self.WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(self.WINDOW, self._mouse)
        self._open()
        print(__doc__[__doc__.index('PHÍM TẮT'):])

        actions = {
            ord('1'): lambda: self._set_command('LEFT'),
            ord('2'): lambda: self._set_command('STRAIGHT'),
            ord('3'): lambda: self._set_command('RIGHT'),
            ord('s'): self._save,
            ord('d'): self._delete,
            ord('x'): self._toggle_skip,
            ord('u'): self._next_unlabelled,
            ord('p'): lambda: self._go(-1),
            81: lambda: self._go(-1),
        }

        while True:
            self._draw()
            key = cv2.waitKey(20) & 0xFF
            if key in (ord('q'), 27):
                break
            if key == ord('r'):
                self.points = []
                self.suggested = False
            elif key in (ord('n'), 83):
                # Gợi ý chưa xác nhận thì KHÔNG lưu - xem điều 3 ở đầu file.
                if (len(self.points) == config.NUM_WAYPOINTS
                        and not self.suggested):
                    self._save()
                self._go(1)
            elif key in actions:
                actions[key]()

        cv2.destroyAllWindows()
        summarise(self.dataset_dir)


def label(dataset_dir=None, scale=3, prelabel=False, auto_advance=False):
    """Mở GUI gán nhãn trên thư mục làm việc."""
    labeler = TrajectoryLabeler(
        dataset_dir or DEFAULT_DATASET,
        scale=scale, prelabel=prelabel, auto_advance=auto_advance,
    )
    labeler.run()
    return labeler


# ---------------------------------------------------------------------------
# Bước 3 - kiểm nhãn trước khi train
# ---------------------------------------------------------------------------

def summarise(dataset_dir):
    """Đọc nhãn, in thống kê và cảnh báo. Không cần cv2."""
    dataset_dir = os.path.abspath(dataset_dir)
    images = collect_images([dataset_dir])

    per_image = {}
    broken = []
    for json_path in sorted(glob.glob(os.path.join(dataset_dir, '*.json'))):
        if json_path.endswith(SKIP_SUFFIX):
            continue
        try:
            with open(json_path, 'r') as handle:
                item = json.load(handle)
        except (ValueError, IOError):
            broken.append((json_path, 'không đọc được JSON'))
            continue

        name = item.get('image_path', '')
        waypoints = item.get('waypoints') or []
        command = item.get('route_command')
        if not os.path.exists(os.path.join(dataset_dir, name)):
            broken.append((json_path, 'thiếu ảnh %s' % name))
        elif len(waypoints) != config.NUM_WAYPOINTS:
            broken.append((json_path, 'có %d waypoint' % len(waypoints)))
        elif command not in config.ROUTE_COMMANDS:
            broken.append((json_path, 'lệnh lạ: %r' % command))
        else:
            per_image.setdefault(name, set()).add(command)

    counts = {name: 0 for name in config.ROUTE_COMMANDS}
    for commands in per_image.values():
        for command in commands:
            counts[command] += 1

    skipped = len(glob.glob(os.path.join(dataset_dir, '*' + SKIP_SUFFIX)))
    multimodal = sum(1 for commands in per_image.values() if len(commands) >= 2)

    stats = {
        'images': len(images),
        'labelled_images': len(per_image),
        'labels': sum(len(commands) for commands in per_image.values()),
        'per_command': counts,
        'multimodal_images': multimodal,
        'skipped': skipped,
        'broken': broken,
    }

    print('\nThư mục   : %s' % dataset_dir)
    remaining = max(0, stats['images'] - stats['labelled_images'] - skipped)
    print('Ảnh       : %d  (đã gán %d, bỏ qua %d, còn lại %d)'
          % (stats['images'], stats['labelled_images'], skipped, remaining))
    print('Tổng nhãn : %d' % stats['labels'])
    print('Theo lệnh : ' + '  '.join(
        '%s=%d' % (name, counts[name]) for name in config.ROUTE_COMMANDS
    ))
    print('Ảnh có >=2 lệnh: %d   <- con số quyết định command-efficacy'
          % multimodal)

    if broken:
        print('\nNhãn hỏng (%d):' % len(broken))
        for path, reason in broken[:10]:
            print('  %s - %s' % (os.path.basename(path), reason))

    warnings = []
    if stats['labels'] < 300:
        warnings.append(
            'Dưới 300 nhãn thì ResNet-18 sẽ học thuộc lòng. Gán thêm, và train '
            'với --freeze để chỉ mở layer4 + đầu hồi quy.')
    if multimodal < 30:
        warnings.append(
            'Dưới 30 ảnh mang từ 2 lệnh trở lên -> mô hình gần như chắc chắn bỏ '
            'qua lệnh tuyến đường. Quay lại gán thêm LEFT/RIGHT trên chính các '
            'ảnh giao lộ (phần lớn nằm trong nhóm blocked_*).')
    for name in ('LEFT', 'RIGHT'):
        if counts[name] < 40:
            warnings.append(
                'Chỉ %d nhãn %s - quá ít để mô hình rẽ được bên đó.'
                % (counts[name], name))

    if warnings:
        print('\nCẢNH BÁO:')
        for text in warnings:
            print('  * %s' % text)
    else:
        print('\nĐủ điều kiện train. Bước tiếp:')
        print('  python3 -m smart_city.lane_model %s --epochs 60 --freeze \\'
              % dataset_dir)
        print('          --onnx ../models/lane_conditioned.onnx')

    return stats


def montage(dataset_dir, montage_path, tiles=12, columns=4):
    """Vẽ nhãn lên ảnh để kiểm bằng mắt - nhãn sai nhìn là thấy ngay."""
    if cv2 is None:
        raise ImportError('Cần opencv-python để vẽ ảnh minh hoạ.')

    dataset_dir = os.path.abspath(dataset_dir)
    paths = [
        path for path in sorted(glob.glob(os.path.join(dataset_dir, '*.json')))
        if not path.endswith(SKIP_SUFFIX)
    ][:tiles]
    if not paths:
        print('[montage] chưa có nhãn nào.')
        return None

    cells = []
    for json_path in paths:
        with open(json_path, 'r') as handle:
            item = json.load(handle)
        image = cv2.imread(os.path.join(dataset_dir, item.get('image_path', '')))
        if image is None:
            continue
        points = [(int(x), int(y)) for x, y in item.get('waypoints', [])]
        for first, second in zip(points, points[1:]):
            cv2.line(image, first, second, (0, 255, 255), 2)
        for point in points:
            cv2.circle(image, point, 4, (0, 235, 0), -1)
        cv2.rectangle(image, (0, 0), (image.shape[1], 18), (30, 30, 30), -1)
        cv2.putText(image, str(item.get('route_command', '?')), (4, 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
        cells.append(cv2.resize(image, (224, 224)))

    if not cells:
        print('[montage] không đọc được ảnh nào.')
        return None
    while len(cells) % columns:
        cells.append(np.zeros((224, 224, 3), dtype=np.uint8))

    rows = [
        np.hstack(cells[start:start + columns])
        for start in range(0, len(cells), columns)
    ]
    cv2.imwrite(montage_path, np.vstack(rows))
    print('[montage] %s' % montage_path)
    return montage_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(
        description='Gán nhãn quỹ đạo trên ảnh lane_following'
    )
    sub = parser.add_subparsers(dest='action')

    prep = sub.add_parser('prepare', help='gom ảnh ra thư mục làm việc')
    prep.add_argument('sources', nargs='*',
                      help='thư mục ảnh nguồn (mặc định: free + blocked)')
    prep.add_argument('--out', default=DEFAULT_DATASET)
    prep.add_argument('--limit', type=int, default=None)

    lab = sub.add_parser('label', help='mở GUI gán nhãn')
    lab.add_argument('dataset', nargs='?', default=DEFAULT_DATASET)
    lab.add_argument('--scale', type=int, default=3,
                     help='hệ số phóng to khung hiển thị (ảnh 224 quá nhỏ)')
    lab.add_argument('--prelabel', action='store_true',
                     help='mồi waypoint bằng bộ bám làn cổ điển - PHẢI kiểm lại')
    lab.add_argument('--auto-advance', dest='auto_advance',
                     action='store_true',
                     help='sang ảnh sau ngay khi bấm đủ 5 điểm - chỉ bật khi '
                          'chắc chắn không có frame giao lộ nào cần 2 lệnh')

    sta = sub.add_parser('stats', help='kiểm nhãn trước khi train')
    sta.add_argument('dataset', nargs='?', default=DEFAULT_DATASET)
    sta.add_argument('--montage', help='ghi ảnh minh hoạ nhãn ra file')

    args = parser.parse_args(argv)

    if args.action == 'prepare':
        prepare(args.sources or None, args.out, args.limit)
    elif args.action == 'label':
        label(args.dataset, scale=args.scale, prelabel=args.prelabel,
              auto_advance=args.auto_advance)
    elif args.action == 'stats':
        summarise(args.dataset)
        if args.montage:
            montage(args.dataset, args.montage)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
