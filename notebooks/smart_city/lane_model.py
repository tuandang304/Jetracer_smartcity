# -*- coding: utf-8 -*-
"""Mô hình quỹ đạo có điều kiện lệnh - báo cáo main.pdf, Mục III-C.

Kiến trúc đúng như mô tả trong báo cáo:

    ResNet-18  -> embedding 512 chiều
    lệnh c ∈ {0, 1, 2} -> bảng tra học được -> R^32
    nối lại   -> 544 -> 256 -> 10   (ReLU, dropout 0.2)
    đầu ra    -> 5 waypoint (x, y) trong hệ thân xe đã chuẩn hoá

Điều kiện hoá theo lệnh thay cho một bộ lập kế hoạch tường minh: hồi quy đơn
phương thức sẽ lấy trung bình các quỹ đạo không tương thích tại giao lộ (báo
cáo, Mục II), tức là xe sẽ đâm thẳng vào giữa ngã ba.

QUY ƯỚC TOẠ ĐỘ
--------------
Nhãn được bấm trên ẢNH (gốc trái-trên, y hướng XUỐNG). Pure Pursuit lại cần hệ
THÂN XE với y hướng RA TRƯỚC. Hai hệ này phải được quy đổi ở đúng một chỗ, và
chỗ đó là `pixels_to_body()` dưới đây:

    x_body = 2 * (x_px / W) - 1      # ngang, phải là dương, [-1, 1]
    y_body = 1 - (y_px / H)          # tới trước, đáy ảnh = 0, đỉnh ảnh = 1

Nếu bỏ qua bước này mà đưa thẳng toạ độ ảnh đã chuẩn hoá về [-1, 1] vào bộ bám
quỹ đạo thì một waypoint ở xa (nằm gần đỉnh ảnh) sẽ có y ≈ -1, bị `max(0.01, y)`
kẹp về 0.01, và `atan2(x, 0.01)` bẻ lái kịch cỡ. Xe đánh lái hết cỡ đúng lúc
đường đang thẳng nhất. Cả lúc huấn luyện lẫn lúc chạy đều phải dùng chung phép
quy đổi này - đó là lý do nó nằm ở đây chứ không nằm rải rác trong hai file.
"""

import glob
import json
import os

import numpy as np

from . import config


# ---------------------------------------------------------------------------
# Quy đổi toạ độ (dùng chung cho train, suy luận và vẽ debug)
# ---------------------------------------------------------------------------

def pixels_to_body(points_px, width, height):
    """Toạ độ pixel trên ảnh -> hệ thân xe đã chuẩn hoá."""
    points = np.asarray(points_px, dtype=np.float32).reshape(-1, 2)
    body = np.empty_like(points)
    body[:, 0] = 2.0 * (points[:, 0] / float(width)) - 1.0
    body[:, 1] = 1.0 - (points[:, 1] / float(height))
    return body


def body_to_pixels(points_body, width, height):
    """Phép nghịch đảo của `pixels_to_body`, dùng để vẽ waypoint lên ảnh."""
    points = np.asarray(points_body, dtype=np.float32).reshape(-1, 2)
    pixels = np.empty_like(points)
    pixels[:, 0] = (points[:, 0] + 1.0) * 0.5 * width
    pixels[:, 1] = (1.0 - points[:, 1]) * height
    return pixels


def preprocess_image(frame_bgr, size=None):
    """BGR -> tensor NCHW float32 đã chuẩn hoá ImageNet (dùng chung train/chạy)."""
    import cv2

    size = size or config.LANE_INPUT_SIZE
    if frame_bgr.shape[0] != size or frame_bgr.shape[1] != size:
        frame_bgr = cv2.resize(frame_bgr, (size, size))
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - np.array(config.IMAGENET_MEAN, dtype=np.float32)) / np.array(
        config.IMAGENET_STD, dtype=np.float32
    )
    return np.ascontiguousarray(rgb.transpose(2, 0, 1))[None]


# ---------------------------------------------------------------------------
# Mô hình (chỉ cần torch khi huấn luyện - Jetson chỉ chạy ONNX)
# ---------------------------------------------------------------------------

def build_model(num_waypoints=None, pretrained=True):
    """Tạo `ConditionedResNet18Waypoints`. Import torch trễ để Nano khỏi phải cài."""
    import torch.nn as nn
    import torchvision.models as models

    num_waypoints = num_waypoints or config.NUM_WAYPOINTS

    class ConditionedResNet18Waypoints(nn.Module):
        def __init__(self):
            super(ConditionedResNet18Waypoints, self).__init__()
            self.num_waypoints = num_waypoints
            resnet = models.resnet18(pretrained=pretrained)
            self.backbone = nn.Sequential(*list(resnet.children())[:-1])
            self.cmd_embedding = nn.Embedding(
                num_embeddings=len(config.ROUTE_COMMANDS),
                embedding_dim=config.COMMAND_EMBEDDING_DIM,
            )
            self.fc = nn.Sequential(
                nn.Linear(512 + config.COMMAND_EMBEDDING_DIM, 256),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2),
                nn.Linear(256, num_waypoints * 2),
            )

        def forward(self, image, route_cmd):
            import torch

            feat = torch.flatten(self.backbone(image), 1)      # (B, 512)
            embed = self.cmd_embedding(route_cmd)              # (B, 32)
            fused = torch.cat([feat, embed], dim=1)            # (B, 544)
            return self.fc(fused).view(-1, self.num_waypoints, 2)

    return ConditionedResNet18Waypoints()


# ---------------------------------------------------------------------------
# Dữ liệu
# ---------------------------------------------------------------------------

class TrajectoryDataset(object):
    """Đọc nhãn quỹ đạo dạng sidecar JSON `{ảnh}_{LỆNH}.json`.

        {"image_path": "img_001.jpg",
         "route_command": "LEFT",
         "waypoints": [[x, y], ... 5 điểm ...]}   # toạ độ PIXEL trên ảnh

    Một ảnh có thể có nhiều file nhãn cho nhiều lệnh khác nhau - đó chính là
    điểm mấu chốt của điều kiện hoá: cùng một cảnh, lệnh khác nhau thì quỹ đạo
    đúng cũng khác nhau.
    """

    def __init__(self, root_dirs, image_size=None, augment=True):
        if isinstance(root_dirs, str):
            root_dirs = [root_dirs]
        self.image_size = image_size or config.LANE_INPUT_SIZE
        self.augment = augment
        self.samples = []

        for directory in root_dirs:
            for json_path in sorted(glob.glob(os.path.join(directory, '*.json'))):
                try:
                    with open(json_path, 'r') as handle:
                        item = json.load(handle)
                except (ValueError, IOError):
                    continue
                image_path = os.path.join(directory, item.get('image_path', ''))
                waypoints = item.get('waypoints') or []
                if not os.path.exists(image_path):
                    continue
                if len(waypoints) != config.NUM_WAYPOINTS:
                    continue
                self.samples.append({
                    'image_path': image_path,
                    'command': item.get('route_command', config.DEFAULT_COMMAND),
                    'waypoints_px': np.asarray(waypoints, dtype=np.float32),
                })

    def __len__(self):
        return len(self.samples)

    def command_histogram(self):
        counts = {name: 0 for name in config.ROUTE_COMMANDS}
        for sample in self.samples:
            if sample['command'] in counts:
                counts[sample['command']] += 1
        return counts

    def _photometric(self, image):
        """Nhiễu quang học (báo cáo, Mục IV). KHÔNG lật ngang: lật ảnh sẽ biến
        biển rẽ trái thành rẽ phải và làm hỏng nhãn lệnh."""
        import cv2

        alpha = np.random.uniform(0.7, 1.3)        # tương phản
        beta = np.random.uniform(-30, 30)          # độ sáng
        image = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)

        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.int16)
        hsv[:, :, 0] = (hsv[:, :, 0] + np.random.randint(-6, 7)) % 180
        hsv[:, :, 1] = np.clip(
            hsv[:, :, 1] * np.random.uniform(0.7, 1.3), 0, 255
        )
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    def __getitem__(self, index):
        import cv2
        import torch

        sample = self.samples[index]
        image = cv2.imread(sample['image_path'])
        if image is None:
            raise IOError('Không đọc được ảnh: %s' % sample['image_path'])

        height, width = image.shape[:2]
        if self.augment:
            image = self._photometric(image)

        tensor = preprocess_image(image, self.image_size)[0]
        body = pixels_to_body(sample['waypoints_px'], width, height)
        command_index = config.COMMAND_TO_INDEX.get(sample['command'], 1)

        return (
            torch.from_numpy(tensor).float(),
            torch.tensor(command_index, dtype=torch.long),
            torch.from_numpy(body).float(),
        )


# ---------------------------------------------------------------------------
# Huấn luyện / xuất mô hình
# ---------------------------------------------------------------------------

def train(dataset_dirs, epochs=30, batch_size=16, lr=1e-3, weights_path=None,
          onnx_path=None, device=None, val_split=0.15, freeze_backbone=False):
    """Huấn luyện (hoặc fine-tune) rồi xuất ONNX.

    `freeze_backbone` khoá `conv1` tới `layer3`, chỉ để `layer4` và đầu hồi quy
    học tiếp. Dùng khi tập nhãn nhỏ (dưới ~1000 mẫu, ví dụ khi gán nhãn lại từ
    `data/lane_following`): 11 triệu tham số trên vài trăm ảnh chụp trong đúng
    một căn phòng thì mô hình học thuộc lòng nền cảnh chứ không học hình dạng
    làn đường, và val loss đẹp cũng không phát hiện ra vì tập val chụp cùng chỗ.
    """
    import torch
    import torch.nn as nn
    import torch.utils.data as torch_data

    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    weights_path = weights_path or 'lane_conditioned.pth'
    onnx_path = onnx_path or 'lane_conditioned.onnx'

    dataset = TrajectoryDataset(dataset_dirs, augment=True)
    if len(dataset) == 0:
        raise RuntimeError(
            'Không tìm thấy nhãn nào trong %s. Gán nhãn bằng '
            'T_source/jetracer/urban/label_trajectory_gui.py trước.' % (dataset_dirs,)
        )
    print('[data] %d mẫu, phân bố lệnh: %s'
          % (len(dataset), dataset.command_histogram()))

    val_size = max(1, int(len(dataset) * val_split))
    train_size = len(dataset) - val_size
    train_set, val_set = torch_data.random_split(dataset, [train_size, val_size])
    train_loader = torch_data.DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = torch_data.DataLoader(val_set, batch_size=batch_size)

    model = build_model(pretrained=True).to(device)
    if freeze_backbone:
        # backbone = [conv1, bn1, relu, maxpool, layer1..layer4, avgpool];
        # bỏ hai phần tử cuối lại nghĩa là layer4 vẫn học.
        for layer in list(model.backbone.children())[:-2]:
            for parameter in layer.parameters():
                parameter.requires_grad = False
        print('[model] khoá backbone tới layer3, chỉ train layer4 + đầu hồi quy.')
    if os.path.exists(weights_path):
        try:
            model.load_state_dict(torch.load(weights_path, map_location=device))
            print('[model] fine-tune từ %s' % weights_path)
        except Exception as exc:
            print('[model] không nạp được weights (%s), train từ đầu.' % exc)

    optimiser = torch.optim.Adam(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=lr,
    )
    criterion = nn.MSELoss()
    best_val = None

    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for images, commands, targets in train_loader:
            images = images.to(device)
            commands = commands.to(device)
            targets = targets.to(device)

            optimiser.zero_grad()
            loss = criterion(model(images, commands), targets)
            loss.backward()
            optimiser.step()
            total += float(loss.item()) * images.size(0)

        model.eval()
        val_total = 0.0
        with torch.no_grad():
            for images, commands, targets in val_loader:
                images = images.to(device)
                commands = commands.to(device)
                targets = targets.to(device)
                val_total += float(
                    criterion(model(images, commands), targets).item()
                ) * images.size(0)

        train_loss = total / max(1, train_size)
        val_loss = val_total / max(1, val_size)
        print('[epoch %3d] train %.5f | val %.5f' % (epoch, train_loss, val_loss))

        if best_val is None or val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), weights_path)

    model.load_state_dict(torch.load(weights_path, map_location=device))
    export_onnx(model, onnx_path, device=device)

    efficacy = command_efficacy(model, dataset, device=device)
    print('[command-efficacy] phân kỳ trung bình khi đổi lệnh: %.4f' % efficacy)
    if efficacy < 0.05:
        print('[command-efficacy] CẢNH BÁO: mô hình gần như bỏ qua lệnh tuyến '
              'đường. Đây đúng là chế độ hỏng mà báo cáo (Mục IV) cảnh báo: '
              '32 chiều lệnh bị 512 chiều thị giác lấn át. Cần thêm dữ liệu có '
              'cùng một cảnh nhưng khác lệnh.')
    return model


def export_onnx(model, onnx_path, device='cpu'):
    """Xuất ONNX opset 11 với hai đầu vào: ảnh và lệnh.

    Hai chi tiết BẮT BUỘC, không phải cho đẹp:

    * `dynamo=False`. Từ torch 2.9, `torch.onnx.export` mặc định dùng bộ xuất
      dynamo: nó xuất ở opset mới rồi mới hạ xuống opset yêu cầu. Bước hạ đó có
      thể HỎNG mà hàm vẫn trả về bình thường, để lại một file opset 18 trong khi
      ta tưởng đã có opset 11.
    * Kiểm tra opset sau khi xuất. onnxruntime/TensorRT đi kèm JetPack của Nano
      chỉ đọc được tới khoảng opset 13; một file opset 18 sẽ nạp lỗi NGAY TRÊN
      XE - và nếu không kiểm ở đây thì chỗ phát hiện ra sẽ là sa bàn thi đấu.
    """
    import torch

    model.eval()
    dummy_image = torch.randn(1, 3, config.LANE_INPUT_SIZE, config.LANE_INPUT_SIZE,
                              device=device)
    dummy_command = torch.tensor([1], dtype=torch.long, device=device)

    kwargs = dict(
        input_names=['image_input', 'command_input'],
        output_names=['waypoints_output'],
        opset_version=config.ONNX_OPSET,
        verbose=False,
    )
    try:
        torch.onnx.export(
            model, (dummy_image, dummy_command), onnx_path, dynamo=False, **kwargs
        )
    except TypeError:
        # torch cũ chưa có tham số `dynamo`; bản đó vốn đã dùng bộ xuất cũ.
        torch.onnx.export(
            model, (dummy_image, dummy_command), onnx_path, **kwargs
        )

    opset = verify_onnx_opset(onnx_path)
    print('[export] %s (opset %d)' % (onnx_path, opset))
    return onnx_path


def verify_onnx_opset(onnx_path, expected=None):
    """Đọc lại file vừa xuất và xác nhận opset. Ném lỗi nếu sai."""
    import onnx

    expected = expected or config.ONNX_OPSET
    graph = onnx.load(onnx_path)
    opsets = [
        entry.version for entry in graph.opset_import
        if entry.domain in ('', 'ai.onnx')
    ]
    actual = max(opsets) if opsets else -1

    if actual != expected:
        raise RuntimeError(
            'Xuất ra opset %d nhưng cần opset %d. onnxruntime/TensorRT trên '
            'Jetson Nano sẽ KHÔNG nạp được file này. Nguyên nhân thường gặp: '
            'torch >= 2.9 dùng bộ xuất dynamo và bước hạ opset bị hỏng âm thầm. '
            'Cách xử lý: hạ torch xuống < 2.9 để xuất, hoặc chuyển đổi lại bằng '
            'onnx.version_converter, rồi chạy lại kiểm tra này.'
            % (actual, expected)
        )
    return actual


def command_efficacy(model, dataset, device='cpu', num_samples=64):
    """Đo xem lệnh tuyến đường có thực sự làm đổi quỹ đạo dự đoán không.

    Báo cáo (Mục IV, "Command efficacy") mô tả đúng phép thử này: giữ nguyên ảnh,
    quét c qua cả ba giá trị, đo độ phân kỳ giữa các quỹ đạo. Đây là chế độ hỏng
    mà sai số waypoint trung bình KHÔNG nhìn thấy được - mô hình vẫn có loss đẹp
    trong khi bỏ qua hoàn toàn lệnh, và chỉ lộ ra khi xe đi thẳng qua giao lộ.

    Trả về khoảng cách L2 trung bình giữa các quỹ đạo của các lệnh khác nhau.
    Gần 0 nghĩa là mô hình mù lệnh.
    """
    import torch

    model.eval()
    count = min(num_samples, len(dataset))
    if count == 0:
        return 0.0

    divergences = []
    with torch.no_grad():
        for index in range(count):
            image, _, _ = dataset[index]
            batch = image.unsqueeze(0).to(device)
            predictions = []
            for command_index in range(len(config.ROUTE_COMMANDS)):
                command = torch.tensor([command_index], dtype=torch.long, device=device)
                predictions.append(model(batch, command).cpu().numpy().reshape(-1, 2))
            for i in range(len(predictions)):
                for j in range(i + 1, len(predictions)):
                    divergences.append(
                        float(np.linalg.norm(predictions[i] - predictions[j], axis=1).mean())
                    )
    return float(np.mean(divergences)) if divergences else 0.0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Huấn luyện mô hình quỹ đạo có điều kiện')
    parser.add_argument('dataset', nargs='+', help='thư mục chứa ảnh + nhãn JSON')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weights', default='lane_conditioned.pth')
    parser.add_argument('--onnx', default='../models/lane_conditioned.onnx')
    parser.add_argument('--freeze', action='store_true',
                        help='khoá backbone tới layer3 - nên bật khi tập nhãn nhỏ')
    args = parser.parse_args()

    train(
        args.dataset,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weights_path=args.weights,
        onnx_path=args.onnx,
        freeze_backbone=args.freeze,
    )
