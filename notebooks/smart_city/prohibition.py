# -*- coding: utf-8 -*-
"""Giải nghĩa biển cấm và tách nó khỏi đèn đỏ.

Bộ dữ liệu (`data/data.yaml`) chỉ có một lớp `prohibition-sign`, và khi xem lại
các crop thì đó là biển **P.102 "Cấm đi ngược chiều"**: vòng tròn đỏ đặc, gạch
ngang trắng, KHÔNG có mũi tên. Hệ quả trực tiếp cho phần lập kế hoạch:

* Không thể đọc hướng bị cấm từ hình vẽ trên mặt biển. Hướng bị cấm suy ra từ
  **vị trí biển trong khung hình** - biển gác lối ra nào thì đứng về phía lối ra
  đó. Đó là ý nghĩa của P_L / P_R trong báo cáo (Mục III-C) dù chỉ có một lớp.
* Biển cấm và đèn đỏ **cùng là hình tròn đỏ**. Ở khoảng cách xa hoặc khi ảnh mờ,
  bộ nhận diện rất dễ cho cả hai lớp cùng nổ trên MỘT vật thể. Luật của báo cáo
  (chỉ vào STOPPED_RED khi R ∧ ¬(P_L ∨ P_R)) chính là để gỡ nhập nhằng đó.

Ở đây luật khử nhầm được siết chặt hơn báo cáo một bậc: biển cấm chỉ chặn đèn đỏ
khi hai bbox **chồng lên nhau** (nên chắc chắn là cùng một vật) và biển cấm tin
cậy hơn rõ rệt. Hai bbox rời nhau nghĩa là hai vật thể khác nhau, đèn đỏ vẫn có
hiệu lực. Lý do: vượt đèn đỏ làm hủy cả lượt chạy (đề bài, Mục 4.8), còn dừng
nhầm chỉ tốn vài giây - mọi trường hợp mơ hồ đều phải nghiêng về phía DỪNG.
"""

from . import config


def forbidden_direction(detection, band=None):
    """Hướng bị cấm, suy ra từ vị trí ngang của biển trong khung hình.

    Trả về 'LEFT', 'RIGHT' hoặc 'STRAIGHT'.
    """
    band = config.PROHIBITION_CENTER_BAND if band is None else band
    offset = detection.get('cx_norm', 0.5) - 0.5
    if abs(offset) <= band:
        return 'STRAIGHT'
    return 'LEFT' if offset < 0 else 'RIGHT'


def direction_confidence(detection, band=None):
    """Độ chắc chắn [0, 1] của suy luận hướng ở trên.

    Biển càng lệch xa tâm ảnh thì kết luận trái/phải càng chắc; biển nằm ngay
    giữa dải trung tâm thì kết luận "cấm đi thẳng" cũng chắc. Vùng mơ hồ là ngay
    rìa dải - và đó là nơi hàm này trả về giá trị thấp để FSM biết mà thận trọng.
    """
    band = config.PROHIBITION_CENTER_BAND if band is None else band
    offset = abs(detection.get('cx_norm', 0.5) - 0.5)
    if offset <= band:
        return float(1.0 - offset / max(band, 1e-6)) * 0.5 + 0.5
    # Lệch tối đa có thể là 0.5; chuẩn hoá phần vượt quá dải trung tâm.
    span = max(0.5 - band, 1e-6)
    return min(1.0, (offset - band) / span)


def _iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def suppresses_red(prohibition_dets, red_det, iou_threshold=None, conf_margin=None):
    """Có phải detection đèn đỏ này thực chất là một biển cấm bị đọc nhầm không?

    Điều kiện: tồn tại một biển cấm chồng bbox với đèn đỏ (cùng vật thể) VÀ tin
    cậy hơn đèn đỏ ít nhất `conf_margin`. Bằng nhau thì đèn đỏ thắng - dừng.
    """
    if not config.PROHIBITION_SUPPRESS_RED or not prohibition_dets:
        return False

    iou_threshold = config.PROHIBITION_RED_IOU if iou_threshold is None else iou_threshold
    conf_margin = (
        config.PROHIBITION_RED_CONF_MARGIN if conf_margin is None else conf_margin
    )

    for prohibition in prohibition_dets:
        if _iou(prohibition['bbox'], red_det['bbox']) < iou_threshold:
            continue
        if prohibition['confidence'] >= red_det['confidence'] + conf_margin:
            return True
    return False
