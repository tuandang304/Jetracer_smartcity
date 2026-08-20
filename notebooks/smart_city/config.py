# -*- coding: utf-8 -*-
"""Cấu hình tập trung cho bài thi Smart City (Jetson AI Racer Challenge 2026).

Mọi hằng số điều khiển, ngưỡng nhận diện và tham số chấm điểm đều nằm ở đây để
một chỗ duy nhất quyết định hành vi của xe. Giá trị mặc định bám theo báo cáo
"Kalman-Filtered Stanley Control and Command-Conditioned Trajectory Planning for
Scaled Autonomous Driving on the NVIDIA Jetson Nano" (main.pdf, Mục III-C, VII).

Tham chiếu đề bài: đề chi tiết Vòng chung kết, Mục 4 (Smart City).
"""

import math

# ---------------------------------------------------------------------------
# 1. Nhận diện (Perception)
# ---------------------------------------------------------------------------

#: Thứ tự lớp PHẢI khớp metadata của models/best.onnx và data/data.yaml.
DETECTION_CLASSES = [
    'green-light',           # 0
    'left-turn-sign',        # 1
    'prohibition-sign',      # 2
    'red-light',             # 3
    'right-turn-sign',       # 4
    'straight-ahead-sign',   # 5
]

CLASS_TO_INDEX = {name: i for i, name in enumerate(DETECTION_CLASSES)}

#: Vai trò ngữ nghĩa của từng lớp theo Mục 4.3 của đề bài.
ROLE_LIGHT_RED = 'LIGHT_RED'
ROLE_LIGHT_GREEN = 'LIGHT_GREEN'
ROLE_MANDATORY = 'MANDATORY'
ROLE_PROHIBITION = 'PROHIBITION'

CLASS_ROLES = {
    'red-light': ROLE_LIGHT_RED,
    'green-light': ROLE_LIGHT_GREEN,
    'left-turn-sign': ROLE_MANDATORY,
    'right-turn-sign': ROLE_MANDATORY,
    'straight-ahead-sign': ROLE_MANDATORY,
    'prohibition-sign': ROLE_PROHIBITION,
}

#: Biển báo lệnh -> lệnh tuyến đường bắt buộc.
MANDATORY_TO_COMMAND = {
    'left-turn-sign': 'LEFT',
    'straight-ahead-sign': 'STRAIGHT',
    'right-turn-sign': 'RIGHT',
}

# Ngưỡng tin cậy KHÔNG đối xứng (báo cáo, Mục III-C).
#
# Lý do: bỏ sót đèn đỏ làm HỦY cả lượt chạy (đề bài, Mục 4.8), trong khi một
# detection biển cấm sai chỉ tốn thêm vài giây. Vì vậy đèn đỏ được hạ ngưỡng để
# tăng recall, các lớp còn lại giữ ngưỡng cao để giữ precision.
DEFAULT_CONF_THRESHOLD = 0.50
CLASS_CONF_THRESHOLDS = {
    'red-light': 0.35,
}

#: Ngưỡng IoU cho Non-Maximum Suppression.
NMS_IOU_THRESHOLD = 0.45

# Bộ lọc không gian: một biển báo chỉ được coi là "dành cho xe này" khi nó đủ to
# (đủ gần) và nằm trong vùng quan sát phía trước. Diện tích tính theo tỉ lệ so
# với diện tích ảnh nên không phụ thuộc độ phân giải camera.
MIN_AREA_NORM = 0.0025      # ~ 32x30 px trên ảnh 640x480
ROI_X_MIN = 0.05            # bỏ 5% lề trái
ROI_X_MAX = 0.95            # bỏ 5% lề phải
MIN_BOTTOM_Y_NORM = 0.10    # đáy bbox phải nằm dưới 10% chiều cao ảnh

# Bóng đèn tín hiệu nhỏ hơn mặt biển báo nhiều nên phải hạ ngưỡng diện tích,
# nếu không xe sẽ chỉ "thấy" đèn đỏ khi đã quá sát vạch dừng.
MIN_AREA_NORM_BY_CLASS = {
    'red-light': 0.0008,
    'green-light': 0.0008,
}

#: Diện tích tối thiểu để coi là "đã tới giao lộ" và chốt lệnh rẽ.
COMMIT_AREA_NORM = 0.010

# ---------------------------------------------------------------------------
# 2. Lệnh tuyến đường (Route command)
# ---------------------------------------------------------------------------

ROUTE_COMMANDS = ['LEFT', 'STRAIGHT', 'RIGHT']

COMMAND_TO_INDEX = {'LEFT': 0, 'STRAIGHT': 1, 'RIGHT': 2}
INDEX_TO_COMMAND = {0: 'LEFT', 1: 'STRAIGHT', 2: 'RIGHT'}

DEFAULT_COMMAND = 'STRAIGHT'

#: Thứ tự ưu tiên khi biển cấm loại một hướng mà vẫn còn nhiều hướng hợp lệ.
COMMAND_FALLBACK_ORDER = ['STRAIGHT', 'RIGHT', 'LEFT']

# Biển cấm trong bộ dữ liệu là P.102 "Cấm đi ngược chiều" (vòng tròn đỏ, gạch
# ngang trắng) - trên mặt biển KHÔNG có mũi tên chỉ hướng. Vì vậy hướng bị cấm
# phải suy ra từ VỊ TRÍ của biển trong khung hình: biển gác lối ra nào thì nằm
# về phía lối ra đó. Đây chính là ý nghĩa của ký hiệu P_L, P_R trong báo cáo
# (Mục III-C) dù bộ nhận diện chỉ có một lớp 'prohibition-sign' duy nhất.
PROHIBITION_CENTER_BAND = 0.12   # |cx - 0.5| <= band  => cấm ĐI THẲNG

# Đèn đỏ và biển cấm đi ngược chiều đều là HÌNH TRÒN ĐỎ, rất dễ nhầm khi ảnh mờ
# hoặc biển ở xa. Báo cáo xử lý bằng luật: chỉ vào trạng thái STOPPED_RED khi
# R ∧ ¬(P_L ∨ P_R). Ở đây luật đó chỉ áp dụng khi hai bbox thực sự CHỒNG NHAU
# (cùng một vật thể) và biển cấm tin cậy hơn - nếu hai bbox rời nhau thì đó là
# hai vật khác nhau và đèn đỏ vẫn có hiệu lực. Vượt đèn đỏ là hủy lượt, nên mọi
# trường hợp còn mơ hồ đều nghiêng về phía DỪNG.
PROHIBITION_SUPPRESS_RED = True
PROHIBITION_RED_IOU = 0.45
PROHIBITION_RED_CONF_MARGIN = 0.05

# ---------------------------------------------------------------------------
# 3. Mô hình quỹ đạo có điều kiện (Command-conditioned trajectory)
# ---------------------------------------------------------------------------

NUM_WAYPOINTS = 5
LANE_INPUT_SIZE = 224
COMMAND_EMBEDDING_DIM = 32
ONNX_OPSET = 11

#: Chuẩn hoá ImageNet cho backbone ResNet-18.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# ---------------------------------------------------------------------------
# 4. Bám quỹ đạo (Pure Pursuit) - báo cáo, phương trình (7)
# ---------------------------------------------------------------------------

WHEELBASE_M = 0.175         # L, chiều dài cơ sở JetRacer 1/10
LOOKAHEAD = 0.45            # L_d, hằng số tinh chỉnh (waypoint đã chuẩn hoá)
STEER_LIMIT_RAD = math.pi / 4.0
STEER_FILTER_ALPHA = 0.4    # delta_k = 0.6*delta_{k-1} + 0.4*delta_tilde
THROTTLE_STEER_GAIN = 0.15  # tau = tau_base - 0.15*|delta|
THROTTLE_MIN = 0.05
THROTTLE_MAX = 1.0
TY_FLOOR = 0.01             # chặn kỳ dị khi waypoint nằm phía sau xe

#: Ga cơ sở. Điểm thời gian chỉ đáng 1 điểm/10 s, còn một biển báo đáng
#: 70/N điểm, nên chiến lược tối ưu là chạy chậm - chắc (xem scoring.py).
BASE_THROTTLE = 0.18

# Bám làn cổ điển: cường độ nhắm về phía được lệnh khi rẽ ở giao lộ.
#
# Thời điểm rẽ KHÔNG do bộ bám làn tự đoán. Đã thử hai cách tự dò giao lộ trên
# 200 frame sa bàn thật (hành lang nở rộng; tỉ lệ bề rộng xa/gần) - cả hai đều
# không phân biệt được frame có vạch dừng với frame giữa đoạn đường. Thay vào đó
# dùng hai tín hiệu đã kiểm chứng: FSM đã chốt lệnh từ biển báo, và vạch dừng
# cho biết xe đã tới giao lộ.
TURN_STRENGTH_ON_COMMAND = 0.55   # vừa chốt lệnh rẽ, chưa thấy vạch dừng
TURN_STRENGTH_AT_STOP_LINE = 1.0  # vạch dừng đã sát đầu xe -> vào cua

# Độ lệch ngang khi rẽ (đơn vị: bề rộng ảnh đã chuẩn hoá), áp cho waypoint XA
# nhất ở cường độ tối đa.
#
# Đây là thành phần VÒNG HỞ, và nó bắt buộc phải có. Lối rẽ ở giao lộ chỉ lọt
# vào khung hình khi xe đã tới rất sát, nên nếu chỉ nhắm vào khoảng trống quan
# sát được thì lúc cần bắt đầu cua, camera vẫn chưa thấy lối rẽ đâu cả - xe sẽ
# phi thẳng qua giao lộ. Báo cáo (Mục I) thay thành phần vòng hở này bằng mô
# hình quỹ đạo có điều kiện; không có dữ liệu để huấn luyện mô hình đó thì phải
# giữ lại nó.
#
# Khi lối rẽ ĐÃ nhìn thấy, hệ thống nhắm xa hơn theo đúng khoảng trống thật -
# nên đây là mức RẼ TỐI THIỂU được bảo đảm, không phải toàn bộ hành vi rẽ.
# Chỉnh giá trị này khi xe cua chưa đủ gắt (tăng) hoặc cắt cua (giảm).
TURN_LATERAL_OFFSET = 0.45

# Không nhìn thấy mép đường thì phải chạy chậm lại, đừng lái mù.
LANE_CONFIDENCE_MIN = 0.35
LANE_LOW_CONFIDENCE_THROTTLE = 0.6   # hệ số nhân ga khi độ tin cậy thấp

# ---------------------------------------------------------------------------
# 5. Máy trạng thái (FSM) - báo cáo, Mục III-C
# ---------------------------------------------------------------------------

STATE_WAIT_START = 'WAIT_START'
STATE_DRIVING = 'DRIVING'
STATE_STOPPED_RED = 'STOPPED_RED'
STATE_FINISHED = 'FINISHED'

# Lọc thời gian BẤT ĐỐI XỨNG.
#
# Báo cáo (Mục VII, Architecture) nêu hạn chế: FSM không có bộ nhớ giữa các
# frame nên chỉ cần một frame trượt là trạng thái đèn đỏ bị nhả; lọc thời gian
# sẽ khắc phục được nhưng phải trả giá bằng độ trễ quyết định. Ở đây dùng lọc
# bất đối xứng: VÀO STOPPED_RED ngay lập tức (1 frame), nhưng phải có nhiều
# frame liên tiếp xác nhận mới được RỜI trạng thái đó. Chiều nguy hiểm (bỏ sót
# đèn đỏ -> hủy lượt) không tốn thêm mili giây nào.
RED_ENTER_FRAMES = 1
RED_RELEASE_FRAMES = 4
RED_MIN_DWELL_S = 0.6       # thời gian dừng tối thiểu trước khi được đi tiếp

#: Số frame liên tiếp cần có để chốt một biển báo lệnh/cấm.
SIGN_CONFIRM_FRAMES = 3

#: Khoảng lặng (giây) để coi lần xuất hiện sau là một biển báo MỚI.
SIGN_GAP_S = 1.5

#: Giữ lệnh rẽ bao lâu sau khi chốt, tránh đổi ý giữa giao lộ.
COMMAND_HOLD_S = 2.5

#: Dừng đèn đỏ quá lâu -> cảnh báo. Đề bài Mục 6 cho phép xin restart khi xe
#: đứng yên từ 10 giây, nên mốc cảnh báo đặt đúng ở đó.
RED_WAIT_WARN_S = 10.0

# Đề bài Mục 4.7 tính "Số lượng biển báo đọc được"; Mục 4.4 lại tách "Nhận diện
# biển báo" và "Tuân thủ đèn giao thông" thành hai nhiệm vụ riêng. Vì vậy mặc
# định CHỈ đếm biển báo (lệnh + cấm) vào n_read, còn đèn tín hiệu ghi log riêng.
# Nếu BTC xác nhận đèn cũng được tính thì bật cờ này lên True.
COUNT_LIGHTS_AS_SIGNS = False

# ---------------------------------------------------------------------------
# 6. Vạch dừng (stop line)
# ---------------------------------------------------------------------------

#: y chuẩn hoá của vạch dừng; vượt ngưỡng này nghĩa là vạch đã sát đầu xe.
STOP_LINE_TRIGGER_Y = 0.72
#: Vượt ngưỡng này khi đang đèn đỏ => đã cán vạch (đề bài Mục 4.8, -10 điểm).
STOP_LINE_VIOLATION_Y = 0.88

# ---------------------------------------------------------------------------
# 7. Ràng buộc thời gian (đề bài, Mục 4.9)
# ---------------------------------------------------------------------------

#: Từ lúc biển báo hiện rõ đến lúc phát lệnh điều khiển phải <= 300 ms.
LATENCY_BUDGET_MS = 300.0

#: T_exp - một chu kỳ phơi sáng camera (65 FPS => ~15.4 ms). Báo cáo, pt (4):
#: T_e2e <= 2*T_loop + T_exp.
EXPOSURE_MS = 1000.0 / 65.0

# ---------------------------------------------------------------------------
# 8. Chấm điểm (đề bài, Mục 4.7)
# ---------------------------------------------------------------------------

SIGN_SCORE_TOTAL = 70.0     # tổng điểm tối đa cho phần biển báo
TIME_SCORE_MAX = 30.0       # điểm thời gian ban đầu
TIME_PENALTY_PER_STEP = 1.0
TIME_STEP_S = 10.0
PENALTY_NO_STOP_AT_LINE = 10.0
RUN_TIME_LIMIT_S = 300.0    # 05 phút/lượt
SMART_CITY_WEIGHT = 0.40
SPEED_TRACK_WEIGHT = 0.30

# ---------------------------------------------------------------------------
# 9. Đường dẫn mặc định (tương đối so với thư mục notebooks/)
# ---------------------------------------------------------------------------

DETECTOR_MODEL = '../models/best.onnx'
LANE_MODEL = '../models/lane_conditioned.onnx'
DIRECTION_MODEL = '../models/direction_model.onnx'
ROAD_MODEL = '../models/best_model_mobilenet.onnx'
TRT_CACHE_DIR = './trt_cache'
LOG_DIR = './logs'

# TensorRT: FP16 + cache engine + trần workspace (báo cáo, Mục III-C).
#
# 1 GiB là con số trong báo cáo. Nano chỉ có 4 GB RAM dùng chung với GPU và bài
# Smart City nạp ĐỒNG THỜI hai engine, nên nếu gặp OOM lúc build engine hãy hạ
# xuống 512 MB (536870912); chỉ ảnh hưởng tốc độ build, không ảnh hưởng độ chính xác.
TRT_WORKSPACE_BYTES = 1073741824   # 1 GiB
TRT_FP16 = True

CAMERA_TOPIC = '/csi_cam_0/image_raw'


def conf_threshold(class_name):
    """Ngưỡng tin cậy áp dụng cho một lớp cụ thể."""
    return CLASS_CONF_THRESHOLDS.get(class_name, DEFAULT_CONF_THRESHOLD)


def min_area_norm(class_name):
    """Diện tích chuẩn hoá tối thiểu để một detection được coi là đáng xét."""
    return MIN_AREA_NORM_BY_CLASS.get(class_name, MIN_AREA_NORM)


def threshold_vector():
    """Vector ngưỡng theo chỉ số lớp, dùng để lọc vector hoá trong detector."""
    return [conf_threshold(name) for name in DETECTION_CLASSES]
